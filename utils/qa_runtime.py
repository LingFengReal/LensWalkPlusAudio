"""Optional shared QA experiment settings; inactive outside the comparison runner."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
import time
from types import SimpleNamespace
import uuid

_AUDIT_LOCK = Lock()


def _audit_value(value):
    if hasattr(value, "model_dump"):
        return _audit_value(value.model_dump(mode="json"))
    if isinstance(value, dict):
        if value.get('type') == 'input_audio' and isinstance(value.get('input_audio', {}).get('data'), str):
            raw = base64.b64decode(value['input_audio']['data'], validate=True)
            return {**{k: _audit_value(v) for k, v in value.items() if k != 'input_audio'},
                    'input_audio': {'format': value['input_audio']['format'],
                                    'data': {'wav_sha256': hashlib.sha256(raw).hexdigest(), 'wav_bytes': len(raw)}}}
        return {k: _audit_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_audit_value(v) for v in value]
    if isinstance(value, str) and value.startswith("data:image/"):
        header, encoded = value.split(",", 1)
        raw = base64.b64decode(encoded, validate=True)
        return {"image_sha256": hashlib.sha256(raw).hexdigest(),
                "image_bytes": len(raw), "media_type": header.split(";")[0][5:]}
    return value


def _write_event(path, event):
    line = json.dumps(_audit_value(event), ensure_ascii=False, allow_nan=False)
    with _AUDIT_LOCK:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def build_qa_client(factory, *, role, **kwargs):
    """Use identical request settings and image-hash auditing in both source trees.

    The caller supplies its OpenAI factory so normal usage and existing mocks
    keep their original behavior when LENSWALK_QA_PROFILE is unset.
    """
    profile_path = os.environ.get("LENSWALK_QA_PROFILE")
    if not profile_path:
        return factory(**kwargs)
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    policy = profile[role]
    audit_path = os.environ["LENSWALK_QA_AUDIT"]
    kwargs.update(timeout=profile["http"]["timeout_seconds"],
                  max_retries=profile["http"]["sdk_max_retries"])
    client = factory(**kwargs)

    def create(**request):
        if request["model"] != policy["model"]:
            raise ValueError(f"{role} model disagrees with frozen QA profile")
        request.update(policy["generation"])
        audio_required = role == 'observer' and profile.get('experiment', {}).get('audio', {}).get('enabled')
        # AVDiag M3: an internal visual-only pre-diagnosis request (marker set by base_observer) is sent
        # without audio_qa, and must come back as visual_qa with zero audio samples.
        extra = dict(request.get('extra_body', {}))
        visual_only = bool(extra.pop('avdiag_visual_only', False))
        if 'extra_body' in request:
            request['extra_body'] = extra
        if visual_only and not audio_required:
            raise ValueError('avdiag_visual_only is only valid under the raw-audio QA policy')
        if audio_required and visual_only:
            request['extra_body'] = {**extra, 'audio_qa': False}
            audio_required = False
        elif audio_required:
            request['extra_body'] = {**extra, 'audio_qa': True}
        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        _write_event(audit_path, {"event": "request", "request_id": request_id,
                                 "role": role, "time_unix": time.time(),
                                 "base_url": str(client.base_url), "body": request})
        try:
            response = client.chat.completions.create(**request)
        except Exception as exc:
            _write_event(audit_path, {"event": "error", "request_id": request_id,
                                     "role": role, "seconds": time.perf_counter()-started,
                                     "error_type": type(exc).__name__, "error": str(exc)})
            raise
        _write_event(audit_path, {"event": "response", "request_id": request_id,
                                 "role": role, "seconds": time.perf_counter()-started,
                                 "body": response})
        if visual_only:
            audit = response.model_dump(mode='json').get('input_audit', {})
            if audit.get('mode') != 'visual_qa' or audit.get('audio_samples', 0) != 0 or not audit.get('images'):
                from utils.qa_audio import contract_failure
                contract_failure('Visual-only pre-diagnosis request was not answered as visual_qa')
                raise ValueError('Visual-only pre-diagnosis request was not answered as visual_qa')
        if audio_required:
            body = response.model_dump(mode='json')
            audit = body.get('input_audit', {})
            # AVDiag M1: a blind-listening request must come back as audio_only_qa with zero images.
            blind = bool(request.get('extra_body', {}).get('audio_only'))
            expected_mode = 'audio_only_qa' if blind else 'audio_visual_qa'
            if blind and audit.get('images', 0) != 0:
                from utils.qa_audio import contract_failure
                contract_failure('Blind-listening request was answered with images')
                raise ValueError('Blind-listening request was answered with images')
            if not (audit.get('mode') == expected_mode and audit.get('audio_samples', 0) > 0
                    and audit.get('processor_audio_tokens', 0) > 0):
                from utils.qa_audio import contract_failure
                contract_failure('Observer did not confirm processing original audio')
                raise ValueError('Observer did not confirm processing original audio')
        return response

    class ClientProxy:
        chat = SimpleNamespace(completions=SimpleNamespace(create=create))

        def __getattr__(self, name):
            return getattr(client, name)

    return ClientProxy()
