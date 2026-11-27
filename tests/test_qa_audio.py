import base64
import io
import json
import subprocess
import wave

import numpy as np
import pytest
from PIL import Image

from utils.qa_audio import audio_parts, select_windows
from utils.minicpm_qa import prepare_qa_messages


def image_part():
    buf = io.BytesIO()
    Image.new('RGB', (32, 32), 'blue').save(buf, format='JPEG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()}}


def test_audio_budget_and_disjoint_gaps():
    windows = select_windows([{'start_sec': 24, 'end_sec': 32}, {'start_sec': 0, 'end_sec': 8}])
    assert windows == [[0, 8], [24, 32]]
    long = select_windows([{'start_sec': 0, 'end_sec': 3600}])
    assert long == [[448, 452], [1348, 1352], [2248, 2252], [3148, 3152]]
    assert sum(end-start for start, end in long) == 16
    with pytest.raises(ValueError):
        select_windows([{'start_sec': -1, 'end_sec': 2}])


def test_real_offset_audio_and_transport(tmp_path):
    video = tmp_path/'offset.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=64x64:r=5:d=2',
                    '-itsoffset', '0.5', '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000:duration=1.5',
                    '-c:v', 'libx264', '-c:a', 'pcm_s16le', '-y', str(video)], check=True)
    parts = audio_parts(str(video), [{'start_sec': 0, 'end_sec': 2}])
    audio = next(p for p in parts if p['type'] == 'input_audio')
    with wave.open(io.BytesIO(base64.b64decode(audio['input_audio']['data']))) as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2')
    assert len(samples) == 32000
    assert np.count_nonzero(samples[:7900]) == 0
    assert np.count_nonzero(samples[9000:]) > 1000
    message = [{'role': 'user', 'content': [image_part()]+parts}]
    native, audit = prepare_qa_messages(message, allow_audio=True)
    assert audit['audio_samples'] == 32000
    assert audit['mode'] == 'audio_visual_qa'
    assert audit['audio_windows'][0]['source_timing']['audio_padding_seconds'] == pytest.approx(0.5, abs=0.002)
    assert sum(isinstance(x, np.ndarray) for x in native[0]['content']) == 1
    with pytest.raises(ValueError, match='raw audio'):
        prepare_qa_messages(message)
    audio['audio_window']['samples'] += 1
    with pytest.raises(ValueError, match='duration'):
        prepare_qa_messages(message, allow_audio=True)


def test_audio_mode_rejects_visual_fallback():
    with pytest.raises(ValueError, match='fallback'):
        prepare_qa_messages([{'role': 'user', 'content': [image_part()]}], allow_audio=True)


def _sine_parts(tmp_path):
    video = tmp_path/'tone.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=64x64:r=5:d=2',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000:duration=2',
                    '-c:v', 'libx264', '-c:a', 'pcm_s16le', '-y', str(video)], check=True)
    return audio_parts(str(video), [{'start_sec': 0, 'end_sec': 2}])


def test_audio_only_blind_listening(tmp_path):
    """AVDiag M1: audio-only requests are accepted only when explicitly requested."""
    parts = _sine_parts(tmp_path)
    message = [{'role': 'user', 'content': [{'type': 'text', 'text': 'Describe the sound.'}]+parts}]
    native, audit = prepare_qa_messages(message, allow_audio=True, audio_only=True)
    assert audit['mode'] == 'audio_only_qa' and audit['images'] == 0 and audit['audio_samples'] == 32000
    assert not any(isinstance(x, Image.Image) for x in native[0]['content'])
    # Without the explicit flag the old contract still requires at least one image.
    with pytest.raises(ValueError, match='sampled images'):
        prepare_qa_messages(message, allow_audio=True)
    # audio_only must not smuggle frames, must carry audio, and requires audio_qa.
    with pytest.raises(ValueError, match='must not contain images'):
        prepare_qa_messages([{'role': 'user', 'content': [image_part()]+parts}], allow_audio=True, audio_only=True)
    with pytest.raises(ValueError, match='fallback'):
        prepare_qa_messages([{'role': 'user', 'content': [{'type': 'text', 'text': 'x'}]}],
                            allow_audio=True, audio_only=True)
    with pytest.raises(ValueError, match='requires audio_qa'):
        prepare_qa_messages(message, audio_only=True)


def test_audio_response_requires_processor_confirmation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from utils.qa_runtime import build_qa_client, _audit_value
    profile = {'observer': {'model': 'mini', 'generation': {}},
               'http': {'timeout_seconds': 1, 'sdk_max_retries': 0},
               'experiment': {'audio': {'enabled': True}}}
    path = tmp_path/'profile.json'
    path.write_text(json.dumps(profile))
    monkeypatch.setenv('LENSWALK_QA_PROFILE', str(path))
    monkeypatch.setenv('LENSWALK_QA_AUDIT', str(tmp_path/'requests.jsonl'))
    class Reply:
        def model_dump(self, mode=None):
            return {'input_audit': {'mode': 'visual_qa', 'audio_samples': 0, 'processor_audio_tokens': 0}}
    factory = lambda **kwargs: SimpleNamespace(base_url='http://local/v1', chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **request: Reply())))
    client = build_qa_client(factory, role='observer')
    with pytest.raises(ValueError, match='original audio'):
        client.chat.completions.create(model='mini', messages=[])
    assert (tmp_path/'audio_contract_failure.json').exists()
    part = {'type': 'input_audio', 'input_audio': {'format': 'wav', 'data': base64.b64encode(b'wave').decode()}}
    assert _audit_value(part)['input_audio']['data']['wav_bytes'] == 4
