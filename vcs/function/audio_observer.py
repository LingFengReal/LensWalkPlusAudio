"""AVDiag M1: blind-listening observer (original audio only, no frames).

Sends the original waveform of the requested interval (at most 16 s, as four <=4 s windows
chosen by utils.qa_audio.select_windows; a <=16 s interval is heard completely) to the
Observer with ``audio_only=True``. No image is ever attached, so the answer cannot be driven
by the visual scene. Requires the raw-audio QA policy (profile experiment.audio.enabled).

AVDiag v2 (V5): optional ``candidates`` (list of sound sources). The listener first describes what
it hears in its own words, then rates every candidate (shown in a deterministic shuffled order,
plus "none of these") and names a best match. ``result_prefix`` (YAML) replaces the default
"[audio-only, no frames]" tag on the returned text.
"""

import hashlib
import random
from typing import Any, Dict, List, Optional

from .base_observer import BaseVideoObserver
from ..data_models import Budget, Observation, Provenance, TimeInterval, ToolOutput
from utils.tool_registry import register_tool

CANDIDATE_INSTRUCTION = (
    "Candidate sound sources (in no particular order): {cands}.\n"
    "First, describe in your own words what you actually hear. Then rate EACH candidate as consistent, "
    "inconsistent or uncertain with the audio, with a short acoustic reason. Do not assume that any "
    "candidate is present. Finish with one line: 'Best match: <one candidate, or none of these>'."
)


# Long option lists (e.g. 49 MMA-Bench classes): per-candidate ratings would not fit the token budget.
LONG_LIST = 10
SHORTLIST_INSTRUCTION = (
    "Candidate sound sources (in no particular order): {cands}.\n"
    "First, describe in your own words what you actually hear. Then name up to three candidates that are "
    "consistent with the audio, most likely first, each with a short acoustic reason; do not rate the others "
    "and do not assume that any candidate is present. Finish with one line: "
    "'Best match: <one candidate, or none of these>'."
)


def shuffled_candidates(candidates: List[str]) -> List[str]:
    """Deterministic order (seeded by the candidate set) + a trailing 'none of these'."""
    cands = sorted(candidates)
    seed = int(hashlib.sha256("|".join(cands).encode()).hexdigest()[:8], 16)
    random.Random(seed).shuffle(cands)
    return cands + ["none of these"]


@register_tool("audio_only_observer")
class AudioOnlyObserver(BaseVideoObserver):
    def __init__(self, *, openai_base_url: Optional[str] = None, openai_key: Optional[str] = None,
                 mllm_backend: Optional[dict] = None, system_prompt: Optional[str] = None,
                 arguments: Optional[dict] = None, max_tokens: int = 1024,
                 result_prefix: str = "[audio-only, no frames]", **base_kwargs):
        from utils.qa_audio import AUDIO_ONLY_SYSTEM_PROMPT
        self.system_prompt = AUDIO_ONLY_SYSTEM_PROMPT if system_prompt is None else system_prompt
        self.user_prompt = "{query}"
        self.max_tokens = int(max_tokens)
        self.result_prefix = str(result_prefix)
        merged = {"interval": "Time interval to listen to.", "query": "Question about the audio.",
                  "video_path": "Path to the video file."}
        if arguments:
            merged.update(arguments)
        self.anyof_groups = []
        base_kwargs.setdefault("name", "audio_observer")
        base_kwargs.pop("use_time_prompt", None)
        super().__init__(arguments=merged, openai_base_url=openai_base_url, openai_key=openai_key,
                         mllm_backend=mllm_backend, use_time_prompt=False, **base_kwargs)

    def build_messages(self, query: str, video_path: str, interval: TimeInterval,
                       candidates: Optional[List[str]] = None):
        from utils.qa_audio import audio_parts
        text = (f"{query}\n\nRequested interval: [{interval.start_sec:.2f}, {interval.end_sec:.2f}] seconds. "
                "You hear audio only; no frames are provided.")
        if candidates:
            template = SHORTLIST_INSTRUCTION if len(candidates) > LONG_LIST else CANDIDATE_INSTRUCTION
            text += "\n\n" + template.format(cands="; ".join(shuffled_candidates(candidates)))
        content = [{"type": "text", "text": text}]
        content.extend(audio_parts(video_path, [{"start_sec": interval.start_sec, "end_sec": interval.end_sec}]))
        if any(part.get("type") == "image_url" for part in content):
            raise RuntimeError("audio_observer must never attach images")
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": content}]

    def _func_call(self, params: Dict[str, Any]):
        from utils.qa_audio import audio_policy
        if not audio_policy():
            raise ValueError("audio_observer requires the raw-audio QA policy (experiment.audio.enabled)")
        interval = TimeInterval(**params["interval"])
        from utils.avdiag import normalize_candidates
        # No cap here: Planner lists were already capped in utils.avdiag.prepare_blind_call, and an
        # injected option list must stay complete.
        candidates = normalize_candidates(params.get("candidates"), limit=None) or None
        messages = self.build_messages(params["query"], params["video_path"], interval, candidates)
        client, model_name = self._build_api_client()
        resp = self._call_with_backoff(
            lambda c, m, msgs: c.chat.completions.create(
                model=m, messages=msgs, temperature=0, max_tokens=self.max_tokens,
                extra_body={"audio_qa": True, "audio_only": True}),
            client, model_name, messages)
        text = (self._extract_text_from_response(resp) if resp is not None else "").strip()
        observation = Observation(interval=interval, description=text,
                                  metadata={"modality": "audio_only", "candidates": candidates})
        output = ToolOutput(observations=[observation], coverage=[interval],
                            used_budget=Budget(sampled_frames_count=0, frame_indices=[]),
                            provenance=Provenance(tool_name=self.name, tool_params=params))
        return f"{self.result_prefix} {text}", output.model_dump()
