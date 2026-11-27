"""End-to-end mock run of the AVDiag M1+M2 QA loop (no GPU, no network, repo files untouched).

Turn 1: the Planner asks a leading query that names a candidate class -> the guard rejects it.
Turn 2: the Planner calls audio_observer (with a diagnosis JSON) -> audio-only request, no images.
Turn 3: finish.
Run:  PYTHONPATH=. python tests/mock_avdiag_smoke.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
QUESTION = ("Which class best describes the audio content of this video? Options: Accordion, Cat, "
            "Keyboard_musical, Singing_bowl, Waterfall. Answer using a single class name.\n\n"
            "Answer format: give exactly one class name copied verbatim from the Options list above.")
OBSERVER_REQUESTS = []


class Msg:
    def __init__(self, content=None, tool_calls=None):
        self.content, self.tool_calls = content, tool_calls or []

    def model_dump(self, mode=None):
        return {"role": "assistant", "content": self.content,
                "tool_calls": [{"id": t.id, "type": "function",
                                "function": {"name": t.function.name, "arguments": t.function.arguments}}
                               for t in self.tool_calls] or None}


class Resp:
    def __init__(self, message, audit=None):
        self.choices = [SimpleNamespace(message=message, finish_reason="stop")]
        self.audit = audit

    def model_dump(self, mode=None):
        body = {"choices": [{"message": self.choices[0].message.model_dump()
                             if hasattr(self.choices[0].message, "model_dump") else
                             {"content": self.choices[0].message.content}}]}
        if self.audit is not None:
            body["input_audit"] = self.audit
        return body


class ToolCall:
    def __init__(self, i, name, args):
        self.id = f"call_{i}"
        self.function = SimpleNamespace(name=name, arguments=json.dumps(args))

    def model_dump(self, mode=None):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


def call(i, name, args):
    return ToolCall(i, name, args)


class Completions:
    planner_turn = 0

    def create(self, **kw):
        if kw.get("tools"):
            Completions.planner_turn += 1
            offered = {x["function"]["name"] for x in kw["tools"]}
            assert "audio_observer" in offered, f"audio_observer not offered to the Planner: {sorted(offered)}"
            t = Completions.planner_turn
            if t == 1:
                return Resp(Msg("Let me check the waterfall.", [call(1, "segment_observer", {
                    "interval": {"start_sec": 0, "end_sec": 4}, "query": "Is the sound a waterfall?", "fps": 1})]))
            if t == 2:
                diag = {"diagnosis": {"hypothesis": "unknown", "supporting_evidence": [], "counterevidence": [],
                                      "av_consistency": "unknown", "verification_question": "what is heard"}}
                return Resp(Msg("THINK " + json.dumps(diag), [call(2, "audio_observer", {
                    "interval": {"start_sec": 0, "end_sec": 4}, "query": "Describe the sound sources you hear."})]))
            return Resp(Msg("done", [call(3, "finish", {"answer": "Keyboard_musical"})]))
        OBSERVER_REQUESTS.append(kw)
        blind = bool(kw.get("extra_body", {}).get("audio_only"))
        images = sum(p.get("type") == "image_url" for m in kw["messages"] if isinstance(m.get("content"), list)
                     for p in m["content"])
        audit = {"mode": "audio_only_qa" if blind else "audio_visual_qa", "images": images,
                 "audio_samples": 64000, "processor_audio_tokens": 40}
        return Resp(SimpleNamespace(content="A steady sine tone."), audit)


class FakeOpenAI:
    def __init__(self, *a, **k):
        self.chat = SimpleNamespace(completions=Completions())
        self.base_url = "http://mock/v1"


def main():
    base = os.environ.get("AVDIAG_SMOKE_DIR", "/var/tmp")
    work = Path(tempfile.mkdtemp(prefix="avdiag_smoke_", dir=base))
    video = work / "tone.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x64:r=5:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(video)], check=True)
    bench = work / "bench.jsonl"
    bench.write_text(json.dumps({"id": "smoke:1", "question": QUESTION, "video_path": str(video), "duration": 4.0,
                                 "answer": "Keyboard_musical", "question_type": "multiple-choice"}) + "\n")
    profile = work / "profile.json"
    profile.write_text(json.dumps({
        "http": {"timeout_seconds": 5, "sdk_max_retries": 0},
        "planner": {"model": "mock-planner", "generation": {"temperature": 0.0}},
        "observer": {"model": "mock-observer", "generation": {"temperature": 0.0, "max_tokens": 64}},
        "experiment": {"audio": {"enabled": True}, "avdiag": {"enabled": True, "query_guard": True}},
        "sampling": {"enforce_hard_frame_budget": True, "scan_max_frames_per_slice": 30}}))
    os.environ.update(LENSWALK_QA_PROFILE=str(profile), LENSWALK_QA_AUDIT=str(work / "requests.jsonl"),
                      OPENAI_API_KEY="x", OPENAI_BASE_URL="http://mock/v1", TOOL_OPENAI_API_KEY="x",
                      TOOL_OPENAI_BASE_URL="http://mock/v1", MLLM_BACKEND="mock-observer")
    sys.path.insert(0, str(ROOT))
    os.chdir(work)
    import eval.infer_bench_summ_vcs as infer_mod
    import vcs.function.base_observer as base_observer
    infer_mod.OpenAI = FakeOpenAI
    base_observer.OpenAI = FakeOpenAI
    sys.argv = ["infer", "--tool_config", str(ROOT / "tool_configs/vcs_mma_avdiag_v1.yaml"), "--bench_name", str(bench),
                "--model_name_or_path", "mock-planner", "--max_turns", "5", "--batch_size", "1", "--workers", "1",
                "--data_start", "0", "--data_end", "1", "--system_prompt_ref", "VCS_REASON_PROMPT_AVDIAG",
                "--subject_registry", "False", "--use_subtitle", "False"]
    infer_mod.main()
    conv = [json.loads(l) for l in open(next(work.glob("results/**/all_conversations.jsonl")))]
    rec = conv[0]["avdiag"]
    tool_msgs = [m for m in conv[0]["chat_history"] if m.get("role") == "tool"]
    assert rec["guard_rejections"] == 1, rec
    assert rec["blind_listening_used"] is True
    assert "[query rejected by AVDiag guard]" in tool_msgs[0]["content"]
    assert tool_msgs[1]["content"].startswith("[audio-only, no frames]")
    assert conv[0]["answer"].strip() == "Keyboard_musical"
    assert len(OBSERVER_REQUESTS) == 1 and OBSERVER_REQUESTS[0]["extra_body"].get("audio_only") is True
    assert not any(p.get("type") == "image_url" for p in OBSERVER_REQUESTS[0]["messages"][1]["content"])
    assert rec["diagnoses"][1]["diagnosis"]["av_consistency"] == "unknown" and rec["diagnoses"][0]["diagnosis"] is None
    system = conv[0]["chat_history"][0]["content"]
    assert "Audio-Visual Diagnostic Protocol" in system and "{max_calls" not in system
    print("AVDiag smoke passed:", work, json.dumps({k: rec[k] for k in ("guard_rejections", "blind_listening_used",
                                                                   "diagnosis_compliance")}))


if __name__ == "__main__":
    main()
