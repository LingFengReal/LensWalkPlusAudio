"""End-to-end mock run of the AVDiag v2 (V5) loop: option injection + alignment finish deferral.

No GPU, no network; writes only under a fresh /var/tmp directory.
  Audio question:     audio_observer(candidates=["Cat"]) -> the loop overrides it with the full option list;
                      finish.
  Alignment question: audio_observer (free) -> finish("no") is deferred once -> audio_observer with two
                      candidates (verification) -> finish("yes") is accepted.
Run:  PYTHONPATH=. python tests/mock_avdiag_v5_smoke.py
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
sys.path.insert(0, str(ROOT))
from tests.mock_avdiag_smoke import Msg, Resp, call  # noqa: E402

AUDIO_Q = ("Which class best describes the audio content of this video? Options: Accordion, Cat, "
           "Keyboard_musical, Singing_bowl, Waterfall. Answer using a single class name.")
MATCH_Q = "Does the audio and video align? Answer 'yes' or 'no'."
OBSERVER_REQUESTS = []
IV = {"start_sec": 0, "end_sec": 4}


class Completions:
    def create(self, **kw):
        if kw.get("tools"):
            offered = {x["function"]["name"] for x in kw["tools"]}
            assert "audio_observer" in offered, sorted(offered)
            user = next(m["content"] for m in kw["messages"] if m["role"] == "user")
            n_tool = sum(m.get("role") == "tool" for m in kw["messages"])
            if "audio content" in user:
                if n_tool == 0:
                    return Resp(Msg("listen", [call(1, "audio_observer", {
                        "interval": IV, "query": "Describe the sound sources you hear.", "candidates": ["Cat"]})]))
                return Resp(Msg("done", [call(2, "finish", {"answer": "Keyboard_musical"})]))
            script = [
                ("listen", "audio_observer", {"interval": IV, "query": "Describe the sound sources you hear."}),
                ("mismatch?", "finish", {"answer": "no"}),
                ("verify", "audio_observer", {"interval": IV, "query": "Rate these sources.",
                                              "candidates": ["sound of a blue screen hum", "sine tone"]}),
                ("done", "finish", {"answer": "yes"}),
            ]
            text, name, args = script[min(n_tool, 3)]
            return Resp(Msg(text, [call(10 + n_tool, name, args)]))
        OBSERVER_REQUESTS.append(kw)
        images = sum(p.get("type") == "image_url" for m in kw["messages"] if isinstance(m.get("content"), list)
                     for p in m["content"])
        audit = {"mode": "audio_only_qa" if kw.get("extra_body", {}).get("audio_only") else "audio_visual_qa",
                 "images": images, "audio_samples": 64000, "processor_audio_tokens": 40}
        return Resp(SimpleNamespace(content="A steady sine tone. Best match: Keyboard_musical"), audit)


class FakeOpenAI:
    def __init__(self, *a, **k):
        self.chat = SimpleNamespace(completions=Completions())
        self.base_url = "http://mock/v1"


def main():
    work = Path(tempfile.mkdtemp(prefix="avdiag_v5_smoke_", dir=os.environ.get("AVDIAG_SMOKE_DIR", "/var/tmp")))
    video = work / "tone.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x64:r=5:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(video)], check=True)
    bench = work / "bench.jsonl"
    rows = [{"id": "smoke:audio", "question": AUDIO_Q, "answer": "Keyboard_musical"},
            {"id": "smoke:match", "question": MATCH_Q, "answer": "yes"}]
    bench.write_text("".join(json.dumps({**r, "video_path": str(video), "duration": 4.0,
                                         "question_type": "multiple-choice"}) + "\n" for r in rows))
    profile = work / "profile.json"
    profile.write_text(json.dumps({
        "http": {"timeout_seconds": 5, "sdk_max_retries": 0},
        "planner": {"model": "mock-planner", "generation": {"temperature": 0.0}},
        "observer": {"model": "mock-observer", "generation": {"temperature": 0.0, "max_tokens": 64}},
        "experiment": {"audio": {"enabled": True}, "avdiag": {
            "enabled": True, "query_guard": True, "rules": "v2", "blind_options": True, "match_verify": True}},
        "sampling": {"enforce_hard_frame_budget": True, "scan_max_frames_per_slice": 30}}))
    os.environ.update(LENSWALK_QA_PROFILE=str(profile), LENSWALK_QA_AUDIT=str(work / "requests.jsonl"),
                      OPENAI_API_KEY="x", OPENAI_BASE_URL="http://mock/v1", TOOL_OPENAI_API_KEY="x",
                      TOOL_OPENAI_BASE_URL="http://mock/v1", MLLM_BACKEND="mock-observer")
    os.chdir(work)
    import eval.infer_bench_summ_vcs as infer_mod
    import vcs.function.base_observer as base_observer
    infer_mod.OpenAI = FakeOpenAI
    base_observer.OpenAI = FakeOpenAI
    sys.argv = ["infer", "--tool_config", str(ROOT / "tool_configs/vcs_mma_avdiag_v2.yaml"), "--bench_name", str(bench),
                "--model_name_or_path", "mock-planner", "--max_turns", "8", "--batch_size", "1", "--workers", "1",
                "--data_start", "0", "--data_end", "2", "--system_prompt_ref", "VCS_REASON_PROMPT_AVDIAG_V2",
                "--subject_registry", "False", "--use_subtitle", "False"]
    infer_mod.main()
    conv = {json.loads(l)["sample_id"]: json.loads(l)
            for l in open(next(work.glob("results/**/all_conversations.jsonl")))}
    a, m = conv["smoke:audio"], conv["smoke:match"]
    assert "NEITHER is authoritative" in a["chat_history"][0]["content"]
    # audio question: full option list injected, de-authorized result tag
    assert a["avdiag"]["options_injected"] == 1 and a["avdiag"]["finish_deferred"] == 0, a["avdiag"]
    texts = [r["messages"][1]["content"][0]["text"] for r in OBSERVER_REQUESTS]   # sessions interleave
    first = next(t for t in texts if "Accordion" in t)
    assert all(o in first for o in ("Accordion", "Cat", "Keyboard_musical", "Singing_bowl", "Waterfall", "none of these"))
    assert "Best match:" in first
    tool_a = [x for x in a["chat_history"] if x.get("role") == "tool"]
    assert tool_a[0]["content"].startswith("[blind listener, audio only;")
    # alignment question: one deferral, one verification, final yes accepted
    tool_m = [x["content"] for x in m["chat_history"] if x.get("role") == "tool"]
    assert m["avdiag"]["finish_deferred"] == 1 and m["avdiag"]["verification_calls"] == 1, m["avdiag"]
    assert m["avdiag"]["guard_rejections"] == 0
    assert tool_m[1].startswith("[finish deferred by AVDiag]"), tool_m
    assert m["answer"].strip() == "yes"
    verify = next(t for t in texts if "Rate these sources." in t)
    assert len(texts) == 3 and sum("Candidate sound sources" in t for t in texts) == 2   # free match call has none
    assert "sine tone" in verify and "none of these" in verify and "Keyboard_musical" not in verify
    assert all(not any(p.get("type") == "image_url" for p in r["messages"][1]["content"]) for r in OBSERVER_REQUESTS)
    print("AVDiag V5 smoke passed:", work, json.dumps({"audio": a["avdiag"]["options_injected"],
                                                       "match": {k: m["avdiag"][k] for k in
                                                                 ("finish_deferred", "verification_calls")}}))


if __name__ == "__main__":
    main()
