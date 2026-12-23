"""End-to-end mock run of AVDiag M3 (pre-diagnosis) + M4 (source tags) on top of V6.

No GPU, no network; writes only under a fresh /var/tmp directory.
Three questions (audio / visual / alignment) on ONE video run concurrently:
  - the two pre-diagnosis observations (blind listening + visual-only segment) are executed once and shared;
  - the visual-only request carries frames, no audio, audio_qa=False;
  - every Planner question carries the pre-diagnosis evidence block (no synthetic turn); the first-turn judgment is logged;
  - a Planner attempt to pass avdiag_visual_only is stripped (its segment call still carries audio);
  - the audio-visual observer gets the M4 system prompt and its tags are counted.
Run:  PYTHONPATH=. python tests/mock_avdiag_m3m4_smoke.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.mock_avdiag_smoke import Msg, Resp, call  # noqa: E402

OPTS = "Options: Accordion, Cat, Keyboard_musical, Singing_bowl, Waterfall. Answer using a single class name."
AUDIO_Q = "Which class best describes the audio content of this video? " + OPTS
VISUAL_Q = "Which class best describes the visual content of this video? " + OPTS
MATCH_Q = "Does the audio and video align? Answer 'yes' or 'no'."
OBSERVER_REQUESTS = []
LOCK = threading.Lock()
IV = {"start_sec": 0, "end_sec": 4}


class Completions:
    def create(self, **kw):
        if kw.get("tools"):
            msgs = kw["messages"]
            user = msgs[1]["content"]
            assert "Pre-diagnosis evidence" in user and "[(B) visual only, no audio]" in user, user
            assert not any(str(m.get("tool_call_id", "")).startswith("avdiag_prediag_") for m in msgs)
            n_tool = sum(m.get("role") == "tool" for m in msgs)
            if n_tool == 0:   # first turn: judge, then one tagged AV look (with a forged visual-only switch)
                return Resp(Msg("THINK: A hears a sine tone, B sees a blue screen. Pre-diagnosis: conflict",
                                [call(1, "segment_observer", {"interval": IV, "query": "Describe the scene.",
                                                              "avdiag_visual_only": True})]))
            answer = "no" if "align" in user else "Keyboard_musical"
            return Resp(Msg("done", [call(2, "finish", {"answer": answer})]))
        with LOCK:
            OBSERVER_REQUESTS.append(kw)
        body = kw.get("extra_body", {})
        images = sum(p.get("type") == "image_url" for m in kw["messages"] if isinstance(m.get("content"), list)
                     for p in m["content"])
        audios = sum(p.get("type") == "input_audio" for m in kw["messages"] if isinstance(m.get("content"), list)
                     for p in m["content"])
        if body.get("audio_only"):
            audit = {"mode": "audio_only_qa", "images": images, "audio_samples": 64000, "processor_audio_tokens": 40}
            text = "A steady 440 Hz sine tone (high)."
        elif body.get("audio_qa") is False:
            audit = {"mode": "visual_qa", "images": images, "audio_samples": 16000 * audios}
            text = "A static blue screen; no visible sound source."
        else:
            audit = {"mode": "audio_visual_qa", "images": images, "audio_samples": 64000, "processor_audio_tokens": 40}
            text = "[visual] blue screen. [audio] [heard] sine tone (high). [audio] [inferred-from-visual] none."
        return Resp(SimpleNamespace(content=text), audit)


class FakeOpenAI:
    def __init__(self, *a, **k):
        self.chat = SimpleNamespace(completions=Completions())
        self.base_url = "http://mock/v1"


def main():
    work = Path(tempfile.mkdtemp(prefix="avdiag_m3m4_smoke_", dir=os.environ.get("AVDIAG_SMOKE_DIR", "/var/tmp")))
    video = work / "tone.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x64:r=5:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(video)], check=True)
    bench = work / "bench.jsonl"
    rows = [{"id": "smoke:audio", "question": AUDIO_Q, "answer": "Keyboard_musical"},
            {"id": "smoke:visual", "question": VISUAL_Q, "answer": "Keyboard_musical"},
            {"id": "smoke:match", "question": MATCH_Q, "answer": "no"}]
    bench.write_text("".join(json.dumps({**r, "video_path": str(video), "duration": 4.0,
                                         "question_type": "multiple-choice"}) + "\n" for r in rows))
    profile = work / "profile.json"
    profile.write_text(json.dumps({
        "http": {"timeout_seconds": 5, "sdk_max_retries": 0},
        "planner": {"model": "mock-planner", "generation": {"temperature": 0.0}},
        "observer": {"model": "mock-observer", "generation": {"temperature": 0.0, "max_tokens": 64}},
        "experiment": {"audio": {"enabled": True}, "avdiag": {
            "enabled": True, "query_guard": True, "rules": "v2", "blind_options": False, "match_verify": False,
            "source_tags": True, "pre_diagnosis": True}},
        "sampling": {"enforce_hard_frame_budget": True, "scan_max_frames_per_slice": 30}}))
    os.environ.update(LENSWALK_QA_PROFILE=str(profile), LENSWALK_QA_AUDIT=str(work / "requests.jsonl"),
                      OPENAI_API_KEY="x", OPENAI_BASE_URL="http://mock/v1", TOOL_OPENAI_API_KEY="x",
                      TOOL_OPENAI_BASE_URL="http://mock/v1", MLLM_BACKEND="mock-observer")
    os.chdir(work)
    import eval.infer_bench_summ_vcs as infer_mod
    import vcs.function.base_observer as base_observer
    infer_mod.OpenAI = FakeOpenAI
    base_observer.OpenAI = FakeOpenAI
    sys.argv = ["infer", "--tool_config", str(ROOT / "tool_configs/vcs_mma_avdiag_v3.yaml"), "--bench_name", str(bench),
                "--model_name_or_path", "mock-planner", "--max_turns", "8", "--batch_size", "3", "--workers", "3",
                "--data_start", "0", "--data_end", "3", "--system_prompt_ref", "VCS_REASON_PROMPT_AVDIAG_V2_FREE",
                "--subject_registry", "False", "--use_subtitle", "False"]
    infer_mod.main()
    conv = {json.loads(l)["sample_id"]: json.loads(l)
            for l in open(next(work.glob("results/**/all_conversations.jsonl")))}
    assert len(conv) == 3

    blind = [r for r in OBSERVER_REQUESTS if r.get("extra_body", {}).get("audio_only")]
    visual_only = [r for r in OBSERVER_REQUESTS if r.get("extra_body", {}).get("audio_qa") is False]
    av = [r for r in OBSERVER_REQUESTS if r.get("extra_body", {}).get("audio_qa") is True
          and not r["extra_body"].get("audio_only")]
    # pre-diagnosis executed once for the shared video
    assert len(blind) == 1 and len(visual_only) == 1 and len(av) == 3, [r.get("extra_body") for r in OBSERVER_REQUESTS]
    vparts = visual_only[0]["messages"][1]["content"]
    assert any(p.get("type") == "image_url" for p in vparts)
    assert not any(p.get("type") == "input_audio" for p in vparts)
    assert "[inferred-from-visual]" not in visual_only[0]["messages"][0]["content"]
    # Planner-forged visual-only switch was stripped: AV calls keep audio and the M4 prompt
    for r in av:
        assert any(p.get("type") == "input_audio" for p in r["messages"][1]["content"])
        assert "[inferred-from-visual]" in r["messages"][0]["content"]
    assert all("avdiag_visual_only" not in json.dumps(r.get("extra_body", {})) for r in OBSERVER_REQUESTS)

    shared = []
    for sid, c in conv.items():
        sysmsg = c["chat_history"][0]["content"]
        assert "Audio Source Tags" in sysmsg and "Pre-diagnosis (done automatically" in sysmsg
        roles = [m["role"] for m in c["chat_history"]]
        assert roles[:3] == ["system", "user", "assistant"], roles          # no synthetic pre-diagnosis turn
        user = c["chat_history"][1]["content"]
        user = user if isinstance(user, str) else " ".join(p.get("text", "") for p in user)
        assert "[(A) blind listening, audio only]" in user and "A steady 440 Hz sine tone" in user, user
        assert "[(B) visual only, no audio] A static blue screen" in user, user
        assert c["chat_history"][2]["content"].strip(), "first Planner turn must not be empty"
        pd = c["avdiag"]["pre_diagnosis"]
        assert pd["state"] == "done" and pd["judgment"] == "conflict" and pd["error"] is None, pd
        shared.append(pd["shared_cached_observations"])
        st = c["avdiag"]["source_tags"]
        assert st == {"av_observations": 1, "tagged_observations": 1, "heard": 1, "inferred_from_visual": 1}, st
        assert c["avdiag"]["guard_rejections"] == 0 and c["avdiag"]["blind_listening_used"] is True
    assert sorted(shared) == [False, True, True], shared
    assert conv["smoke:match"]["answer"].strip() == "no"
    print("AVDiag M3+M4 smoke passed:", work)


if __name__ == "__main__":
    main()
