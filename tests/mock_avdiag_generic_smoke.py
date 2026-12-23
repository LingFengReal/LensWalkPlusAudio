"""End-to-end mock run of AVDiag generic_v1 (docs/AVDIAG_GENERALIZATION_PLAN.md §5.2-5.4).

No GPU, no network; writes only under fresh /var/tmp directories. One video, four questions of different styles
in the unified AV-QA format (lenswalk_av_qa_v1), all through ONE profile and ONE code path:
  - a closed-set "audio content" question (heard), a yes/no "is X making sound" question (heard),
    a yes/no "do audio and visuals match" question (relation), an ordinary visual question (neither);
  - question_kind / parse_options / named_classes raise if called: the generic path never reads the question;
  - sentinel values in meta / group_id / split / answer never reach the Planner or the Observer;
  - the Planner's `Evidence needed:` line and finish.evidence_basis are logged;
  - finish is deferred only from the declaration + collected evidence (no_blind_listening, no_closed_set_check);
  - run twice: without and with the generic pre-diagnosis (no question-kind hint in the evidence block).
Run:  PYTHONPATH=. python tests/mock_avdiag_generic_smoke.py
"""
from __future__ import annotations

import hashlib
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
QUESTIONS = {
    "closed_heard": ("Which class best describes the audio content of this video? " + OPTS, "heard"),
    "yn_heard": ("Is the piano making sound in the audio? Answer 'yes' or 'no'.", "heard"),
    "yn_relation": ("Are the contexts of audio and visual content matching? Answer 'yes' or 'no'.", "relation"),
    "plain": ("What color is the screen? Answer with one word.", "neither"),
}
SENTINELS = ("SENTINEL_META_51d", "SENTINEL_GROUP_51d", "SENTINEL_SPLIT_51d", "SENTINEL_ANSWER_51d")
IV = {"start_sec": 0, "end_sec": 4}
LOCK = threading.Lock()
PLANNER_REQUESTS, OBSERVER_REQUESTS, JUDGE_REQUESTS = [], [], []


def which(user_text: str) -> str:
    for key, (q, _) in QUESTIONS.items():
        if q.split("?")[0] in user_text:
            return key
    raise AssertionError(user_text)


def finish(i, answer, basis):
    return call(i, "finish", {"answer": answer, "evidence_basis": basis})


def blind(i, candidates=None):
    args = {"interval": IV, "query": "Describe the sound sources you hear."}
    if candidates:
        args["candidates"] = candidates
    return call(i, "audio_observer", args)


def planner_turn(key: str, n: int, prediag: bool) -> Msg:
    """Scripted Planner; n = number of earlier assistant turns."""
    head = f"THINK: Evidence needed: {QUESTIONS[key][1]}" + ("\nPre-diagnosis: conflict" if prediag else "")
    if key == "closed_heard":            # finishes first; deferred unless blind listening already happened
        steps = [finish(1, "Keyboard_musical", "heard"), blind(2), finish(3, "Keyboard_musical", "heard")]
    elif key == "yn_heard":
        steps = [blind(1), finish(2, "yes", "heard")]
    elif key == "yn_relation":           # finishes before the closed-set check -> deferred once
        steps = [blind(1), finish(2, "no", "relation"), blind(3, ["sine tone", "piano"]), finish(4, "no", "relation")]
    else:
        steps = [finish(1, "blue", "neither")]
    return Msg(head if n == 0 else "THINK: continue.", [steps[min(n, len(steps) - 1)]])


class Completions:
    prediag = False

    def create(self, **kw):
        from utils.avdiag import PREDIAG_JUDGE_SYSTEM
        if not kw.get("tools") and kw["messages"][0].get("content") == PREDIAG_JUDGE_SYSTEM:
            with LOCK:                       # P2: question-free clip-level judge (Planner model, no tools)
                JUDGE_REQUESTS.append(kw)
            return Resp(Msg("The tone has no visible source.\nPre-diagnosis: conflict", []))
        if kw.get("tools"):
            with LOCK:
                PLANNER_REQUESTS.append(kw)
            msgs = kw["messages"]
            user = msgs[1]["content"]
            user = user if isinstance(user, str) else " ".join(p.get("text", "") for p in user)
            n = sum(m.get("role") == "assistant" for m in msgs)
            return Resp(planner_turn(which(user), n, Completions.prediag))
        with LOCK:
            OBSERVER_REQUESTS.append(kw)
        body = kw.get("extra_body", {})
        images = sum(p.get("type") == "image_url" for m in kw["messages"] if isinstance(m.get("content"), list)
                     for p in m["content"])
        if body.get("audio_only"):
            audit = {"mode": "audio_only_qa", "images": images, "audio_samples": 64000, "processor_audio_tokens": 40}
            text = "A steady 440 Hz sine tone (high)."
        elif body.get("audio_qa") is False:
            audit = {"mode": "visual_qa", "images": images, "audio_samples": 0}
            text = "A static blue screen; no visible sound source."
        else:
            audit = {"mode": "audio_visual_qa", "images": images, "audio_samples": 64000, "processor_audio_tokens": 40}
            text = "A blue screen; a steady tone is heard."
        return Resp(SimpleNamespace(content=text), audit)


class FakeOpenAI:
    def __init__(self, *a, **k):
        self.chat = SimpleNamespace(completions=Completions())
        self.base_url = "http://mock/v1"


def write_av_qa(work: Path, video: Path) -> Path:
    data = work / "bench.jsonl"
    rows = []
    for key, (q, evidence) in QUESTIONS.items():
        rows.append({"id": f"smoke:{key}", "question": q, "video_path": str(video), "duration": 4.0,
                     "question_type": "multiple-choice", "answer": SENTINELS[3], "answer_format": "free_text",
                     "group_id": SENTINELS[1], "split": SENTINELS[2],
                     "meta": {"evidence": evidence, "note": SENTINELS[0]}})
    payload = "".join(json.dumps(r) + "\n" for r in rows)
    data.write_text(payload)
    st = video.stat()
    data.with_suffix(".manifest.json").write_text(json.dumps({
        "kind": "lenswalk_av_qa_v1", "benchmark": "smoke", "questions": len(rows),
        "output_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "media_files": {str(video): {"size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns}},
        "asset_sha256": {}, "asr_to_planner": False}))
    return data


def run(prediag: bool) -> dict:
    work = Path(tempfile.mkdtemp(prefix=f"avdiag_generic_smoke_p{int(prediag)}_",
                                 dir=os.environ.get("AVDIAG_SMOKE_DIR", "/var/tmp")))
    video = work / "tone.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x64:r=5:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(video)], check=True)
    bench = write_av_qa(work, video)
    profile = work / "profile.json"
    profile.write_text(json.dumps({
        "http": {"timeout_seconds": 5, "sdk_max_retries": 0},
        "planner": {"model": "mock-planner", "generation": {"temperature": 0.0}},
        "observer": {"model": "mock-observer", "generation": {"temperature": 0.0, "max_tokens": 64}},
        "experiment": {"audio": {"enabled": True}, "avdiag": {
            "enabled": True, "rules": "generic_v1", "finish_guard": True, "pre_diagnosis": prediag}},
        "sampling": {"enforce_hard_frame_budget": True, "scan_max_frames_per_slice": 30}}))
    os.environ.update(LENSWALK_QA_PROFILE=str(profile), LENSWALK_QA_AUDIT=str(work / "requests.jsonl"),
                      OPENAI_API_KEY="x", OPENAI_BASE_URL="http://mock/v1", TOOL_OPENAI_API_KEY="x",
                      TOOL_OPENAI_BASE_URL="http://mock/v1", MLLM_BACKEND="mock-observer")
    os.chdir(work)
    PLANNER_REQUESTS.clear()
    OBSERVER_REQUESTS.clear()
    JUDGE_REQUESTS.clear()
    Completions.prediag = prediag
    import eval.infer_bench_summ_vcs as infer_mod
    import vcs.function.base_observer as base_observer
    infer_mod.OpenAI = FakeOpenAI
    base_observer.OpenAI = FakeOpenAI
    sys.argv = ["infer", "--tool_config", str(ROOT / "tool_configs/vcs_av_generic_v1.yaml"), "--bench_name", str(bench),
                "--model_name_or_path", "mock-planner", "--max_turns", "8", "--batch_size", "4", "--workers", "4",
                "--data_start", "0", "--data_end", "4", "--system_prompt_ref", "VCS_REASON_PROMPT_AVDIAG_GENERIC_V1",
                "--subject_registry", "False", "--use_subtitle", "False", "--inline_score", "False"]
    infer_mod.main()
    conv = {json.loads(l)["sample_id"]: json.loads(l)
            for l in open(next(work.glob("results/**/all_conversations.jsonl")))}
    assert len(conv) == 4, conv.keys()

    # No dataset-side field reaches any model.
    for req in PLANNER_REQUESTS + OBSERVER_REQUESTS + JUDGE_REQUESTS:
        blob = json.dumps(req.get("messages"), ensure_ascii=False) + json.dumps(req.get("tools"), ensure_ascii=False)
        assert not [s for s in SENTINELS if s in blob], "dataset-side field leaked into a model request"
    finish_schema = next(t["function"] for t in PLANNER_REQUESTS[0]["tools"] if t["function"]["name"] == "finish")
    assert "evidence_basis" in finish_schema["parameters"]["properties"]

    out = {}
    for key, (q, evidence) in QUESTIONS.items():
        c = conv[f"smoke:{key}"]
        sysmsg = c["chat_history"][0]["content"]
        assert "### Audio-Visual Evidence Protocol" in sysmsg and "Audio Content Questions" not in sysmsg
        user = c["chat_history"][1]["content"]
        user = user if isinstance(user, str) else " ".join(p.get("text", "") for p in user)
        g = c["avdiag"]["generic"]
        assert g["evidence_needed"] == evidence and g["evidence_needed_turn"] == 0, g
        assert g["evidence_basis"] == evidence, g
        assert c["score"] == 0.0                     # inline scoring off
        if prediag:
            assert "Pre-diagnosis evidence" in user and avdiag_request() in user
            assert "AUDIO question" not in user and "ALIGNMENT" not in user
            assert "A separate judge that did not see the question" in sysmsg
            assert "without the question] conflict. Reason: The tone has no visible source." in user
            assert c["avdiag"]["pre_diagnosis"]["judgment"] == "conflict"
            assert c["avdiag"]["pre_diagnosis"]["judge_reason"] == "The tone has no visible source."
        else:
            assert "Pre-diagnosis" not in user and "pre_diagnosis" not in c["avdiag"]
        out[key] = [d["reason"] for d in g["deferrals"]]
    return out


def avdiag_request() -> str:
    from utils.avdiag import PREDIAG_GENERIC_REQUEST_JUDGED
    return PREDIAG_GENERIC_REQUEST_JUDGED


def main():
    import utils.avdiag as avdiag

    def boom(*a, **k):
        raise AssertionError("question text parsed under generic_v1")
    avdiag.question_kind = avdiag.parse_options = avdiag.named_classes = boom
    start = os.getcwd()
    no_pd = run(prediag=False)
    os.chdir(start)
    pd = run(prediag=True)
    os.chdir(start)
    assert no_pd == {"closed_heard": ["no_blind_listening"], "yn_heard": [],
                     "yn_relation": ["no_closed_set_check"], "plain": []}, no_pd
    # The pre-diagnosis already listened blind; its judge said conflict, so heard-based finishes without a
    # closed-set check are deferred (P4), and the relation question still needs its closed-set check.
    assert pd == {"closed_heard": ["prediag_conflict_unverified"], "yn_heard": ["prediag_conflict_unverified"],
                  "yn_relation": ["no_closed_set_check"], "plain": []}, pd
    # one judge call per clip (all four questions share one video), and the judge never sees a question
    assert len(JUDGE_REQUESTS) == 1, len(JUDGE_REQUESTS)
    assert not any(q in json.dumps(JUDGE_REQUESTS) for q, _ in QUESTIONS.values())
    print("AVDiag generic_v1 smoke passed:", json.dumps({"no_prediag": no_pd, "prediag": pd}))


if __name__ == "__main__":
    main()
