"""AVDiag M1 (blind listening) and M2 (diagnostic state, neutral-query guard)."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from utils import avdiag
from utils.avdiag import extract_diagnosis, guard_message, named_classes, parse_options, question_kind

AUDIO_Q = ("Which class best describes the audio content of this video? Options: Accordion, Cat, "
           "Keyboard_musical, Singing, Singing_bowl, Waterfall. Answer using a single class name.")
VISUAL_Q = AUDIO_Q.replace("audio content", "visual content")
MATCH_Q = "Does the audio and video align? Answer 'yes' or 'no'."


def _profile(tmp_path, monkeypatch, avdiag_block=None, audio=True):
    p = tmp_path / "profile.json"
    exp = {"audio": {"enabled": audio}}
    if avdiag_block is not None:
        exp["avdiag"] = avdiag_block
    p.write_text(json.dumps({
        "experiment": exp, "http": {"timeout_seconds": 5, "sdk_max_retries": 0},
        "observer": {"model": "MiniCPM-o-4_5", "generation": {"temperature": 0.0, "max_tokens": 64}}}))
    monkeypatch.setenv("LENSWALK_QA_PROFILE", str(p))
    monkeypatch.setenv("LENSWALK_QA_AUDIT", str(tmp_path / "audit.jsonl"))
    return p


def test_question_kind_and_options():
    assert question_kind(AUDIO_Q) == "audio"
    assert question_kind(VISUAL_Q) == "visual"
    assert question_kind(MATCH_Q) == "match"
    assert parse_options(AUDIO_Q) == ["Accordion", "Cat", "Keyboard_musical", "Singing", "Singing_bowl", "Waterfall"]


def test_named_classes_word_boundaries():
    opts = parse_options(AUDIO_Q)
    assert named_classes("Is it a keyboard musical instrument?", opts) == ["Keyboard_musical"]
    assert named_classes("Describe the category of sound", opts) == []          # 'cat' inside 'category'
    assert set(named_classes("singing bowl or singing?", opts)) == {"Singing", "Singing_bowl"}
    assert named_classes("Describe the sound sources you hear", opts) == []


def test_guard_inactive_without_profile(monkeypatch):
    monkeypatch.delenv("LENSWALK_QA_PROFILE", raising=False)
    assert guard_message("segment_observer", {"query": "Is it a waterfall?"}, AUDIO_Q, False) is None


def test_guard_rules(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, {"enabled": True, "query_guard": True})
    msg = guard_message("segment_observer", {"query": "Is it a waterfall sound?"}, AUDIO_Q, False)
    assert msg and "Waterfall" in msg and "audio_observer" in msg
    assert guard_message("audio_observer", {"query": "Is it a waterfall?"}, AUDIO_Q, False)  # blind query too
    assert guard_message("segment_observer", {"query": "Describe the sound sources"}, AUDIO_Q, False) is None
    assert guard_message("segment_observer", {"query": "Is it a waterfall?"}, AUDIO_Q, True) is None  # after blind
    assert guard_message("segment_observer", {"query": "Is it a waterfall?"}, VISUAL_Q, False) is None
    assert guard_message("segment_observer", {"query": "Is it a waterfall?"}, MATCH_Q, False) is None
    assert guard_message("finish", {"answer": "Waterfall"}, AUDIO_Q, False) is None


def test_guard_off_when_only_prompt_enabled(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, {"enabled": True, "query_guard": False})
    assert guard_message("segment_observer", {"query": "Is it a waterfall?"}, AUDIO_Q, False) is None


def test_extract_diagnosis():
    text = ('THINK: the scan says water.\n{"diagnosis": {"hypothesis": "Waterfall", "supporting_evidence": ["a"], '
            '"counterevidence": ["speech about blending"], "av_consistency": "unknown", '
            '"verification_question": "listen to 0-2 s"}}\nACT: audio_observer')
    d = extract_diagnosis(text)
    assert d["hypothesis"] == "Waterfall" and d["counterevidence"] == ["speech about blending"]
    assert extract_diagnosis("no json here") is None
    assert extract_diagnosis('{"interval": {"start_sec": 0}}') is None


def test_avdiag_prompt_formats(monkeypatch):
    from eval.infer_bench_summ_vcs import _resolve_prompt
    p = _resolve_prompt("VCS_REASON_PROMPT_AVDIAG", max_calls=8)
    assert "{max_calls" not in p and '{"diagnosis": {"hypothesis"' in p
    assert p.startswith(_resolve_prompt("VCS_REASON_PROMPT", max_calls=8))


def _tone(tmp_path):
    video = tmp_path / "tone.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=5:d=3",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=3",
                    "-c:v", "libx264", "-c:a", "pcm_s16le", "-y", str(video)], check=True)
    return str(video)


def test_audio_observer_never_sends_frames(tmp_path, monkeypatch):
    from vcs.function.audio_observer import AudioOnlyObserver
    video = _tone(tmp_path)
    obs = AudioOnlyObserver(openai_key="EMPTY", openai_base_url="http://127.0.0.1:9/v1", mllm_backend="MiniCPM-o-4_5")
    calls = []

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    calls.append(kw)
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="a 440 Hz tone"))])

    monkeypatch.setattr(obs, "_build_api_client", lambda: (Fake, "MiniCPM-o-4_5"))
    params = {"interval": {"start_sec": 0, "end_sec": 3}, "query": "Describe the sound", "video_path": video}
    monkeypatch.delenv("LENSWALK_QA_PROFILE", raising=False)
    with pytest.raises(ValueError, match="raw-audio"):
        obs._func_call(params)                      # blind listening requires the audio policy
    _profile(tmp_path, monkeypatch, None)
    text, payload = obs._func_call(params)
    assert text.startswith("[audio-only, no frames]") and "440" in text
    kw = calls[-1]
    assert kw["extra_body"] == {"audio_qa": True, "audio_only": True}
    parts = kw["messages"][1]["content"]
    assert not any(p.get("type") == "image_url" for p in parts)
    assert sum(p.get("type") == "input_audio" for p in parts) == 1
    assert payload["used_budget"]["sampled_frames_count"] == 0


def test_runtime_blind_contract(tmp_path, monkeypatch):
    from utils.qa_runtime import build_qa_client
    _profile(tmp_path, monkeypatch, None)
    replies = []

    class Resp:
        def __init__(self, audit):
            self.audit = audit

        def model_dump(self, mode=None):
            return {"choices": [], "input_audit": self.audit}

    def factory(**kw):
        return SimpleNamespace(base_url="http://x", chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **req: replies.pop(0))))

    client = build_qa_client(factory, role="observer", api_key="EMPTY", base_url="http://x")
    ok = {"mode": "audio_only_qa", "images": 0, "audio_samples": 160000, "processor_audio_tokens": 100}
    replies.append(Resp(ok))
    client.chat.completions.create(model="MiniCPM-o-4_5", messages=[], extra_body={"audio_only": True})
    for bad in ({**ok, "images": 3}, {**ok, "mode": "audio_visual_qa"}):
        replies.append(Resp(bad))
        with pytest.raises(ValueError):
            client.chat.completions.create(model="MiniCPM-o-4_5", messages=[], extra_body={"audio_only": True})
    # A normal audio-visual request still requires audio_visual_qa.
    replies.append(Resp({**ok, "mode": "audio_visual_qa", "images": 20}))
    client.chat.completions.create(model="MiniCPM-o-4_5", messages=[])


# ---- AVDiag v2 (V5) ---------------------------------------------------------------------------
V2 = {"enabled": True, "query_guard": True, "rules": "v2", "blind_options": True, "match_verify": True}


def test_v2_prompt_formats():
    from eval.infer_bench_summ_vcs import _resolve_prompt
    p = _resolve_prompt("VCS_REASON_PROMPT_AVDIAG_V2", max_calls=8)
    assert '{"diagnosis": {"hypothesis"' in p and "NEITHER is authoritative" in p
    assert "Never switch to the visuals" not in p and "closed-set verification" in p


def test_normalize_candidates():
    assert avdiag.normalize_candidates("cat meowing; dog howling, cat meowing , none") == ["cat meowing", "dog howling"]
    assert avdiag.normalize_candidates(["a", "A", None, "none of these"]) == ["a"]
    assert avdiag.normalize_candidates(42) == []
    assert len(avdiag.normalize_candidates([str(i) for i in range(20)])) == avdiag.MAX_CANDIDATES


def test_prepare_blind_call(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, V2)
    r = avdiag.prepare_blind_call("audio_observer", {"query": "Describe", "candidates": ["Cat"]}, AUDIO_Q)
    assert r["options_injected"] and r["arguments"]["candidates"] == parse_options(AUDIO_Q)   # full list overrides
    r = avdiag.prepare_blind_call("audio_observer", {"query": "q", "candidates": "cat yowl; dog howl"}, MATCH_Q)
    assert r["verification"] and r["arguments"]["candidates"] == ["cat yowl", "dog howl"]
    r = avdiag.prepare_blind_call("audio_observer", {"query": "q", "candidates": ["cat yowl"]}, MATCH_Q)
    assert not r["verification"]
    r = avdiag.prepare_blind_call("audio_observer", {"query": "q", "candidates": []}, MATCH_Q)
    assert "candidates" not in r["arguments"]
    assert avdiag.prepare_blind_call("segment_observer", {"query": "q"}, AUDIO_Q)["arguments"] is None
    _profile(tmp_path, monkeypatch, {"enabled": True, "query_guard": True})                     # V4: inert
    assert avdiag.prepare_blind_call("audio_observer", {"query": "q"}, AUDIO_Q)["arguments"] is None


def test_finish_guard(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, V2)
    assert avdiag.finish_guard_message("finish", MATCH_Q, False, False, 3)
    assert avdiag.finish_guard_message("finish", MATCH_Q, True, False, 3) is None        # verified
    assert avdiag.finish_guard_message("finish", MATCH_Q, False, True, 3) is None        # once only
    assert avdiag.finish_guard_message("finish", MATCH_Q, False, False, 1) is None       # no room left
    assert avdiag.finish_guard_message("finish", AUDIO_Q, False, False, 3) is None
    assert avdiag.finish_guard_message("audio_observer", MATCH_Q, False, False, 3) is None
    _profile(tmp_path, monkeypatch, {**V2, "match_verify": False})
    assert avdiag.finish_guard_message("finish", MATCH_Q, False, False, 3) is None


def test_audio_observer_candidates(tmp_path, monkeypatch):
    from vcs.function.audio_observer import AudioOnlyObserver, shuffled_candidates
    video = _tone(tmp_path)
    obs = AudioOnlyObserver(openai_key="EMPTY", openai_base_url="http://127.0.0.1:9/v1", mllm_backend="MiniCPM-o-4_5",
                            result_prefix="[blind listener]")
    calls = []

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    calls.append(kw)
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="tone. Best match: none of these"))])

    monkeypatch.setattr(obs, "_build_api_client", lambda: (Fake, "MiniCPM-o-4_5"))
    _profile(tmp_path, monkeypatch, V2)
    cands = ["Cat", "Waterfall", "Accordion"]
    text, payload = obs._func_call({"interval": {"start_sec": 0, "end_sec": 3}, "query": "Describe the sound",
                                    "video_path": video, "candidates": cands})
    assert text.startswith("[blind listener] ")
    prompt = calls[-1]["messages"][1]["content"][0]["text"]
    order = shuffled_candidates(cands)
    assert order == shuffled_candidates(list(reversed(cands))) and order[-1] == "none of these"   # deterministic
    assert "; ".join(order) in prompt and "Best match:" in prompt
    assert not any(p.get("type") == "image_url" for p in calls[-1]["messages"][1]["content"])
    obs._func_call({"interval": {"start_sec": 0, "end_sec": 3}, "query": "Describe", "video_path": video})
    assert "Candidate sound sources" not in calls[-1]["messages"][1]["content"][0]["text"]


def test_real_match_question_kind():
    import pathlib
    path = pathlib.Path("/export/space0/li-l/MultiTest/MMA_Bench/prepared/mma_va_pilot150_seed42.jsonl")
    if not path.exists():
        pytest.skip("pilot input not available")
    rows = [json.loads(l) for l in path.open()]
    kinds = {(r["mma"]["question_kind"], question_kind(r["question"])) for r in rows}
    assert kinds == {("audio", "audio"), ("visual", "visual"), ("match", "match")}
    assert all(parse_options(r["question"]) for r in rows if r["mma"]["question_kind"] == "audio")


def test_full_option_list_reaches_listener(tmp_path, monkeypatch):
    """Regression (2026-11-26): the 49 MMA options were truncated to the first 8 before the listener."""
    from vcs.function.audio_observer import AudioOnlyObserver, LONG_LIST
    opts = [f"Class_{i:02d}" for i in range(49)]
    q = f"Which class best describes the audio content of this video? Options: {', '.join(opts)}. Answer using a single class name."
    _profile(tmp_path, monkeypatch, V2)
    r = avdiag.prepare_blind_call("audio_observer", {"query": "Describe"}, q)
    assert r["arguments"]["candidates"] == opts
    long_planner = avdiag.prepare_blind_call("audio_observer", {"query": "q", "candidates": opts}, MATCH_Q)
    assert len(long_planner["arguments"]["candidates"]) == avdiag.MAX_CANDIDATES      # Planner lists stay capped
    video = _tone(tmp_path)
    obs = AudioOnlyObserver(openai_key="EMPTY", openai_base_url="http://127.0.0.1:9/v1", mllm_backend="MiniCPM-o-4_5")
    calls = []

    class Fake:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    calls.append(kw)
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Best match: none of these"))])

    monkeypatch.setattr(obs, "_build_api_client", lambda: (Fake, "MiniCPM-o-4_5"))
    obs._func_call({"interval": {"start_sec": 0, "end_sec": 3}, "query": "Describe", "video_path": video,
                    "candidates": r["arguments"]["candidates"]})
    prompt = calls[-1]["messages"][1]["content"][0]["text"]
    assert all(o in prompt for o in opts) and "up to three candidates" in prompt and len(opts) > LONG_LIST
    obs._func_call({"interval": {"start_sec": 0, "end_sec": 3}, "query": "Describe", "video_path": video,
                    "candidates": ["a", "b"]})
    assert "rate EACH candidate" in calls[-1]["messages"][1]["content"][0]["text"]


def test_v6_free_listening(tmp_path, monkeypatch):
    from eval.infer_bench_summ_vcs import _resolve_prompt
    p = _resolve_prompt("VCS_REASON_PROMPT_AVDIAG_V2_FREE", max_calls=8)
    assert "automatically receives the full option list" not in p and "Map what it describes" in p
    assert "closed-set verification" in p and '{"diagnosis": {"hypothesis"' in p
    _profile(tmp_path, monkeypatch, {**V2, "blind_options": False})
    r = avdiag.prepare_blind_call("audio_observer", {"query": "Describe the sound"}, AUDIO_Q)
    assert not r["options_injected"] and r["arguments"] is None                       # nothing injected
    assert avdiag.prepare_blind_call("audio_observer", {"query": "q", "candidates": ["a", "b"]}, MATCH_Q)["verification"]
    assert avdiag.finish_guard_message("finish", MATCH_Q, False, False, 3)            # match verification kept


# ---- AVDiag M4 (source tags) and M3 (pre-diagnosis), 2026-12-08 --------------------------------

def test_m3_m4_inert_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("LENSWALK_QA_PROFILE", raising=False)
    assert avdiag.system_prompt_addendum() == ""
    _profile(tmp_path, monkeypatch, {"enabled": True, "rules": "v2"})      # V6-style block: unchanged
    assert avdiag.system_prompt_addendum() == ""
    assert not avdiag.source_tags_enabled() and not avdiag.prediag_enabled()


def test_m3_m4_addendum(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, {"enabled": True, "source_tags": True})
    add = avdiag.system_prompt_addendum()
    assert "[inferred-from-visual]" in add and "Pre-diagnosis" not in add
    _profile(tmp_path, monkeypatch, {"enabled": True, "source_tags": True, "pre_diagnosis": True})
    add = avdiag.system_prompt_addendum()
    assert "Audio Source Tags" in add and "Pre-diagnosis: consistent|conflict|unknown" in add


def test_m4_observer_prompt(tmp_path, monkeypatch):
    from vcs.function.base_observer import BaseVideoObserver
    from utils.qa_audio import AUDIO_SYSTEM_PROMPT, AUDIO_SYSTEM_PROMPT_SOURCE_TAGS
    obs = SimpleNamespace(system_prompt="VISUAL")
    build = BaseVideoObserver._build_messages
    _profile(tmp_path, monkeypatch, {"enabled": True, "rules": "v2"})
    assert build(obs, [])[0]["content"] == AUDIO_SYSTEM_PROMPT
    _profile(tmp_path, monkeypatch, {"enabled": True, "source_tags": True})
    assert build(obs, [])[0]["content"] == AUDIO_SYSTEM_PROMPT_SOURCE_TAGS
    assert build(obs, [], audio=False)[0]["content"] == "VISUAL"            # M3 visual-only call
    assert AUDIO_SYSTEM_PROMPT_SOURCE_TAGS.startswith(AUDIO_SYSTEM_PROMPT)


def test_count_source_tags():
    t = "[audio] [heard] piano (high). [audio] [Inferred-from-visual] key clicks. [heard] hum"
    assert avdiag.count_source_tags(t) == {"heard": 2, "inferred_from_visual": 1}


def test_prediag_calls_and_messages():
    calls = avdiag.prediag_calls(9.5)
    assert [c["name"] for c in calls] == ["audio_observer", "segment_observer"]
    assert all(c["arguments"]["interval"] == {"start_sec": 0.0, "end_sec": 9.5} for c in calls)
    assert calls[1]["arguments"][avdiag.VISUAL_ONLY_ARG] is True
    opts = parse_options(AUDIO_Q)
    assert not named_classes(avdiag.PREDIAG_AUDIO_QUERY + avdiag.PREDIAG_VISUAL_QUERY, opts)   # neutral
    results = [{**c, "text": f"obs{i}"} for i, c in enumerate(calls)]
    text = avdiag.prediag_text(results, AUDIO_Q)
    assert "[(A) blind listening, audio only] obs0" in text and "[(B) visual only, no audio] obs1" in text
    assert "AUDIO question" in text and "Pre-diagnosis: consistent|conflict|unknown" in text
    assert avdiag.VISUAL_ONLY_ARG not in text
    assert "VISUAL question" in avdiag.prediag_text(results, AUDIO_Q.replace("audio content", "visual content"))
    # appended to the existing user turn: no synthetic assistant / tool messages
    hist = [{"role": "system", "content": "s"}, {"role": "user", "content": AUDIO_Q}]
    avdiag.append_prediag(hist, results, AUDIO_Q)
    assert [m["role"] for m in hist] == ["system", "user"]
    assert hist[1]["content"].startswith(AUDIO_Q) and hist[1]["content"].endswith("Never reply with empty content.")
    hist = [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "q"}]}]
    avdiag.append_prediag(hist, results, "q")
    assert len(hist[1]["content"]) == 2 and "obs1" in hist[1]["content"][1]["text"]


def test_parse_prediag_judgment():
    assert avdiag.parse_prediag_judgment("THINK ... Pre-diagnosis: Conflict. so") == "conflict"
    assert avdiag.parse_prediag_judgment("**Pre-diagnosis:** consistent") == "consistent"
    assert avdiag.parse_prediag_judgment("prediagnosis = unknown") == "unknown"
    assert avdiag.parse_prediag_judgment("no judgment here") is None


def test_runtime_visual_only_contract(tmp_path, monkeypatch):
    from utils.qa_runtime import build_qa_client
    _profile(tmp_path, monkeypatch, None)
    sent, replies = [], []

    class Resp:
        def __init__(self, audit):
            self.audit = audit

        def model_dump(self, mode=None):
            return {"choices": [], "input_audit": self.audit}

    def create(**req):
        sent.append(req)
        return replies.pop(0)

    client = build_qa_client(lambda **kw: SimpleNamespace(base_url="http://x", chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))), role="observer", api_key="EMPTY", base_url="http://x")
    ok = {"mode": "visual_qa", "images": 8, "audio_samples": 0}
    replies.append(Resp(ok))
    client.chat.completions.create(model="MiniCPM-o-4_5", messages=[], extra_body={"avdiag_visual_only": True})
    assert sent[-1]["extra_body"] == {"audio_qa": False}                   # marker never reaches the server
    for bad in ({**ok, "audio_samples": 16000}, {**ok, "mode": "audio_visual_qa"}, {**ok, "images": 0}):
        replies.append(Resp(bad))
        with pytest.raises(ValueError):
            client.chat.completions.create(model="MiniCPM-o-4_5", messages=[], extra_body={"avdiag_visual_only": True})
    # Without the marker the audio contract is unchanged.
    replies.append(Resp({"mode": "visual_qa", "images": 8, "audio_samples": 0}))
    with pytest.raises(ValueError):
        client.chat.completions.create(model="MiniCPM-o-4_5", messages=[])
