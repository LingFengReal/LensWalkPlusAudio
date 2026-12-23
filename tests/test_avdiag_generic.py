"""AVDiag generic_v1 (docs/AVDIAG_GENERALIZATION_PLAN.md §3, §5): unit tests.

- legacy rules (V1-V8) stay byte-identical (hashes frozen on 2026-12-14, before generic_v1 was added);
- generic texts / tool descriptions contain no benchmark wording (lint);
- the generic path never reads the question text (question_kind / parse_options are not called);
- the generic finish check depends only on the declared evidence_basis and the collected evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import avdiag  # noqa: E402

H = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731

LEGACY = {
    "prompt_v1": "0d104ac7f5e84e4d78cc87e849852439324f3cab684e3cb12e23a8823f74e4b0",
    "prompt_v2": "53295fbe47d6f3f9e0d17b165e1ef3e2135ae2302f0fb691ed4a996e5d44dd18",
    "prompt_v2_free": "5860afaa3698cc17e107bde95e43d5ec29d832524f918e01fde737597656bf25",
    "source_tag_rules": "5389793db15861143da4680052bc445993ecd195e4406cb6346122f0f3c626ff",
    "prediag_rules": "a966bdcfb18955ba7cc0876fa7883b0459abe8d201f10eaff2e67438264a6a38",
    "prediag_text": [
        "1d06ede5a4410a68425934a63e78b11fa9d64475f2d04ec553302553ea7f614a",
        "8f2815ca91854fb8a6a4779ca3f2cdde5f75c9f73f28a96b6d584560acb138c4",
        "3ca802cf3e707b8ec84bfe39c125800cf1bde853b36ca4c8c2e44603588e0225",
        "b468e612e81bf9c89b7f94618520562fe7f1b85500a6f6848526fcdb1943e8fd",
    ],
    "tools_avdiag_v1": "742bba5fc0675b23feabf9e830363b9c20808da3aba6f15a656f3cd9bf998077",
    "tools_avdiag_v2": "53227ee1ef8c100979c27c2a90c792cc35ae39fc598fc49aa9cd0e74ff102a69",
    "tools_avdiag_v3": "a250dcf9318ce9c977b09940b3c9c74f4fab085223842f0c6d51e2fde8294321",
}
LEGACY_PREDIAG_QUESTIONS = [
    "Which class best describes the audio content of this video? Options: A, B. Answer x.",
    "Which class best describes the visual content of this video? Options: A, B. Answer x.",
    "Does the audio and video align? Answer 'yes' or 'no'.",
    "What happens?",
]
RESULTS = [{"name": "audio_observer", "arguments": {}, "text": "A"},
           {"name": "segment_observer", "arguments": {}, "text": "B"}]

# Words / question templates of benchmarks that must never appear in generic texts. Adapters in
# MultiTest/bench_common additionally check their own templates against these texts.
FORBIDDEN = [
    "mma", "avhbench", "options:", "option list", "49", "class name", "single class",
    "best describes the audio content", "best describes the visual content", "does the audio and video align",
    "making sound in the audio", "visible in the video", "contexts of audio and visual content",
    "describe what you see and hear",
]


def _tools(config: str):
    from vcs.vcs_dispatcher import VCSDispatcher
    d = VCSDispatcher(agent_tool_call="return", strict_call=True, subject_registry=False)
    d.load_config(str(ROOT / "tool_configs" / config))
    return d.tool_format_schema


def _profile(tmp_path, monkeypatch, **avdiag_policy):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"experiment": {"avdiag": {"enabled": True, **avdiag_policy}}}))
    monkeypatch.setenv("LENSWALK_QA_PROFILE", str(path))


# ---- legacy regression -------------------------------------------------------------------------

def test_legacy_texts_unchanged(monkeypatch):
    monkeypatch.delenv("LENSWALK_QA_PROFILE", raising=False)
    assert H(avdiag.avdiag_reason_prompt()) == LEGACY["prompt_v1"]
    assert H(avdiag.avdiag_reason_prompt_v2()) == LEGACY["prompt_v2"]
    assert H(avdiag.avdiag_reason_prompt_v2_free()) == LEGACY["prompt_v2_free"]
    assert H(avdiag.SOURCE_TAG_RULES) == LEGACY["source_tag_rules"]
    assert H(avdiag.PREDIAG_RULES) == LEGACY["prediag_rules"]
    assert [H(avdiag.prediag_text(RESULTS, q)) for q in LEGACY_PREDIAG_QUESTIONS] == LEGACY["prediag_text"]


def test_legacy_tool_schemas_unchanged():
    for v in (1, 2, 3):
        schema = _tools(f"vcs_mma_avdiag_v{v}.yaml")
        assert H(json.dumps(schema, sort_keys=True)) == LEGACY[f"tools_avdiag_v{v}"], v


def test_legacy_addendum_unchanged(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, rules="v2", pre_diagnosis=True)
    assert avdiag.system_prompt_addendum() == avdiag.PREDIAG_RULES


# ---- lint: no benchmark wording in generic texts ----------------------------------------------

def generic_texts() -> dict:
    schema = _tools("vcs_av_generic_v1.yaml")
    return {
        "rules": avdiag.AVDIAG_GENERIC_RULES_V1,
        "prediag_rules": avdiag.PREDIAG_RULES_GENERIC,
        "prediag_request": avdiag.PREDIAG_GENERIC_REQUEST,
        "prediag_queries": avdiag.PREDIAG_AUDIO_QUERY + "\n" + avdiag.PREDIAG_VISUAL_QUERY,
        "prediag_text": avdiag.prediag_text(RESULTS, "", generic=True),
        # dev tuning round 2 (P1/P2/P3/P4)
        "prediag_query_generic": avdiag.PREDIAG_AUDIO_QUERY_GENERIC,
        "prediag_rules_judged": avdiag.PREDIAG_RULES_GENERIC_JUDGED,
        "prediag_request_judged": avdiag.PREDIAG_GENERIC_REQUEST_JUDGED,
        "prediag_judge": json.dumps([avdiag.prediag_judge_messages("a", "b", v)
                                     for v in avdiag.PREDIAG_JUDGE_CRITERIA]),
        "prediag_text_judged": avdiag.prediag_text(RESULTS, "", generic=True,
                                                   judge={"judgment": "conflict", "reason": "r"}),
        "tool_schema": json.dumps(schema, ensure_ascii=False),
    }


def test_generic_texts_have_no_benchmark_wording():
    for name, text in generic_texts().items():
        low = text.lower()
        hits = [w for w in FORBIDDEN if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", low)]
        assert not hits, f"{name} contains benchmark wording: {hits}"


def test_generic_prompt_formats_and_has_all_labels():
    prompt = avdiag.avdiag_reason_prompt_generic_v1().format(max_calls=8)   # no stray braces
    for label in avdiag.EVIDENCE_LABELS:
        assert label in prompt
    assert "evidence_basis" in prompt and "Evidence needed:" in prompt


def test_generic_finish_schema():
    finish = next(t["function"] for t in _tools("vcs_av_generic_v1.yaml") if t["function"]["name"] == "finish")
    prop = finish["parameters"]["properties"]["evidence_basis"]
    assert prop["enum"] == list(avdiag.EVIDENCE_LABELS)
    assert "evidence_basis" in finish["parameters"]["required"] and prop["type"] == "string"   # required, not nullable


def test_generic_tools_match_v3_except_finish():
    def strip_finish(schema):
        return [t for t in schema if t["function"]["name"] != "finish"]
    assert strip_finish(_tools("vcs_av_generic_v1.yaml")) == strip_finish(_tools("vcs_mma_avdiag_v3.yaml"))


# ---- the generic path never reads the question ------------------------------------------------

def test_generic_path_does_not_parse_question(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, rules="generic_v1", pre_diagnosis=True, finish_guard=True,
             blind_options=True, query_guard=True, match_verify=True)   # legacy switches must be ignored

    def boom(*a, **k):
        raise AssertionError("question text parsed under generic_v1")
    monkeypatch.setattr(avdiag, "question_kind", boom)
    monkeypatch.setattr(avdiag, "parse_options", boom)
    q = "Which class best describes the audio content of this video? Options: Cat, Dog. Answer x."
    assert avdiag.guard_message("segment_observer", {"query": "Is it a Cat?"}, q, False) is None
    assert avdiag.finish_guard_message("finish", q, False, False, 5) is None
    prep = avdiag.prepare_blind_call("audio_observer", {"query": "Describe", "candidates": "dog; cat; none"}, q)
    assert prep == {"arguments": {"query": "Describe", "candidates": ["dog", "cat"]},
                    "options_injected": False, "verification": True}
    text = avdiag.prediag_text(RESULTS, q)
    assert "AUDIO question" not in text and "Evidence needed:" in text
    hist = [{"role": "user", "content": q}]
    avdiag.append_prediag(hist, RESULTS, q)
    assert hist[0]["content"].endswith(avdiag.PREDIAG_GENERIC_REQUEST)
    hist = [{"role": "user", "content": q}]
    avdiag.append_prediag(hist, RESULTS, q, judge={"judgment": "conflict", "reason": "r"})
    assert hist[0]["content"].endswith(avdiag.PREDIAG_GENERIC_REQUEST_JUDGED)
    assert "judged automatically from (A) and (B) alone, without the question] conflict. Reason: r" in hist[0]["content"]
    assert avdiag.system_prompt_addendum() == avdiag.PREDIAG_RULES_GENERIC_JUDGED
    assert avdiag.prediag_calls(10.0)[0]["arguments"]["query"] == avdiag.PREDIAG_AUDIO_QUERY_GENERIC
    for msg in avdiag.prediag_judge_messages("a", "b"):          # the judge never sees the question
        assert q not in msg["content"] and "Cat" not in msg["content"]
    assert avdiag.generic_finish_guard("finish", {"answer": "x", "evidence_basis": "heard"}, False, False, False, 5)


# ---- declarations -----------------------------------------------------------------------------

@pytest.mark.parametrize("raw,label", [
    ("heard", "heard"), ("Heard + Seen", "heard+seen"), ("**relation**", "relation"), ("`seen`.", "seen"),
    ("NEITHER", "neither"), ("audio", None), ("", None), (None, None), ("heard or seen", None)])
def test_normalize_evidence(raw, label):
    assert avdiag.normalize_evidence(raw) == label


def test_parse_evidence_needed():
    assert avdiag.parse_evidence_needed("THINK: ...\nEvidence needed: relation\nPre-diagnosis: conflict") == "relation"
    assert avdiag.parse_evidence_needed("**Evidence needed:** heard + seen") == "heard+seen"
    assert avdiag.parse_evidence_needed("evidence_needed = `seen`") == "seen"
    assert avdiag.parse_evidence_needed("I need more evidence.") is None


# ---- generic finish check ---------------------------------------------------------------------

def _guard(basis, blind=False, verified=False, deferred=False, left=5, tool="finish"):
    return avdiag.generic_finish_guard(tool, {"answer": "x", "evidence_basis": basis}, blind, verified, deferred, left)


def test_generic_finish_guard(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, rules="generic_v1")
    for basis in ("heard", "heard+seen", "relation"):
        assert _guard(basis)["reason"] == "no_blind_listening"
    assert _guard("heard", blind=True) is None
    assert _guard("heard+seen", blind=True) is None
    assert _guard("relation", blind=True)["reason"] == "no_closed_set_check"
    assert _guard("relation", blind=True, verified=True) is None
    for basis in ("seen", "neither", "bogus", None):
        assert _guard(basis) is None
    assert _guard("heard", deferred=True) is None      # at most once per session
    assert _guard("heard", left=1) is None             # never blocks the last answer
    assert _guard("heard", tool="segment_observer") is None
    msg = _guard("relation", blind=True)["message"]
    assert msg.startswith("[finish deferred by AVDiag]") and "candidates" in msg


def test_generic_finish_guard_switches(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, rules="generic_v1", finish_guard=False)
    assert _guard("heard") is None
    _profile(tmp_path, monkeypatch, rules="v2", match_verify=True)
    assert _guard("heard") is None                     # legacy rules never use the generic check
    monkeypatch.delenv("LENSWALK_QA_PROFILE")
    assert _guard("heard") is None


# ---- prompt ref and AV-QA manifest ------------------------------------------------------------

def test_prompt_ref_resolves():
    from eval.infer_bench_summ_vcs import _resolve_prompt
    assert _resolve_prompt("VCS_REASON_PROMPT_AVDIAG_GENERIC_V1", max_calls=8) == \
        avdiag.avdiag_reason_prompt_generic_v1().format(max_calls=8)


def test_verify_prepared_accepts_av_qa(tmp_path):
    from benchmarks.paper_benchmarks import AV_QA_KIND, AV_QA_SESSION_FIELDS, verify_prepared
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    data = tmp_path / "q.jsonl"
    data.write_text(json.dumps({"id": "b:1", "question": "q", "video_path": str(video), "duration": 1.0}) + "\n")
    st = video.stat()
    manifest = {"kind": AV_QA_KIND, "output_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                "media_files": {str(video): {"size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns}},
                "asset_sha256": {}, "asr_to_planner": False}
    data.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    assert verify_prepared(data)["kind"] == AV_QA_KIND
    assert "meta" not in AV_QA_SESSION_FIELDS and "answer_format" not in AV_QA_SESSION_FIELDS
    data.write_text(data.read_text() + "\n")
    with pytest.raises(ValueError):
        verify_prepared(data)


def test_generic_rules_require_written_text_before_tool_calls():
    # dev tuning round 1: the declaration must not live in an optional THINK step
    rules = avdiag.AVDIAG_GENERIC_RULES_V1
    assert "never send a tool call with empty text" in rules
    assert "Your first reply starts with the line `Evidence needed:" in rules
    assert "In your first THINK step" not in rules + avdiag.PREDIAG_RULES_GENERIC


def test_legacy_prediag_query_unchanged(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, rules="v2_free", pre_diagnosis=True)
    assert avdiag.prediag_calls(10.0)[0]["arguments"]["query"] == avdiag.PREDIAG_AUDIO_QUERY
    assert avdiag.prediag_calls(10.0, generic=False)[0]["arguments"]["query"] == avdiag.PREDIAG_AUDIO_QUERY


def test_parse_judge_reply_takes_last_line():
    r = avdiag.parse_judge_reply("Not a Pre-diagnosis: conflict yet.\nReason here.\nPre-diagnosis: unknown")
    assert r["judgment"] == "unknown" and r["reason"].startswith("Not a")
    assert avdiag.parse_judge_reply("no label")["judgment"] is None


def test_prediag_conflict_requires_check(tmp_path, monkeypatch):
    _profile(tmp_path, monkeypatch, rules="generic_v1", pre_diagnosis=True, finish_guard=True)
    g = avdiag.generic_finish_guard
    args = {"answer": "x", "evidence_basis": "heard"}
    assert g("finish", args, True, False, False, 5, prediag_judgment="conflict")["reason"] == "prediag_conflict_unverified"
    assert g("finish", args, True, True, False, 5, prediag_judgment="conflict") is None          # checked
    assert g("finish", args, True, False, False, 5, prediag_judgment="consistent") is None
    assert g("finish", {"answer": "x", "evidence_basis": "seen"}, True, False, False, 5, prediag_judgment="conflict") is None
    assert g("finish", args, True, False, False, 1, prediag_judgment="conflict") is None          # < 2 turns left


# ---- G1 frozen as the main method (2026-12-23) -----------------------------------------------
# G1 = generic_v1, finish_guard on, NO pre-diagnosis (docs/AVDIAG_G1_METHOD.md). These hashes equal the
# code of the reference runs 20261222_023901_gp40_G1_mma-pilot150 and 20261222_034219_gp40_G1_avh-dev.
# Any change to what G1 sends to a model or how its finish check decides must fail here.
G1_FROZEN = {
    "reason_prompt": "f2417d1ed2f7712a67111d2a9f2eef035d63ae1c44ea0b779634a6f3f7bec8f3",
    "tools_generic_v1": "bfd0e9bbb45a1750025169886c2cd3cda6f7eab6d86e65b920f87bd8aa953ea7",
    "qa_audio": "658d5d802d9f213b052f765f991e09b144a662496d785b94406edcb572ff9671",
    "audio_observer": "a76473ac5951787349cf8827590c333633d6c512413fd7881a5315e713be87a4",
}


def test_g1_frozen(tmp_path, monkeypatch):
    def fh(rel):
        return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert hashlib.sha256(avdiag.avdiag_reason_prompt_generic_v1().encode()).hexdigest() == G1_FROZEN["reason_prompt"]
    assert fh("tool_configs/vcs_av_generic_v1.yaml") == G1_FROZEN["tools_generic_v1"]
    assert fh("utils/qa_audio.py") == G1_FROZEN["qa_audio"]
    assert fh("vcs/function/audio_observer.py") == G1_FROZEN["audio_observer"]
    _profile(tmp_path, monkeypatch, rules="generic_v1", finish_guard=True, pre_diagnosis=False)
    assert avdiag.system_prompt_addendum() == ""          # no pre-diagnosis rules in G1
    g = avdiag.generic_finish_guard
    # the frozen decision table of the G1 finish check
    assert g("finish", {"evidence_basis": "heard"}, False, False, False, 5)["reason"] == "no_blind_listening"
    assert g("finish", {"evidence_basis": "heard+seen"}, False, False, False, 5)["reason"] == "no_blind_listening"
    assert g("finish", {"evidence_basis": "relation"}, False, False, False, 5)["reason"] == "no_blind_listening"
    assert g("finish", {"evidence_basis": "relation"}, True, False, False, 5)["reason"] == "no_closed_set_check"
    assert g("finish", {"evidence_basis": "relation"}, True, True, False, 5) is None
    assert g("finish", {"evidence_basis": "heard"}, True, False, False, 5) is None
    assert g("finish", {"evidence_basis": "seen"}, False, False, False, 5) is None
    assert g("finish", {"evidence_basis": "neither"}, False, False, False, 5) is None
    assert g("finish", {"evidence_basis": "heard"}, False, False, True, 5) is None      # once per session
    assert g("finish", {"evidence_basis": "heard"}, False, False, False, 1) is None     # < 2 turns left
