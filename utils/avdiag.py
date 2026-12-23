"""AVDiag M2 helpers: diagnostic-state logging and the neutral-query guard (opt-in).

Activated only through the frozen QA profile (``experiment.avdiag``); with no profile or no
``avdiag`` block every function is inert, so original runs are unchanged.

    "avdiag": {"enabled": true, "query_guard": true}
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

BLIND_TOOL = "audio_observer"
DIAGNOSIS_KEYS = ("hypothesis", "supporting_evidence", "counterevidence", "av_consistency",
                  "verification_question")


def avdiag_policy() -> Optional[Dict[str, Any]]:
    path = os.environ.get("LENSWALK_QA_PROFILE")
    if not path:
        return None
    policy = json.loads(Path(path).read_text()).get("experiment", {}).get("avdiag", {})
    return policy if policy.get("enabled") else None


def question_kind(question: str) -> str:
    """'audio' | 'visual' | 'match' | 'other', from the benchmark wording."""
    q = (question or "").lower()
    if re.search(r"\baudio content\b|\bwhat (?:sound|audio)\b|\bwhich sound\b", q):
        return "audio"
    if re.search(r"\bvisual content\b", q):
        return "visual"
    if re.search(r"\balign\b", q) and re.search(r"\baudio\b", q):
        return "match"
    return "other"


def parse_options(question: str) -> List[str]:
    m = re.search(r"Options:\s*(.*?)\.\s*(?:Answer|$)", question or "", flags=re.S)
    if not m:
        return []
    return [o.strip() for o in m.group(1).split(",") if o.strip()]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-]", " ", (text or "").lower())).strip()


def named_classes(query: str, options: List[str]) -> List[str]:
    """Option class names appearing as whole words in a tool query (case/underscore-insensitive)."""
    body = _norm(query)
    hits = []
    for opt in options:
        n = _norm(opt)
        if n in {"yes", "no", "none of the above"} or len(n) < 3:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", body):
            hits.append(opt)
    return hits


def guard_message(tool_name: str, arguments: Dict[str, Any], question: str, blind_done: bool) -> Optional[str]:
    """Return a tool-error text if the call violates the M2 neutral-query rule, else None.

    Rule (audio questions only): before the first ``audio_observer`` call, no observer query may
    name a candidate class from the question's option list.
    """
    policy = avdiag_policy()
    if not policy or not policy.get("query_guard") or blind_done or policy.get("rules") == GENERIC_RULES:
        return None
    if (tool_name or "").lower() == "finish" or question_kind(question) != "audio":
        return None
    texts = []
    for key in ("query",):
        if isinstance(arguments.get(key), str):
            texts.append(arguments[key])
    hits = named_classes(" ".join(texts), parse_options(question))
    if not hits:
        return None
    return ("[query rejected by AVDiag guard] Your query names candidate classes "
            f"({', '.join(hits)}) before any blind-listening evidence was collected. "
            "Rephrase it neutrally (e.g. 'Describe the sound sources you hear') and use "
            f"`{BLIND_TOOL}` first. This rejected call still counts toward your tool budget.")


def extract_diagnosis(text: str) -> Optional[Dict[str, Any]]:
    """Find the last JSON object in the Planner text that carries the diagnosis keys."""
    if not text:
        return None
    found = None
    for m in re.finditer(r"\{", text):
        depth = 0
        for j in range(m.start(), len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[m.start():j + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        obj = obj.get("diagnosis", obj)
                        if isinstance(obj, dict) and any(k in obj for k in DIAGNOSIS_KEYS):
                            found = obj
                    break
    return found


# Planner prompt (opt-in via system_prompt_ref="VCS_REASON_PROMPT_AVDIAG"). Kept here, not in
# vcs/prompts/, so the shared prompt files stay byte-identical to lenswalk_origin.
# Literal braces are doubled because _resolve_prompt applies str.format(max_calls=...).
AVDIAG_DIAGNOSTIC_RULES = '''
### Audio-Visual Diagnostic Protocol
The soundtrack of a video may NOT match its visuals (it can be dubbed, replaced or unrelated). Treat audio evidence and visual evidence as independent until you have verified them separately.

1.  **Neutral Queries**: Until you have blind-listening evidence, never put candidate class names or your guess about the sound into an observer query. Ask open questions, e.g. "Describe the sound sources you hear and their acoustic properties."
2.  **Listen Blind First**: For a question about the audio content, your first observation must use `audio_observer`, which hears the original audio with no frames. For a question about whether audio and video align, describe the audio with `audio_observer` and the visuals with a visual observer separately, then compare the two descriptions yourself; do not ask an observer to judge the alignment for you.
3.  **Keep a Diagnostic State**: In every THINK step, include exactly one JSON object of this form:
    {{"diagnosis": {{"hypothesis": "<current answer hypothesis>", "supporting_evidence": ["..."], "counterevidence": ["..."], "av_consistency": "consistent|conflict|unknown", "verification_question": "<what you will check next>"}}}}
4.  **Resolve Counterevidence by Listening**: If any evidence contradicts your current hypothesis, your next action must verify that contradiction with `audio_observer` on the relevant interval. Never switch to the visuals to explain a sound away.
5.  **Answer from the Right Modality**: For an audio question, the final answer must be supported by blind-listening evidence; visual evidence alone can never decide it. For a visual question, decide from the visuals and ignore the audio.
'''


def avdiag_reason_prompt() -> str:
    from vcs.prompts import VCS_REASON_PROMPT
    return VCS_REASON_PROMPT + AVDIAG_DIAGNOSTIC_RULES


# ---------------------------------------------------------------------------------------------
# AVDiag v2 (V5, 2026-11-26): de-authorized blind listener, closed-set candidate ratings,
# alignment verification. Opt-in via profile ``experiment.avdiag``:
#     {"enabled": true, "query_guard": true, "rules": "v2", "blind_options": true, "match_verify": true}
# and system_prompt_ref="VCS_REASON_PROMPT_AVDIAG_V2". See MultiTest/MMA_Bench/avdiag/V5_CHANGES.md.
# ---------------------------------------------------------------------------------------------

MAX_CANDIDATES = 8
NONE_CANDIDATE = "none of these"

AVDIAG_DIAGNOSTIC_RULES_V2 = '''
### Audio-Visual Diagnostic Protocol
The soundtrack of a video may NOT match its visuals (it can be dubbed, replaced or unrelated). You have two kinds of audio evidence and NEITHER is authoritative:
- `audio_observer` (blind listener) hears the original audio with no frames, so the scene cannot bias it. Without visual context, however, it often mislabels ordinary sounds (e.g. a cat's yowl as a dog howl, footsteps as splashing). Treat its free-form labels as hypotheses, not facts.
- The visual observers see frames and hear the same audio. They relate sounds to visible sources well, but may describe the sound the scene suggests rather than what is actually heard.
A difference in wording between the two descriptions is NOT by itself evidence of a mismatch.

1.  **Neutral Queries**: Until you have blind-listening evidence, never put your own guess about the sound into an observer query. Ask open questions, e.g. "Describe the sound sources you hear and their acoustic properties."
2.  **Audio Content Questions**: Start with `audio_observer`. For these questions it automatically receives the full option list, rates every option against what it hears, and names a best match (or "none of these"). Base your answer on these ratings. If the best match is "none of these" or uncertain, listen again on a different or narrower interval before deciding. Visual evidence alone can never decide an audio question.
3.  **Alignment Questions**: (a) Identify the main visible sound source(s) with a visual observer. (b) Describe the audio with `audio_observer`. (c) Before you finish, run ONE closed-set verification: call `audio_observer` with `candidates` listing the sound the visible source would make AND every different sound source reported by any observer. Answer "yes" if the visible source's sound is rated consistent. Answer "no" only if it is rated inconsistent and a different candidate (or "none of these") fits better.
4.  **Keep a Diagnostic State**: In every THINK step, include exactly one JSON object of this form:
    {{"diagnosis": {{"hypothesis": "<current answer hypothesis>", "supporting_evidence": ["..."], "counterevidence": ["..."], "av_consistency": "consistent|conflict|unknown", "verification_question": "<what you will check next>"}}}}
5.  **Visual Questions**: Decide from the visuals and ignore the audio.
'''


def avdiag_reason_prompt_v2() -> str:
    from vcs.prompts import VCS_REASON_PROMPT
    return VCS_REASON_PROMPT + AVDIAG_DIAGNOSTIC_RULES_V2


def normalize_candidates(value: Any, limit: Optional[int] = MAX_CANDIDATES) -> List[str]:
    """List[str] from a list or a comma/semicolon string; deduplicated, 'none' entries dropped.

    ``limit`` caps Planner-written lists (closed-set verification); pass None for an injected option list,
    which must reach the listener complete (MMA-Bench audio questions have 49 options).
    """
    if isinstance(value, str):
        items = re.split(r"[;,\n]", value)
    elif isinstance(value, (list, tuple)):
        items = [str(v) for v in value if v is not None]
    else:
        return []
    out, seen = [], set()
    for item in items:
        s = item.strip().strip('"\'').strip()
        key = _norm(s)
        if not s or key in seen or key in {"none", "none of these", "none of the above", "other"}:
            continue
        seen.add(key)
        out.append(s)
    return out if limit is None else out[:limit]


def prepare_blind_call(tool_name: str, arguments: Dict[str, Any], question: str) -> Dict[str, Any]:
    """Return what the infer loop must change on an ``audio_observer`` call (v2 only).

    {"arguments": <new args or None>, "options_injected": bool, "verification": bool}
    - audio questions with blind_options: candidates := the question's full option list
      (overrides any Planner list, so the call stays neutral);
    - otherwise the Planner's own candidates are normalized; >= 2 of them count as the
      closed-set verification required for alignment questions.
    """
    result = {"arguments": None, "options_injected": False, "verification": False}
    policy = avdiag_policy()
    if not policy or policy.get("rules") not in ("v2", GENERIC_RULES) or (tool_name or "").lower() != BLIND_TOOL:
        return result
    args = dict(arguments or {})
    if (policy.get("rules") == "v2" and policy.get("blind_options") and question_kind(question) == "audio"
            and parse_options(question)):
        args["candidates"] = parse_options(question)
        result.update(arguments=args, options_injected=True)
        return result
    if "candidates" in args:
        cands = normalize_candidates(args.get("candidates"))
        if cands:
            args["candidates"] = cands
        else:
            args.pop("candidates")
        result["arguments"] = args
        result["verification"] = len(cands) >= 2
    return result


def finish_guard_message(tool_name: str, question: str, verified: bool, already_deferred: bool,
                         turns_left: int) -> Optional[str]:
    """Defer the first ``finish`` of an alignment question that skipped closed-set verification (v2).

    Fires at most once per session and only while >= 2 turns remain (verification + finish).
    """
    policy = avdiag_policy()
    if not policy or policy.get("rules") != "v2" or not policy.get("match_verify"):
        return None
    if (tool_name or "").lower() != "finish" or question_kind(question) != "match":
        return None
    if verified or already_deferred or turns_left < 2:
        return None
    return ("[finish deferred by AVDiag] This is an alignment question and no closed-set verification "
            f"has been run yet. Call `{BLIND_TOOL}` once with `candidates` listing the sound the visible "
            "source would make and every different sound source reported by any observer, then finish: "
            "answer \"yes\" if the visible source's sound is rated consistent, \"no\" only if it is rated "
            "inconsistent and another candidate or \"none of these\" fits better.")


# AVDiag V6 (2026-11-26): V5 without the option list for the blind listener (blind_options=false).
# Only rule 2 differs from AVDIAG_DIAGNOSTIC_RULES_V2: free-form listening, the Planner maps to the options.
_RULE2_V2 = AVDIAG_DIAGNOSTIC_RULES_V2[AVDIAG_DIAGNOSTIC_RULES_V2.index("2.  **Audio Content Questions**"):
                                       AVDIAG_DIAGNOSTIC_RULES_V2.index("3.  **Alignment Questions**")]
_RULE2_FREE = (
    "2.  **Audio Content Questions**: Start with `audio_observer` and ask open questions. Map what it describes to "
    "the options yourself. If its description does not clearly match one option, listen again on a different or "
    "narrower interval before deciding. Visual evidence alone can never decide an audio question.\n"
)
AVDIAG_DIAGNOSTIC_RULES_V2_FREE = AVDIAG_DIAGNOSTIC_RULES_V2.replace(_RULE2_V2, _RULE2_FREE)


def avdiag_reason_prompt_v2_free() -> str:
    from vcs.prompts import VCS_REASON_PROMPT
    return VCS_REASON_PROMPT + AVDIAG_DIAGNOSTIC_RULES_V2_FREE


# ---------------------------------------------------------------------------------------------
# AVDiag M4 (2026-12-08): source tags on audio-visual observations. Opt-in via profile
#     experiment.avdiag.source_tags = true
# Observer side: AUDIO_SYSTEM_PROMPT_SOURCE_TAGS (utils/qa_audio.py) replaces AUDIO_SYSTEM_PROMPT for
# scan/segment/stitched observers. Planner side: SOURCE_TAG_RULES is appended to the system prompt.
# ---------------------------------------------------------------------------------------------

HEARD_TAG = "[heard]"
INFERRED_TAG = "[inferred-from-visual]"

SOURCE_TAG_RULES = '''
### Audio Source Tags
Every audio statement from the visual observers (scan/segment/stitched) is tagged by its source: [heard] means the observer actually heard it in the audio clip; [inferred-from-visual] means it only expects that sound from what is visible. An [inferred-from-visual] statement is NOT audio evidence: never use it to decide an audio question or to conclude that the audio and video align. Treat untagged audio statements as unverified. If a sound matters for your answer and is only [inferred-from-visual], verify it by listening.
'''


def source_tags_enabled() -> bool:
    policy = avdiag_policy()
    return bool(policy and policy.get("source_tags"))


def count_source_tags(text: str) -> Dict[str, int]:
    t = (text or "").lower()
    return {"heard": t.count(HEARD_TAG), "inferred_from_visual": t.count(INFERRED_TAG)}


# ---------------------------------------------------------------------------------------------
# AVDiag M3 (2026-12-08): diagnose first, then answer. Opt-in via profile
#     experiment.avdiag.pre_diagnosis = true
# Before the Planner's first turn, the infer loop runs two neutral observations of the whole clip
# (blind listening + visual-only description WITHOUT audio), appends them to the question text, and asks the
# Planner to judge audio-visual consistency first. The observations are cached per video, so the three
# questions of one MMA-Bench group start from the same evidence.
# ---------------------------------------------------------------------------------------------

PREDIAG_AUDIO_QUERY = (
    "Describe every distinct sound you hear in this clip: its time window, acoustic properties "
    "(timbre, pitch, rhythm, onsets) and up to 3 candidate sources with a confidence (high/medium/low). "
    "If nothing clear is audible, say so."
)
PREDIAG_VISUAL_QUERY = (
    "Describe the visible people, animals and objects that could produce sound, and what they are doing "
    "over time. Do not describe, guess or mention any sound; you are given no audio."
)
PREDIAG_JUDGMENT_RE = re.compile(r"pre-?diagnosis\s*[:=]\s*\**\s*(consistent|conflict|unknown)", re.I)

PREDIAG_RULES = '''
### Pre-diagnosis (done automatically before your first turn)
Two independent observations of the whole clip are appended to the question, under 'Pre-diagnosis evidence': (A) `audio_observer` heard the audio with no frames; (B) `segment_observer` saw the frames with NO audio. In your first THINK step, compare them and write one line `Pre-diagnosis: consistent|conflict|unknown`:
- consistent: the main sounds in (A) are what the visible sources in (B) would plausibly make;
- conflict: (A) contains clear sound sources that nothing visible in (B) could make, and the sounds the visible sources would make are absent from (A);
- unknown: anything else (e.g. silence, an unclear blind description, off-screen sources that could plausibly be present).
A difference in wording alone is not a conflict. Then:
- conflict: answer an audio question from audio evidence only, a visual question from visual evidence only, and an alignment question "no";
- consistent: an alignment question is "yes"; for an audio question you may use the visible sources to choose between the blind listener's candidates;
- unknown: gather more evidence with the tools, following the rules above, before answering.
'''


def prediag_enabled() -> bool:
    policy = avdiag_policy()
    return bool(policy and policy.get("pre_diagnosis"))


def prediag_calls(duration: float, generic: Optional[bool] = None) -> List[Dict[str, Any]]:
    """The two neutral whole-clip observations (tool-call dicts for ToolDispatcher.call_tool).
    generic_v1 uses PREDIAG_AUDIO_QUERY_GENERIC (P1, 2026-12-23); the legacy query is unchanged."""
    if generic is None:
        generic = generic_enabled()
    interval = {"start_sec": 0.0, "end_sec": float(duration)}
    query = PREDIAG_AUDIO_QUERY_GENERIC if generic else PREDIAG_AUDIO_QUERY
    return [
        {"name": BLIND_TOOL, "arguments": {"interval": dict(interval), "query": query}},
        {"name": "segment_observer", "arguments": {"interval": dict(interval), "query": PREDIAG_VISUAL_QUERY,
                                                   VISUAL_ONLY_ARG: True}},
    ]


# Internal argument: a segment_observer call made by M3 that must carry NO audio. Never accepted from
# the Planner (stripped in the infer loop).
VISUAL_ONLY_ARG = "avdiag_visual_only"


PREDIAG_KIND_HINTS = {
    "audio": ("This is an AUDIO question: the answer is the class of the SOUND. (A) is the primary evidence; "
              "if the pre-diagnosis is conflict, ignore what is visible in (B)."),
    "visual": ("This is a VISUAL question: the answer is the class of what is SEEN. (B) is the primary evidence; "
               "if the pre-diagnosis is conflict, ignore what is heard in (A)."),
    "match": ("This is an ALIGNMENT question: conflict means \"no\", consistent means \"yes\", unknown means "
              "gather more evidence first."),
}


def prediag_text(results: List[Dict[str, Any]], question: str = "", generic: Optional[bool] = None,
                 judge: Optional[Dict[str, Any]] = None) -> str:
    """The pre-diagnosis evidence block appended to the first user message (2026-12-13 fix).

    The first version inserted a synthetic assistant tool-call turn with EMPTY content; the Planner imitated
    it (61% of V8 Planner turns had empty content, no THINK) and the blind result biased visual questions.
    Now both observations are plain user-side text, the question kind is restated, and the Planner is
    asked to write its THINK and judgment explicitly.
    ``results``: [{"name", "arguments", "text"}] in the order of ``prediag_calls``.
    ``generic`` (default: the profile uses ``rules: generic_v1``): no question-kind hint; the Planner first
    states which evidence the question needs (the question text is never parsed).
    """
    if generic is None:
        generic = generic_enabled()
    lines = ["", "--- Pre-diagnosis evidence (collected automatically for the whole clip; not written by you) ---"]
    for r in results:
        label = "(A) blind listening, audio only" if r["name"] == BLIND_TOOL else "(B) visual only, no audio"
        lines.append(f"[{label}] {str(r.get('text') or '').strip()}")
    if generic and judge is not None:
        # P2 (2026-12-23): judged by a separate question-free call, one judgment per clip.
        lines.append(f"[Pre-diagnosis, judged automatically from (A) and (B) alone, without the question] "
                     f"{judge.get('judgment') or 'unknown'}. Reason: {str(judge.get('reason') or '').strip()}")
    lines.append("---")
    if generic:
        lines.append(PREDIAG_GENERIC_REQUEST_JUDGED if judge is not None else PREDIAG_GENERIC_REQUEST)
        return "\n".join(lines)
    kind = question_kind(question)
    if kind in PREDIAG_KIND_HINTS:
        lines.append(PREDIAG_KIND_HINTS[kind])
    lines.append("Start your reply with a written THINK step that compares (A) and (B) and contains one line "
                 "`Pre-diagnosis: consistent|conflict|unknown`; then continue as the protocol says "
                 "(call a tool or finish). Never reply with empty content.")
    return "\n".join(lines)


def append_prediag(chat_history: List[Dict[str, Any]], results: List[Dict[str, Any]], question: str = "",
                   generic: Optional[bool] = None, judge: Optional[Dict[str, Any]] = None) -> None:
    """Append the pre-diagnosis block to the LAST user message of ``chat_history`` (in place)."""
    text = prediag_text(results, question, generic, judge)
    for msg in reversed(chat_history):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            content.append({"type": "text", "text": text})
        else:
            msg["content"] = f"{content or ''}\n{text}"
        return
    chat_history.append({"role": "user", "content": text.lstrip()})


def parse_prediag_judgment(text: str) -> Optional[str]:
    m = PREDIAG_JUDGMENT_RE.search(text or "")
    return m.group(1).lower() if m else None


def system_prompt_addendum() -> str:
    """Planner rules appended after the (formatted) system prompt for M4 / M3."""
    out = ""
    if source_tags_enabled():
        out += SOURCE_TAG_RULES
    if prediag_enabled():
        out += PREDIAG_RULES_GENERIC_JUDGED if generic_enabled() else PREDIAG_RULES
    return out


# ---------------------------------------------------------------------------------------------
# AVDiag generic_v1 (2026-12-14): dataset-independent evidence protocol. Opt-in via profile
#     experiment.avdiag = {"enabled": true, "rules": "generic_v1", "finish_guard": true, "pre_diagnosis": <bool>}
# with system_prompt_ref="VCS_REASON_PROMPT_AVDIAG_GENERIC_V1" and tool_configs/vcs_av_generic_v1.yaml.
# See docs/AVDIAG_GENERALIZATION_PLAN.md. Nothing here reads the question text: the Planner states which
# evidence a question needs (`Evidence needed:` line, logged only) and what its answer rests on
# (`finish.evidence_basis`); program checks use only that declaration and the evidence actually collected.
# The legacy rules above (v1 / v2 / v2_free, question_kind, parse_options) are kept unchanged for V1-V8.
# Dev tuning round 1 (2026-12-22): rule 0 asked for the `Evidence needed:` line "in your first THINK step";
# on MMA pilot150 the Planner then skipped THINK in 126/150 first turns (declared 7/150). Rule 0 now requires
# written text before every tool call and puts the line at the start of the first reply; rule 6 asks for a
# short THINK before finish. The round-0 text is in the G1 run snapshot of 20261214_055809_gp41.
# ---------------------------------------------------------------------------------------------

GENERIC_RULES = "generic_v1"
EVIDENCE_LABELS = ("heard", "seen", "relation", "heard+seen", "neither")
EVIDENCE_BASIS_ARG = "evidence_basis"
_EVIDENCE_PATTERN = r"(heard\s*\+\s*seen|heard|seen|relation|neither)"
EVIDENCE_NEEDED_RE = re.compile(r"evidence[ _-]needed\s*[:=]\s*[*`\s]*" + _EVIDENCE_PATTERN, re.I)
NEEDS_BLIND = {"heard", "relation", "heard+seen"}

# No literal braces: _resolve_prompt applies str.format(max_calls=...).
AVDIAG_GENERIC_RULES_V1 = '''
### Audio-Visual Evidence Protocol
A video's soundtrack may not match its visuals: it can be dubbed, replaced, edited, or come from sources outside the frame. Observers that see frames and hear the audio together may report the sound the scene suggests instead of what is actually audible. Until you have checked them separately, treat what is heard and what is seen as independent evidence. You have two kinds of audio evidence and neither is authoritative:
- `audio_observer` (blind listener) hears the original audio with no frames, so the scene cannot bias it; without visual context, however, it often mislabels ordinary sounds. Treat its free-form labels as hypotheses.
- The visual observers see frames and hear the same audio. They relate sounds to visible sources well, but may describe the sound a scene suggests rather than the sound that is heard.

0.  **Decide what evidence the question needs.** Every reply must contain your written THINK text before any tool call; never send a tool call with empty text. Your first reply starts with the line `Evidence needed: heard|seen|relation|heard+seen|neither`, followed by one sentence saying why, then the rest of your THINK step:
    - heard: the answer depends on what can be heard (which sounds occur, whether something makes a sound, what is said or played);
    - seen: the answer depends on what can be seen;
    - relation: the answer depends on how the sound and the visuals relate (whether they belong together, whether a sound comes from something visible, whether they are in sync);
    - heard+seen: the answer needs both, each established on its own (e.g. describing both the scene and the sounds);
    - neither: an ordinary video question that does not depend on the soundtrack.
    Decide from what the question asks, not from how it is worded.
1.  **Neutral Queries**: Before you have blind-listening evidence, never put your own guess about a sound into an observer query. Ask open questions, e.g. "Describe the sound sources you hear and their acoustic properties."
2.  **What Is Heard** (heard, heard+seen, and the sound side of relation): support it with `audio_observer`. Start with an open description. If more than one sound source is plausible, in particular the sound the visible source would make versus a different sound an observer reported, run one closed-set check: call `audio_observer` with `candidates` listing all competing sources. Visual evidence alone can never show that a sound is present or absent.
3.  **What Is Seen**: decide it from visual evidence. Hearing a sound never shows that its source is visible.
4.  **Relation**: describe the sound with `audio_observer` and the visible sound sources with a visual observer, then compare the two yourself; do not ask an observer to judge the relation for you. Before you finish, run one closed-set check: `candidates` = the sound the visible source would make AND every different sound source reported by any observer. Conclude that the sound does not belong to the visuals only if the visible source's sound is rated inconsistent and a different candidate (or "none of these") fits better. A difference in wording between two descriptions is not by itself evidence of a mismatch.
5.  **Neither**: observe as usual; spend calls on the audio only if an observation shows that it matters.
6.  **Finish**: write a short THINK that summarizes the evidence, then set `evidence_basis` to the kind of evidence your answer actually rests on (one of the labels in rule 0), and give the answer in the format the question asks for.
'''

PREDIAG_RULES_GENERIC = '''
### Pre-diagnosis (done automatically before your first turn)
Two independent observations of the whole clip are appended to the question, under 'Pre-diagnosis evidence': (A) `audio_observer` heard the audio with no frames; (B) `segment_observer` saw the frames with NO audio. In your first reply, after the `Evidence needed:` line, compare them and write one line `Pre-diagnosis: consistent|conflict|unknown`:
- consistent: the main sounds in (A) are what the visible sources in (B) would plausibly make;
- conflict: (A) contains clear sound sources that nothing visible in (B) could make, and the sounds the visible sources would make are absent from (A);
- unknown: anything else (e.g. silence, an unclear blind description, off-screen sources that could plausibly be present).
A difference in wording alone is not a conflict. Then:
- conflict: base conclusions about what is heard on (A) and further blind listening only, and conclusions about what is seen on (B) and further visual observation only; for a relation, confirm the mismatch with the closed-set check before you finish;
- consistent: you may use the visible sources to choose between the blind listener's candidates;
- unknown: gather more evidence with the tools, following the rules above.
If the question needs neither kind of audio evidence, the pre-diagnosis does not change how you observe.
'''

PREDIAG_GENERIC_REQUEST = (
    "Start your reply with a written THINK step that first states `Evidence needed: "
    "heard|seen|relation|heard+seen|neither` for the question, then compares (A) and (B) and contains one line "
    "`Pre-diagnosis: consistent|conflict|unknown`; then continue as the protocol says (call a tool or finish). "
    "Never reply with empty content."
)



# ---- Pre-diagnosis judge, separated from the question (P2) with stricter criteria (P3), 2026-12-23 --------
# On AVHBench dev the in-question judgment called 94/198 ORIGINAL questions "conflict" (swapped: 83/91);
# 21/56 original videos got different judgments for different questions of the same clip. The judge below
# sees only (A) and (B), never the question, so one judgment per clip. Evaluated offline first
# (MultiTest/bench_common/prediag_replay.py) before it is wired into the loop.

PREDIAG_JUDGE_SYSTEM = (
    "You compare two independent observations of the same video clip and judge whether its soundtrack "
    "plausibly belongs to its visuals. You are not told any question about the clip; do not guess one."
)

# V0: the criteria of PREDIAG_RULES_GENERIC unchanged (isolates the effect of removing the question).
PREDIAG_JUDGE_CRITERIA_V0 = """- consistent: the main sounds in (A) are what the visible sources in (B) would plausibly make;
- conflict: (A) contains clear sound sources that nothing visible in (B) could make, and the sounds the visible sources would make are absent from (A);
- unknown: anything else (e.g. silence, an unclear blind description, off-screen sources that could plausibly be present).
A difference in wording alone is not a conflict."""

# V1 (P3): the blind listener is a noisy witness; conflict needs acoustic incompatibility, default unknown.
PREDIAG_JUDGE_CRITERIA_V1 = """How to read (A): the blind listener hears the audio with no frames. It often names the wrong source for an ordinary sound, typically another source with similar acoustics (one engine, motor or machine for another; one kind of voice, call or cry for another; one instrument for another). A bare label without acoustic detail is weak evidence. Judge from the acoustic properties it describes as well as from its labels.
- consistent: what (A) describes (its labels or its acoustic properties) could plausibly be produced by the visible sources or their activity, or by sources that a scene like this normally contains.
- conflict: only when BOTH hold: (A) describes a specific, clearly audible sound whose acoustic properties neither the visible sources nor anything plausible in this kind of scene could produce; AND visible sources that are evidently producing sound in (B) have nothing acoustically compatible in (A).
- unknown: anything else, e.g. silence or near-silence, a bare label that disagrees with the visuals but gives no acoustic detail that rules them out, a sound that could come from off-screen, or whenever you are unsure.
A difference in wording, or a label naming a different but acoustically similar source, is not a conflict. When in doubt, answer unknown."""

# V2: V1's reading of (A) plus an explicit step-by-step decision (V1's "both must hold" was often ignored:
# extra or off-screen sounds next to the visible source's own sound were called a conflict).
PREDIAG_JUDGE_CRITERIA_V2 = """How to read (A): the blind listener hears the audio with no frames. It often names the wrong source for an ordinary sound, typically another source with similar acoustics (one engine, motor or machine for another; one kind of voice, call or cry for another; one instrument for another). A bare label without acoustic detail is weak evidence. Judge from the acoustic properties it describes as well as from its labels.
Soundtracks often contain sounds with no visible source: people or animals off-screen, the person filming, background music or narration added to the video, ambient noise of the place. These are normal and are not a conflict by themselves.
Decide in this order and stop at the first step that applies:
1. Which visible sources in (B) are evidently producing sound (e.g. someone speaking, singing or crying, an engine running, an instrument being played, water flowing, an animal calling)? If none, the soundtrack may come entirely from off-screen sources: answer unknown, or consistent if (A) fits the kind of place shown.
2. Is anything in (A), by its labels or by its acoustic properties, plausibly the sound of one of those visible sources (allowing for an acoustically similar mislabel)? If yes: consistent, even if (A) also contains other sounds.
3. Otherwise, conflict only if (A) is a clear, specific description and none of it could be produced by those visible sources; if (A) is vague, a bare label, or near-silent, answer unknown.
A difference in wording is not a conflict. When in doubt, answer unknown."""

PREDIAG_JUDGE_CRITERIA = {"v0": PREDIAG_JUDGE_CRITERIA_V0, "v1": PREDIAG_JUDGE_CRITERIA_V1,
                         "v2": PREDIAG_JUDGE_CRITERIA_V2}


def prediag_judge_messages(blind_text: str, visual_text: str, criteria: str = "v1") -> List[Dict[str, str]]:
    """Messages for the question-free pre-diagnosis judge (one call per clip)."""
    user = "\n".join([
        "(A) blind listening, audio only:", str(blind_text or "").strip(), "",
        "(B) visual only, no audio:", str(visual_text or "").strip(), "",
        "Criteria:", PREDIAG_JUDGE_CRITERIA[criteria], "",
        "Reply with 1-4 sentences of reasoning, then a final line `Pre-diagnosis: consistent|conflict|unknown`.",
    ])
    return [{"role": "system", "content": PREDIAG_JUDGE_SYSTEM}, {"role": "user", "content": user}]


# ---- generic pre-diagnosis, dev tuning round 2 (2026-12-23): P1 query, P2 judge, P4 hypothesis rules ------
# P1: the legacy whole-clip query collapsed into a bare AudioSet-style label in 110/111 AVHBench dev clips
#     ("Labels with acoustic features: ... -> Helicopter"); this query gave full descriptions in 111/111.
PREDIAG_AUDIO_QUERY_GENERIC = (
    "In two to four full sentences, describe what you hear in this clip: the kinds of sounds, their "
    "timbre, pitch, loudness and rhythm, how they change over time, and whether there is speech, music, "
    "silence or background noise. Then list up to three possible sources for each main sound, most likely "
    "first, each with a confidence (high/medium/low); if the sound could come from several similar "
    "sources, say so. Do not answer with a bare list of labels."
)
PREDIAG_JUDGE_VERSION = "v2"

# P4: the judgment is a hypothesis that tells the Planner what to check, never the answer itself.
PREDIAG_RULES_GENERIC_JUDGED = '''
### Pre-diagnosis (done automatically before your first turn)
Two independent observations of the whole clip are appended to the question, under 'Pre-diagnosis evidence': (A) `audio_observer` heard the audio with no frames; (B) `segment_observer` saw the frames with NO audio. A separate judge that did not see the question compared them and labelled the clip consistent, conflict or unknown. Treat that label as a hypothesis about the clip, not as an answer:
- conflict: the soundtrack may not belong to the visuals, but the blind listener often mislabels sounds. Before any conclusion about what is heard, or about how the sound relates to the visuals, run one closed-set check: call `audio_observer` with `candidates` = the sound the visible source would make AND the sounds described in (A). Conclude from that check.
- consistent: you may use the visible sources to choose between the blind listener's candidates; still follow the rules above for what the question needs.
- unknown: gather evidence with the tools, following the rules above.
Conclusions about what is seen always rest on visual evidence. If the question needs neither kind of audio evidence, the pre-diagnosis does not change how you observe.
'''

PREDIAG_GENERIC_REQUEST_JUDGED = (
    "Start your reply with the line `Evidence needed: heard|seen|relation|heard+seen|neither` for the question, "
    "followed by one sentence saying why; then say what the pre-diagnosis label implies for this question and "
    "continue as the protocol says (call a tool or finish). Never reply with empty content."
)


def parse_judge_reply(text: str) -> Dict[str, Optional[str]]:
    """{"judgment", "reason"} from a prediag_judge_messages reply (the LAST judgment line counts)."""
    m = None
    for m in PREDIAG_JUDGMENT_RE.finditer(text or ""):
        pass
    reason = (text or "")[: m.start()].strip() if m else (text or "").strip()
    return {"judgment": m.group(1).lower() if m else None, "reason": re.sub(r"\s+", " ", reason)[:1200]}


def generic_enabled() -> bool:
    policy = avdiag_policy()
    return bool(policy and policy.get("rules") == GENERIC_RULES)


def avdiag_reason_prompt_generic_v1() -> str:
    from vcs.prompts import VCS_REASON_PROMPT
    return VCS_REASON_PROMPT + AVDIAG_GENERIC_RULES_V1


def normalize_evidence(value: Any) -> Optional[str]:
    """One of EVIDENCE_LABELS, or None."""
    if not isinstance(value, str):
        return None
    m = re.fullmatch(r"\s*[*`\"']*" + _EVIDENCE_PATTERN + r"[*`\"'.]*\s*", value, flags=re.I)
    return re.sub(r"\s+", "", m.group(1).lower()) if m else None


def parse_evidence_needed(text: str) -> Optional[str]:
    """The Planner's `Evidence needed:` declaration (logged only; never triggers a check)."""
    m = EVIDENCE_NEEDED_RE.search(text or "")
    return re.sub(r"\s+", "", m.group(1).lower()) if m else None


def generic_finish_guard(tool_name: str, arguments: Dict[str, Any], blind_done: bool, verified: bool,
                         already_deferred: bool, turns_left: int,
                         prediag_judgment: Optional[str] = None) -> Optional[Dict[str, str]]:
    """Defer a ``finish`` whose declared evidence basis was not collected (generic_v1; once per session).

    Uses only the Planner's ``evidence_basis`` and the session's evidence log, never the question:
      - basis needs hearing (heard / relation / heard+seen) but no blind listening happened -> "no_blind_listening";
      - basis is relation but no closed-set check (>= 2 candidates) happened             -> "no_closed_set_check";
      - the automatic pre-diagnosis said conflict, basis is heard / heard+seen, no check  -> "prediag_conflict_unverified".
    Returns {"reason", "evidence_basis", "message"} or None. Never fires while < 2 turns remain.
    """
    policy = avdiag_policy()
    if not policy or policy.get("rules") != GENERIC_RULES or not policy.get("finish_guard", True):
        return None
    if (tool_name or "").lower() != "finish" or already_deferred or turns_left < 2:
        return None
    basis = normalize_evidence((arguments or {}).get(EVIDENCE_BASIS_ARG))
    if basis in NEEDS_BLIND and not blind_done:
        return {"reason": "no_blind_listening", "evidence_basis": basis, "message": (
            f"[finish deferred by AVDiag] Your evidence_basis is '{basis}', but you have not listened with "
            f"`{BLIND_TOOL}` yet. Visual evidence alone cannot establish what is heard. Listen first with an "
            "open, neutral query, then finish (or change evidence_basis if the answer does not depend on the sound).")}
    if basis == "relation" and not verified:
        return {"reason": "no_closed_set_check", "evidence_basis": basis, "message": (
            f"[finish deferred by AVDiag] Your evidence_basis is 'relation', but no closed-set check has been run. "
            f"Call `{BLIND_TOOL}` once with `candidates` listing the sound the visible source would make and every "
            "different sound source reported by any observer, then finish: conclude that the sound does not belong "
            "to the visuals only if the visible source's sound is rated inconsistent and another candidate or "
            "\"none of these\" fits better.")}
    if prediag_judgment == "conflict" and basis in ("heard", "heard+seen") and not verified:
        return {"reason": "prediag_conflict_unverified", "evidence_basis": basis, "message": (
            f"[finish deferred by AVDiag] The pre-diagnosis labelled this clip 'conflict', a hypothesis that may come "
            f"from a mislabelled blind result, and your answer rests on what is heard. Call `{BLIND_TOOL}` once with "
            "`candidates` listing the sound the visible source would make and the sounds described in (A), then "
            "finish based on that check.")}
    return None
