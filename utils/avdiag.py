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
    if not policy or not policy.get("query_guard") or blind_done:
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
    if not policy or policy.get("rules") != "v2" or (tool_name or "").lower() != BLIND_TOOL:
        return result
    args = dict(arguments or {})
    if policy.get("blind_options") and question_kind(question) == "audio" and parse_options(question):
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
