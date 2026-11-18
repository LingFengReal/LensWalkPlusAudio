from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import time

from pydantic import BaseModel, ConfigDict, Field

from .budget import BudgetExceeded, Ledger, Limits
from .clients import BackendError, Endpoint, ObserverClient, chat
from .media import AVReader, MediaError, probe
from .prompts import DIAGNOSTIC, TASK, VISUAL, tool_schemas
from .runtime import EvidenceRuntime, Sampling
from .schema import Category, json_object, parse_answer


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    hypothesis_id: str = Field(min_length=1)
    category: Category
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    supporting_evidence: list[str]
    counterevidence: list[str]
    verification_question: str = Field(min_length=1)


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hypotheses: list[Hypothesis]
    next_goal: str = Field(min_length=1)
    stop_reason: str


def fixed_windows(duration, window_seconds, count):
    if count < 1:
        raise ValueError("fixed_count must be positive")
    width = min(duration, window_seconds)
    if duration <= width or count == 1:
        return [{"start_sec": (duration-width)/2, "end_sec": (duration+width)/2}]
    return [{"start_sec": i*(duration-width)/(count-1), "end_sec": i*(duration-width)/(count-1)+width}
            for i in range(count)]


def media_signature(sample):
    if not sample.video_path.is_file():
        return None
    stat = sample.video_path.stat()
    return {"path": str(sample.video_path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def evidence_settings(config):
    observer = {k: v for k, v in config["observer"].items() if k not in ("api_key", "base_url", "timeout")}
    return {"observer": observer, "sampling": config.get("sampling", {}), "budget": config.get("budget", {}),
            "fixed_count": config.get("fixed_count", 8)}


def make_runtime(sample, mode, config):
    info = probe(sample.video_path)
    ledger = Ledger(Limits(**config.get("budget", {})))
    obs_cfg = dict(config["observer"])
    backend = obs_cfg.pop("backend")
    runtime = EvidenceRuntime(AVReader(sample.video_path, info), ObserverClient(backend, Endpoint(**obs_cfg)),
                              ledger, Sampling(**config.get("sampling", {})), audio=mode != "B0")
    return info, runtime


def run_sample(sample, mode, config, *, phase="online", saved_observations=None):
    started = time.perf_counter()
    result = {"sample_id": sample.sample_id, "qa_id": sample.qa_id, "source_id": sample.source_id,
              "ground_truth": sample.ground_truth, "annotation_ref": sample.annotation_ref,
              "mode": mode, "status": "runtime_error", "prediction": None,
              "raw_answer": None, "diagnosis_history": [], "planner_trace": [],
              "media_signature": media_signature(sample), "evidence_settings": evidence_settings(config)}
    runtime = None
    try:
        if saved_observations:
            if mode != "B2" or saved_observations.get("phase") != "observed" or saved_observations.get("status") != "ok":
                raise ValueError("summarize requires successful B2 observation records")
            if saved_observations.get("sample_id") != sample.sample_id:
                raise ValueError("observation sample mismatch")
            if saved_observations.get("media_signature") != result["media_signature"]:
                raise ValueError("media changed since fixed observations were collected")
            if saved_observations.get("evidence_settings") != result["evidence_settings"]:
                raise ValueError("observer/sampling/budget differs from saved fixed observations")
            info = saved_observations["media_info"]
            ledger = Ledger(Limits(**config.get("budget", {})))
            observations = saved_observations["fixed_observations"]
            result["precomputed_budget"] = saved_observations["budget"]
            result["precomputed_evidence_id"] = saved_observations.get("fingerprint") or hashlib.sha256(
                json.dumps(saved_observations["evidence_trace"], sort_keys=True).encode()).hexdigest()
            result["evidence_trace"] = saved_observations["evidence_trace"]
        else:
            info, runtime = make_runtime(sample, mode, config)
            ledger = runtime.ledger
            observations = []
        duration = info["duration_sec"]
        result["duration_sec"], result["media_info"] = duration, info
        if mode != "B0" and not info["has_audio"]:
            raise MediaError("audio stream is missing")
        if sample.declared_duration is not None:
            result["duration_difference_sec"] = duration-sample.declared_duration
        # Use the existing interval normalization and public tool names; no legacy image side channels.
        from vcs.vcs_dispatcher import VCSDispatcher
        dispatcher = VCSDispatcher(evidence_runtime=runtime, subject_registry=False)
        if mode == "B2" and not saved_observations:
            windows = fixed_windows(duration, runtime.sampling.window_seconds, int(config.get("fixed_count", 8)))
            data = dispatcher.call_tool({"name": "stitched_observer", "arguments": {"segments": windows,
                                        "query": "Describe visible and audible evidence; check for inconsistencies."}},
                                       video_path=str(sample.video_path), duration_sec=duration)
            observations = data["observations"]
        if phase == "observe":
            result.update(status="ok", phase="observed", fixed_observations=observations)
            return result
        prompt = TASK + (VISUAL if mode == "B0" else "") + (DIAGNOSTIC if mode == "B3" else "")
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps({
            **sample.model_input(duration), "budget_limits": asdict(ledger.limits),
            "sampling": config.get("sampling", {}),
            "fixed_observations": observations if mode == "B2" else None,
        })}]
        endpoint = Endpoint(**config["planner"])
        tools = tool_schemas()
        if mode == "B2":
            tools = [tool for tool in tools if tool["function"]["name"] == "finish"]
        for turn in range(int(config.get("max_turns", 16))):
            ledger.planner_calls += 1
            response = chat(endpoint, messages, tools)
            ledger.usage(response.get("usage"))
            result["planner_trace"].append(response)
            message = response["message"]
            messages.append({k: v for k, v in message.items() if k in ("role", "content", "tool_calls")})
            calls = message.get("tool_calls") or []
            if not calls:
                result["raw_answer"] = message.get("content") or ""
                answer = parse_answer(result["raw_answer"], duration)
                if mode == "B3" and not result["diagnosis_history"]:
                    raise ValueError("B3 finished without diagnostic evidence acquisition")
                result.update(answer.model_dump())
                break
            finish = False
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json_object(call["function"]["arguments"])
                    if name == "finish":
                        ledger.tool_calls += 1
                        result["raw_answer"] = args["answer"]
                        answer = parse_answer(args["answer"], duration)
                        if mode == "B3" and not result["diagnosis_history"]:
                            raise ValueError("B3 requires a diagnostic observation before finishing")
                        result.update(answer.model_dump())
                        finish = True
                        reply = {"status": "finished"}
                    else:
                        if mode == "B2":
                            raise ValueError("B2 observation plan is fixed")
                        diagnosis = args.pop("diagnosis", None)
                        if mode == "B3" and diagnosis is None:
                            raise ValueError("B3 requires diagnosis with hypotheses and next_goal")
                        if diagnosis is not None:
                            state = Diagnosis.model_validate(diagnosis)
                            for h in state.hypotheses:
                                if not h.start_sec < h.end_sec <= duration:
                                    raise ValueError("invalid hypothesis interval")
                            result["diagnosis_history"].append({"turn": turn, **state.model_dump()})
                        reply = dispatcher.call_tool({"name": name, "arguments": args},
                                                     video_path=str(sample.video_path), duration_sec=duration)
                except BudgetExceeded as exc:
                    reply = {"status": "budget_exhausted", "error": str(exc), "budget": ledger.snapshot()}
                except (BackendError, MediaError) as exc:
                    # Keep modality/service failures distinct from model JSON errors.
                    result["tool_failures"] = result.get("tool_failures", []) + [str(exc)]
                    reply = {"status": "evidence_error", "error": str(exc)}
                except (ValueError, KeyError, TypeError) as exc:
                    reply = {"status": "invalid_tool_call", "error": str(exc)}
                    if name == "finish":
                        result["status"] = "parse_error"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(reply)})
                if finish:
                    break
            if finish:
                break
        else:
            if result["status"] != "parse_error":
                result.update(status="turn_limit", stop_reason="maximum planner turns reached")
        result["messages"] = messages
    except MediaError as exc:
        result.update(status="media_error", error=str(exc))
    except BackendError as exc:
        result.update(status="model_error", error=str(exc))
        if exc.response:
            result["planner_trace"].append(exc.response)
            if "ledger" in locals():
                ledger.usage(exc.response.get("usage"))
    except (ValueError, KeyError, TypeError) as exc:
        result.update(status="parse_error", error=str(exc))
    except Exception as exc:
        result.update(status="runtime_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if runtime:
            result["evidence_trace"] = runtime.trace
            result["budget"] = runtime.ledger.snapshot()
        elif "ledger" in locals():
            result["budget"] = ledger.snapshot()
        result["latency_seconds"] = time.perf_counter()-started
    return result


def fingerprint(sample, mode, config, phase):
    stat = sample.video_path.stat() if sample.video_path.is_file() else None
    value = {"sample_id": sample.sample_id, "mode": mode, "config": config, "phase": phase,
             "media_path": str(sample.video_path), "media_size": stat.st_size if stat else None,
             "media_mtime_ns": stat.st_mtime_ns if stat else None}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
