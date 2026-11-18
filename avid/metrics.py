"""Offline scoring; official structural export and separate end-to-end metrics."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from .schema import CATEGORIES, parse_answer
from .budget import union_seconds

GT_DURATION_TOLERANCE_SEC = 0.1  # Official AVID ranges have one-decimal timestamps.


def exists(value):
    if value is True or value == "Yes":
        return True
    if value is False or value == "No":
        return False
    raise ValueError("ground_truth.exists must be Yes/No or a boolean")


def normalize_gt(gt, duration, task):
    conflict = exists(gt.get("exists", gt.get("has_conflict")))
    rows = gt.get("inconsistencies", gt.get("events", []))
    if task == "segment" and conflict and not rows:
        rows = [{"start_sec": 0, "end_sec": duration, **gt}]
    events = []
    for row in rows:
        if "start_sec" in row:
            start, end = float(row["start_sec"]), float(row["end_sec"]) if row["end_sec"] is not None else None
        else:
            match = re.fullmatch(r"\s*from\s+([\d.]+)s\s+to\s+([\d.]+)s\s*", row.get("time_range", ""), re.I)
            if not match:
                raise ValueError("unrecognized GT time_range")
            start, end = map(float, match.groups())
        if end is None:
            if not (task == "segment" and duration is None):
                raise ValueError("GT event needs an end time")
        elif not all(math.isfinite(x) for x in (start, end)) or not 0 <= start < end:
            raise ValueError("invalid GT event interval")
        category = row.get("category", row.get("injection_type", gt.get("injection_type")))
        if category not in (None, "", "N/A") and category not in CATEGORIES:
            raise ValueError(f"unknown GT category: {category}")
        events.append({"start_sec": start, "end_sec": end, "category": category or None,
                       "explanation": row.get("explanation", row.get("inconsistency_point", row.get("reasoning", "")))})
    if conflict != bool(events):
        raise ValueError("GT exists/events disagree")
    return conflict, events


def gt_timing_warnings(events, duration):
    """Preserve official GT endpoints; duration mismatches are data-quality metadata."""
    if duration is None:
        return []
    return [{"event_index": index, "end_sec": event["end_sec"], "duration_sec": duration,
             "excess_sec": event["end_sec"]-duration,
             "within_rounding_tolerance": event["end_sec"] <= duration+GT_DURATION_TOLERANCE_SEC}
            for index, event in enumerate(events) if event["end_sec"] is not None and event["end_sec"] > duration+1e-6]


def iou(a, b):
    inter = max(0, min(a["end_sec"], b["end_sec"])-max(a["start_sec"], b["start_sec"]))
    union = max(a["end_sec"], b["end_sec"])-min(a["start_sec"], b["start_sec"])
    return inter/union if union > 0 else 0.0


def match_events(predictions, targets, threshold, typed=False):
    """Maximum cardinality one-to-one matching; greedy IoU can undercount TP."""
    candidates = [[j for j, target in sorted(enumerate(targets), key=lambda item: -iou(pred, item[1]))
                   if iou(pred, target) >= threshold and (not typed or pred["category"] == target["category"])]
                  for pred in predictions]
    assigned = {}

    def augment(index, seen):
        for j in candidates[index]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or augment(assigned[j], seen):
                assigned[j] = index
                return True
        return False

    for index in range(len(predictions)):
        augment(index, set())
    return [(index, j) for j, index in assigned.items()]


def prf(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp/(tp+fp) if tp+fp else 0,
            "recall": tp/(tp+fn) if tp+fn else 0, "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}


def official_record(result, task, conflict, targets, pred):
    """Reproduce reference best-GT assignment; do not fabricate text-model scores."""
    def event_row(event):
        return {"time_range": f"from {event['start_sec']:.6f}s to {event['end_sec']:.6f}s",
                "reasoning": event.get("explanation", ""), "inconsistency_point": event.get("explanation", ""),
                "injection_type": event.get("category")}

    raw_id = result["qa_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", raw_id):
        raise ValueError("qa_id cannot be safely exported as a filename")
    # Published scripts use neg_ as inconsistent, pos_ as consistent.
    expected_prefix = "neg_" if conflict else "pos_"
    if not raw_id.startswith(expected_prefix):
        raise ValueError("official exporter requires qa_id neg_/pos_ consistent with explicit GT")
    predictions = pred["events"] if pred else []
    parsed = {"exists": ("Yes" if pred["has_conflict"] else "No") if pred else ""}
    truth = dict(result["ground_truth"])
    truth["exists"] = "Yes" if conflict else "No"
    if task == "fullvideo":
        truth["inconsistencies"] = [event_row(t) for t in targets]
        parsed["inconsistencies"] = [event_row(p) for p in predictions]
    else:
        parsed.update(injection_type=predictions[0]["category"] if predictions else "N/A",
                      inconsistency_point="; ".join(p["explanation"] for p in predictions) or "N/A")
    metrics = []
    if conflict and pred and pred["has_conflict"]:
        metrics = [{"iou": 0.0} for _ in targets]
        for prediction in predictions:
            if not targets:
                break
            best = max(range(len(targets)), key=lambda j: iou(prediction, targets[j]))
            metrics[best]["iou"] = max(metrics[best]["iou"], iou(prediction, targets[best]))
    return {"qa_id": raw_id, "ground_truth": truth, "parsed_answer": parsed,
            "model_answer": result.get("raw_answer"), "status": result["status"],
            "exists_correct": pred is not None and pred["has_conflict"] == conflict,
            "injection_type_correct": bool(predictions and targets and predictions[0]["category"] == targets[0]["category"]),
            "pred_metrics": metrics,
            "text_metrics_status": "not_computed; run official text/semantic scoring separately"}


def evaluate(results, samples, task, threshold=0.5, official_dir=None):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    by_id = {}
    for row in results:
        if row["sample_id"] in by_id:
            raise ValueError("duplicate prediction sample_id")
        by_id[row["sample_id"]] = row
    counts, statuses, attempt_statuses = Counter(), Counter(), Counter()
    untyped, typed = Counter(), Counter()
    confusion = defaultdict(Counter)
    category_counts = defaultdict(Counter)
    per_sample, official_ious = [], []
    official_pred_count = 0
    costs = Counter()
    sample_ids = {s.sample_id for s in samples}
    if set(by_id) - sample_ids:
        raise ValueError("predictions contain samples outside the evaluation manifest")
    for sample in samples:
        result = by_id.get(sample.sample_id, {"status": "missing", "prediction": None})
        duration = result.get("duration_sec") or sample.declared_duration
        if not duration:
            # Recover duration only on evaluation side when inference could not probe media.
            from .media import MediaError, probe
            try:
                duration = probe(sample.video_path)["duration_sec"]
            except MediaError:
                duration = None
        conflict, targets = normalize_gt(sample.ground_truth, duration, task)
        timing_warnings = gt_timing_warnings(targets, duration)
        counts["annotation_timing_warning_samples"] += bool(timing_warnings)
        status = result["status"]
        pred = None
        if status == "ok" and result.get("phase") != "observed":
            try:
                if duration is None:
                    raise ValueError("cannot validate a prediction without media duration")
                answer = parse_answer({"status": "ok", "prediction": result.get("prediction")}, duration)
                pred = answer.prediction.model_dump()
            except ValueError:
                status = "parse_error"
        elif result.get("phase") == "observed":
            status = "not_summarized"
        statuses[status] += 1
        counts["positive" if conflict else "negative"] += 1
        if pred is not None:
            correct = pred["has_conflict"] == conflict
            counts["correct"] += correct
            counts["tp" if conflict and pred["has_conflict"] else
                   "fn" if conflict else "fp" if pred["has_conflict"] else "tn"] += 1
        else:
            counts["failed_positive" if conflict else "failed_negative"] += 1
        predictions = pred["events"] if pred else []
        matches = match_events(predictions, targets, threshold)
        for counter, matched, pcount, gcount in [(untyped, len(matches), len(predictions), len(targets))]:
            counter.update(tp=matched, fp=pcount-matched, fn=gcount-matched)
        if all(t["category"] in CATEGORIES for t in targets):
            typed_matches = match_events(predictions, targets, threshold, typed=True)
            typed.update(tp=len(typed_matches), fp=len(predictions)-len(typed_matches), fn=len(targets)-len(typed_matches))
            counts["typed_videos"] += 1
            matched_p, matched_g = {i for i, _ in typed_matches}, {j for _, j in typed_matches}
            for index, prediction in enumerate(predictions):
                category_counts[prediction["category"]]["tp" if index in matched_p else "fp"] += 1
            for index, target in enumerate(targets):
                if index not in matched_g:
                    category_counts[target["category"]]["fn"] += 1
        for i, j in matches:
            if targets[j]["category"] in CATEGORIES:
                confusion[targets[j]["category"]][predictions[i]["category"]] += 1
        seen_precomputed = set()
        seen_frames, audio_intervals = set(), []
        coverage_unknown = False
        for attempt in [*result.get("previous_attempts", []), result]:
            attempt_statuses[attempt["status"]] += 1
            budgets = [attempt.get("budget", {})]
            if attempt.get("precomputed_budget"):
                evidence_id = attempt.get("precomputed_evidence_id")
                if evidence_id is None or evidence_id not in seen_precomputed:
                    budgets.append(attempt["precomputed_budget"])
                    seen_precomputed.add(evidence_id)
            for budget in budgets:
                for key, value in budget.items():
                    if isinstance(value, (int, float)) and key not in ("unique_frames_count", "unique_audio_seconds"):
                        costs[key] += value
            traces = attempt.get("evidence_trace", [])
            if not traces and any(b.get("sampled_frames_count", 0) or b.get("audio_seconds", 0) for b in budgets):
                coverage_unknown = True
            for trace in traces:
                audit = trace.get("input_audit", {})
                seen_frames.update(round(p, 9) for p in audit.get("frame_pts_sec", []))
                if audit.get("audio_samples", 0):
                    audio_intervals.append(audit["requested_interval"])
        costs["unique_frames_count"] += len(seen_frames)
        costs["unique_audio_seconds"] += union_seconds(audio_intervals)
        counts["cost_coverage_unknown_samples"] += coverage_unknown
        per_sample.append({"sample_id": sample.sample_id, "source_id": sample.source_id, "status": status,
                           "duration_unavailable": duration is None,
                           "annotation_timing_warnings": timing_warnings,
                           "correct": pred is not None and pred["has_conflict"] == conflict,
                           "events": prf(len(matches), len(predictions)-len(matches), len(targets)-len(matches))})
        if official_dir:
            record = official_record({**result, "qa_id": sample.qa_id, "ground_truth": sample.ground_truth,
                                      "status": status}, task, conflict, targets, pred)
            directory = Path(official_dir)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{sample.qa_id}_result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n")
            official_ious.extend(m["iou"] for m in record["pred_metrics"])
            if record["pred_metrics"]:
                official_pred_count += len(predictions)
    total = len(samples)
    recalls = [counts["tp"]/counts["positive"] if counts["positive"] else None,
               counts["tn"]/counts["negative"] if counts["negative"] else None]
    return {"samples": total, "accuracy": counts["correct"]/total if total else None,
            "balanced_accuracy": sum(recalls)/2 if all(r is not None for r in recalls) else None,
            "anomaly_recall": recalls[0], "normal_specificity": recalls[1],
            "normal_fpr": counts["fp"]/counts["negative"] if counts["negative"] else None,
            "counts": dict(counts), "statuses": dict(statuses),
            "attempt_statuses": dict(attempt_statuses),
            "failure_rate": sum(v for k, v in statuses.items() if k not in ("ok", "insufficient_evidence"))/total if total else None,
            "abstention_rate": statuses["insufficient_evidence"]/total if total else None,
            "event_iou_threshold": threshold, "events": prf(**{k: untyped[k] for k in ("tp", "fp", "fn")}),
            "typed_events": prf(**{k: typed[k] for k in ("tp", "fp", "fn")}),
            "typed_videos": counts["typed_videos"], "matched_category_confusion": dict(confusion),
            "per_category_events": {category: prf(**{k: values[k] for k in ("tp", "fp", "fn")})
                                    for category, values in category_counts.items()},
            "cost_totals": dict(costs), "per_sample": per_sample,
            "official_structural": {"enabled": bool(official_dir), "conditional_gt_miou": sum(official_ious)/len(official_ious) if official_ious else None,
                "recall_at_iou": {str(t): sum(v >= t for v in official_ious)/len(official_ious) if official_ious else None for t in (0.3, 0.5, 0.7)},
                "reference_eval_iou_denominator": "number of predicted events among correctly detected inconsistent videos",
                "reference_accuracy_at_iou": {str(t): sum(v >= t for v in official_ious)/official_pred_count if official_pred_count else None for t in (0.3, 0.5, 0.7)},
                "text_metrics": "not computed"}}
