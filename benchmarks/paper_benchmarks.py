"""Prepare the six LensWalk paper benchmarks without changing the QA task.

Only whitelisted fields reach the generic reader. Rationales, temporal clues,
and reference answers remain evaluation data, never part of the question.
"""
from __future__ import annotations

import ast
import base64
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlparse


PROTOCOLS = {
    "egoschema": {"questions": 500, "split": "public-500", "subtitles": False},
    "mmvu": {"questions": 625, "split": "validation-multiple-choice", "subtitles": False},
    "video-mme": {"questions": 900, "split": "long", "subtitles": False},
    "longvideobench": {"questions": 564, "split": "validation-900-3600s", "subtitles": True},
    "video-mmmu": {"questions": 900, "split": "perception-comprehension-adaptation", "subtitles": False},
    "lvbench": {"questions": 1549, "split": "full", "subtitles": False},
}


def read_annotations(path):
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Parquet input requires the optional pyarrow package") from exc
        return pq.read_table(path).to_pylist()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        if ".jsonl" in path.name:
            return [json.loads(line) for line in f if line.strip()]
        value = json.load(f)
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and isinstance(value.get("data"), list):
        return value["data"]
    if isinstance(value, dict) and "question" in value:
        return [value]
    raise ValueError("Expected an annotation array, JSONL, Parquet, or a data array")


def _pick(row, *keys):
    for key in keys:
        if key in row and row[key] is not None and row[key] != "":
            return row[key]
    return None


def _time(value):
    if isinstance(value, str) and ":" in value:
        parts = [float(p) for p in value.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError("Invalid timestamp")
        value = sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite timestamp")
    return value


def _clock(seconds):
    hours, remaining = divmod(seconds, 3600)
    minutes, seconds = divmod(remaining, 60)
    return f"{int(hours):02}:{int(minutes):02}:{seconds:09.6f}"


def normalize_subtitles(rows, offset, duration):
    """Convert both official LVB schemas into clip-relative timed lines."""
    result = []
    for row in rows:
        if "timestamp" in row:
            start, end = row["timestamp"]
            text = row["text"]
        else:
            start, end, text = row["start"], row["end"], row["line"]
        start = _time(start) - offset
        end = _time(end) - offset if end is not None else duration
        start, end = max(0.0, start), min(duration, end)
        if end > start and str(text).strip():
            result.append({"start": _clock(start), "end": _clock(end), "line": str(text)})
    return result


def _choices(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = ast.literal_eval(value)
    if isinstance(value, dict):
        keys = sorted(value)
        if keys != [chr(65 + i) for i in range(len(keys))]:
            raise ValueError("Choice dictionary must use consecutive letters starting at A")
        value = [value[k] for k in keys]
    if not isinstance(value, (list, tuple)) or not 2 <= len(value) <= 26:
        raise ValueError("Expected 2 to 26 answer choices")
    result = []
    for i, v in enumerate(value):
        text = re.sub(r"^\s*(?:\([A-Z]\)|[A-Z][.:])\s*", "", str(v))
        result.append(f"{chr(65+i)}. {text}")
    return result


def _answer(value, count, zero_based=False):
    if value is None or isinstance(value, bool):
        raise ValueError("Missing or invalid ground truth answer")
    text = str(value).strip()
    if zero_based and text.isdigit():
        index = int(text)
        if not 0 <= index < count:
            raise ValueError("Answer index outside choices")
        return chr(65 + index)
    text = text.strip("(). ").upper()
    if len(text) != 1 or not "A" <= text < chr(65 + count):
        raise ValueError("Expected an unambiguous answer letter")
    return text


def _media_path(value, root):
    value = str(value)
    if value.startswith(("https://", "http://")):
        path = unquote(urlparse(value).path)
        if "/videos/" not in path:
            raise ValueError("Map remote media to a local video_path before preparing it")
        value = path.split("/videos/", 1)[1]
    path = Path(value)
    if not path.suffix:
        path = path.with_suffix(".mp4")
    return str(path.resolve() if path.is_absolute() else (Path(root) / path).resolve())


def probe_media(path):
    body = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)
    ], timeout=60))
    if not any(s.get("codec_type") == "video" for s in body.get("streams", [])):
        raise ValueError("No video stream")
    duration = float(body["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video duration")
    return duration


def _question_images(row, image_root):
    images = []
    keys = sorted((k for k in row if re.fullmatch(r"image[ _]\d+", k)),
                  key=lambda k: int(re.search(r"\d+", k).group()))
    present = [int(re.search(r"\d+", k).group()) for k in keys if row[k] is not None]
    if present != list(range(1, len(present)+1)):
        raise ValueError("Question image indices must be consecutive from image 1")
    for key in keys:
        value = row[key]
        if value is None:
            continue
        if isinstance(value, dict):
            value = value.get("bytes") or value.get("path")
        if isinstance(value, str):
            if value.startswith("data:image/"):
                images.append(value)
                continue
            path = Path(value)
            if not path.is_absolute():
                if not image_root:
                    raise ValueError("Relative question image requires --image-root")
                path = Path(image_root) / path
            value = path.read_bytes()
        if not isinstance(value, bytes):
            raise ValueError("Unsupported question image; export as bytes or a local path")
        from PIL import Image
        with Image.open(io.BytesIO(value)) as image:
            output = io.BytesIO()
            image.convert("RGB").save(output, format="JPEG")
        images.append("data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode())
    placeholders = re.findall(r"<image[ _](\d+)>", str(row.get("question", "")), flags=re.I)
    if placeholders and (not images or max(map(int, placeholders)) > len(images)):
        raise ValueError("Question references an image that was not supplied")
    return images


def normalize(dataset, rows, video_root, *, answers=None, image_root=None):
    """Yield (QA row, subtitle source info); do not silently drop malformed QA."""
    if dataset not in PROTOCOLS:
        raise ValueError("Unknown paper benchmark")
    for raw in rows:
        if dataset == "lvbench" and "qa" in raw:
            expanded = [{**q, "_parent": raw} for q in raw["qa"]]
        elif dataset == "video-mme" and "questions" in raw:
            expanded = [{**raw, **q} for q in raw["questions"]]
        else:
            expanded = [raw]
        for row in expanded:
            parent = row.get("_parent", row)
            if dataset == "mmvu" and row.get("question_type") != "multiple-choice":
                continue
            if dataset == "video-mmmu" and row.get("question_type", "multiple-choice") != "multiple-choice":
                raise ValueError("LensWalk paper Video-MMMU protocol expects multiple-choice QA")
            if dataset == "video-mme" and str(row.get("duration", "")).lower() != "long":
                continue
            if dataset == "longvideobench" and not 900 <= _time(row["duration"]) <= 3600:
                continue
            uid = _pick(row, "q_uid", "question_id", "uid", "id")
            if uid is None:
                raise ValueError("Missing question ID")
            uid = str(uid)
            if dataset == "egoschema" and answers is not None and uid not in answers:
                continue
            question = str(row["question"]).strip()
            if not question:
                raise ValueError("Empty question")
            options = _pick(row, "candidates", "options", "choices")
            if dataset == "egoschema" and options is None:
                options = [row[f"option{i}"] for i in range(5)]
            if options is not None:
                options = _choices(options)
                count = len(options)
            elif dataset == "lvbench":
                letters = re.findall(r"(?:^|\n)\s*\(([A-Z])\)", question)
                if letters != [chr(65+i) for i in range(len(letters))] or len(letters) < 2:
                    raise ValueError("LVBench question must contain consecutive embedded choices")
                count = len(letters)
            else:
                raise ValueError("Missing multiple-choice options")
            answer = answers[uid] if answers is not None and dataset == "egoschema" else _pick(row, "correct_choice", "answer", "golden_answer")
            answer = _answer(answer, count, zero_based=dataset in ("egoschema", "longvideobench"))
            video = _pick(row, "video_path", "video_path_abs", "videoID", "video", "video_id")
            if dataset == "egoschema":
                video = _pick(row, "video_path", "video_path_abs") or uid
            if dataset == "lvbench":
                video = _pick(row, "video_path") or parent["key"]
            if dataset == "video-mmmu" and video is None:
                subject = "_".join(uid.split("_")[1:-1])
                domains = {
                    "Art": "Art Art_Theory Design Music",
                    "Science": "Biology Chemistry Geography Math Physics",
                    "Humanities": "History Literature Sociology Psychology",
                    "Engineering": "Agriculture Architecture_and_Engineering Computer_Science Electronics Energy_and_Power Materials Mechanical_Engineering",
                    "Medicine": "Basic_Medical_Science Clinical_Medicine Diagnostics_and_Laboratory_Medicine Pharmacy Public_Health",
                    "Business": "Accounting Economics Finance Manage Marketing",
                }
                domain = next((d for d, subjects in domains.items() if subject in subjects.split()), None)
                if domain is None:
                    raise ValueError("Cannot resolve Video-MMMU subject; provide a local video_path")
                video = str(Path(domain) / (uid + ".mp4"))
            if video is None:
                raise ValueError("Missing media path")
            duration = _pick(row, "duration_sec", "video_duration")
            if dataset in ("egoschema", "longvideobench"):
                duration = duration or row.get("duration")
            if dataset == "lvbench" and duration is None:
                minutes = parent.get("video_info", {}).get("duration_minutes")
                duration = float(minutes)*60 if minutes is not None else None
            output = {"id": f"{dataset}:{uid}", "source_id": str(video),
                      "paper_dataset": dataset, "question": question,
                      "question_type": "multiple-choice", "video_path": _media_path(video, video_root),
                      "answer": answer}
            taxonomy = {k: row[k] for k in ("domain", "sub_category", "task_type", "category") if k in row}
            if dataset == "mmvu":
                taxonomy["subject"] = row.get("metadata", {}).get("subject")
            if dataset == "lvbench":
                taxonomy["question_types"] = row.get("question_type", [])
            if dataset == "video-mmmu":
                taxonomy["stage"] = uid.split("_")[0]
            if taxonomy:
                output["benchmark_metadata"] = taxonomy
            if options is not None:
                output["options"] = options
            if duration is not None:
                duration = _time(duration)
                if duration <= 0:
                    raise ValueError("Non-positive duration")
                output["duration"] = duration
            if dataset == "video-mmmu":
                images = _question_images(row, image_root)
                if images:
                    output["image_url"] = images
            subtitle = None
            if dataset == "longvideobench":
                subtitle = (row["subtitle_path"], _time(row.get("starting_timestamp_for_subtitles", 0)))
            yield output, subtitle


def prepare(dataset, annotations, video_root, output, *, answers_path=None,
            subtitle_root=None, image_root=None, probe=False):
    destination = Path(output).resolve()
    if destination.suffix != ".jsonl":
        raise ValueError("Prepared output must use the .jsonl extension")
    if destination.exists() or destination.with_suffix(".manifest.json").exists():
        raise FileExistsError("Choose a new output path; existing manifests are not overwritten")
    rows = []
    for path in annotations:
        rows.extend(read_annotations(path))
    answers = json.loads(Path(answers_path).read_text()) if answers_path else None
    normalized = list(normalize(dataset, rows, video_root, answers=answers, image_root=image_root))
    if not normalized:
        raise ValueError("No samples match the paper split")
    ids = [row["id"] for row, _ in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs; do not merge duplicate splits")
    cache, issues, assets = {}, [], {}
    for row, subtitle in normalized:
        path = Path(row["video_path"])
        if not path.is_file() or path.stat().st_size == 0:
            issues.append({"id": row["id"], "video_path": str(path), "error": "missing or empty media"})
            continue
        if probe or "duration" not in row:
            try:
                if str(path) not in cache:
                    cache[str(path)] = probe_media(path)
                row["duration"] = cache[str(path)]
            except (ValueError, subprocess.SubprocessError, OSError) as exc:
                issues.append({"id": row["id"], "error": str(exc)})
                continue
        if subtitle:
            if not subtitle_root:
                raise ValueError("The paper LongVideoBench protocol requires --subtitle-root")
            source, offset = subtitle
            source = Path(subtitle_root) / source
            lines = normalize_subtitles(json.loads(source.read_text()), offset, row["duration"])
            if not lines:
                raise ValueError(f"No usable ASR lines for {row['id']}")
            name = hashlib.sha256(row["id"].encode()).hexdigest()[:20] + ".json"
            path = destination.parent / (destination.stem + "_assets") / "subtitles" / name
            assets[path] = json.dumps(lines, ensure_ascii=False, indent=2) + "\n"
            row["subtitle_path"] = str(path)
    if issues:
        raise ValueError(json.dumps({"invalid_samples": len(issues), "examples": issues[:10],
                                    "policy": "No samples were silently excluded; no prepared output was written"}, ensure_ascii=False))
    manifest = {
        "kind": "lenswalk_paper_qa_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset, "paper_protocol": PROTOCOLS[dataset],
        "questions": len(normalized), "unique_videos": len({r["video_path"] for r, _ in normalized}),
        "matches_paper_question_count": len(normalized) == PROTOCOLS[dataset]["questions"],
        "source_sha256": {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for p in [*annotations, *([answers_path] if answers_path else [])]},
        "media_checked": "ffprobe" if probe else "existence/size; ffprobe when duration is absent",
        "duration_seconds": {"min": min(r["duration"] for r, _ in normalized),
                             "max": max(r["duration"] for r, _ in normalized)},
        "answer_distribution": dict(Counter(r["answer"] for r, _ in normalized)),
        "original_models_reproduced": False,
        "raw_audio": False, "asr_to_planner": dataset == "longvideobench",
        "output": str(destination),
        "media_files": {str(p): {"size_bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                        for p in sorted({Path(r["video_path"]) for r, _ in normalized})},
        "asset_sha256": {str(p): hashlib.sha256(text.encode()).hexdigest() for p, text in assets.items()},
    }
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in normalized)
    manifest["output_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    for path, text in assets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    destination.write_text(payload)
    destination.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


# Unified audio-visual QA format written by the benchmark adapters in MultiTest/bench_common (2026-12-14).
# Same integrity fields as lenswalk_paper_qa_v1; the infer loop keeps only AV_QA_SESSION_FIELDS of each row.
AV_QA_KIND = "lenswalk_av_qa_v1"
AV_QA_SESSION_FIELDS = ("id", "question", "video_path", "duration", "question_type", "answer")


def verify_prepared(path):
    """Reject changed prepared QA/media/ASR before an inference request is sent."""
    path = Path(path)
    manifest_path = path.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("kind") not in ("lenswalk_paper_qa_v1", AV_QA_KIND):
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["output_sha256"]:
        raise ValueError("Prepared QA changed after preparation; create a new experiment")
    for filename, stat in manifest["media_files"].items():
        actual = Path(filename).stat()
        if (actual.st_size, actual.st_mtime_ns) != (stat["size_bytes"], stat["mtime_ns"]):
            raise ValueError(f"Media changed after preparation: {filename}")
    for filename, digest in manifest["asset_sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"ASR changed after preparation: {filename}")
    return manifest
