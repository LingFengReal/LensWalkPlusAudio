from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from .data import group_split, load_samples, read_records
from .media import AVReader, probe
from .metrics import evaluate, normalize_gt, gt_timing_warnings
from .runner import fingerprint, run_sample


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def code_version():
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for path in sorted(list((root/"avid").glob("*.py")) + [root/"vcs/vcs_dispatcher.py"]):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except subprocess.SubprocessError:
        commit = None
    return {"commit": commit, "source_sha256": digest.hexdigest()}


def annotation_inventory(pattern):
    files = []
    for filename in sorted(glob.glob(pattern)):
        path = Path(filename)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024*1024), b""):
                digest.update(chunk)
        files.append({"path": str(path.resolve()), "size": path.stat().st_size, "sha256": digest.hexdigest()})
    return files


def software_versions():
    versions = {"python": sys.version}
    for package in ("av", "numpy", "pydantic", "PyYAML"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for role, env in (("planner", "OPENAI"), ("observer", "TOOL_OPENAI")):
        section = config[role]
        section["base_url"] = os.environ.get(env+"_BASE_URL", section["base_url"])
        section["api_key"] = os.environ.get(env+"_API_KEY", "EMPTY")
    config["code_version"] = code_version()
    return config


def redact(config):
    config = json.loads(json.dumps(config))
    for role in ("planner", "observer"):
        config[role].pop("api_key", None)
    return config


def select_samples(args):
    samples = list(load_samples(args.annotations, args.media_root))
    if getattr(args, "split_manifest", None):
        manifest = json.loads(Path(args.split_manifest).read_text())
        missing = [s.sample_id for s in samples if s.sample_id not in manifest["assignments"]]
        if missing:
            raise ValueError("split manifest does not cover all annotation samples")
        group_assignments = {}
        for sample in samples:
            if manifest.get("grouping", {}).get(sample.sample_id) != sample.source_id:
                raise ValueError("sample grouping differs from the frozen split manifest")
            assignment = manifest["assignments"][sample.sample_id]
            previous = group_assignments.setdefault(sample.source_id, assignment)
            if previous != assignment:
                raise ValueError("source video crosses split boundaries")
        samples = [s for s in samples if manifest["assignments"][s.sample_id] == args.split]
    if getattr(args, "limit", None) is not None:
        samples = samples[:args.limit]
    if not samples:
        raise ValueError("no samples selected")
    return samples


def parser():
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="LensWalk AVID media validation, inference and offline evaluation")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("check", "split", "infer", "evaluate"):
        child = sub.add_parser(name)
        child.add_argument("--annotations", required=True, help="JSON/JSONL file or quoted glob")
        child.add_argument("--media-root", required=True)
        if name != "split":
            child.add_argument("--limit", type=int)
            child.add_argument("--split-manifest")
            child.add_argument("--split", choices=["dev", "test"], default="dev")
        if name in ("check", "evaluate"):
            child.add_argument("--task", choices=["segment", "fullvideo"], required=True)
            child.add_argument("--output", required=True)
        if name == "check":
            child.add_argument("--visual-only", action="store_true")
            child.add_argument("--strict-gt-bounds", action="store_true",
                               help="Fail on GT endpoints exceeding video duration beyond 0.1s rounding tolerance")
        elif name == "split":
            child.add_argument("--output", required=True)
            child.add_argument("--seed", type=int, default=42)
            child.add_argument("--dev-fraction", type=float, default=0.2)
        elif name == "infer":
            child.add_argument("--mode", choices=["B0", "B1", "B2", "B3"], required=True)
            child.add_argument("--config", default=str(root/"tool_configs/avid_minicpm.yaml"))
            child.add_argument("--output-dir", required=True)
            child.add_argument("--resume", action="store_true")
            child.add_argument("--phase", choices=["online", "observe", "summarize"], default="online")
            child.add_argument("--observations", help="saved B2 predictions.jsonl for summarize")
        elif name == "evaluate":
            child.add_argument("--predictions", required=True, help="predictions.jsonl or quoted sample result glob")
            child.add_argument("--iou-threshold", type=float, default=0.5)
            child.add_argument("--official-dir")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    samples = select_samples(args)
    if args.command == "split":
        atomic_json(args.output, group_split(samples, args.seed, args.dev_fraction))
        print(json.dumps({"samples": len(samples), "output": args.output}))
    elif args.command == "check":
        rows = []
        for sample in samples:
            row = {"sample_id": sample.sample_id, "qa_id": sample.qa_id, "source_id": sample.source_id,
                   "group_inferred": sample.group_inferred, "status": "ok"}
            try:
                info = probe(sample.video_path)
                _, gt_events = normalize_gt(sample.ground_truth, info["duration_sec"], args.task)
                row["annotation_timing_warnings"] = gt_timing_warnings(gt_events, info["duration_sec"])
                if args.strict_gt_bounds and any(not w["within_rounding_tolerance"] for w in row["annotation_timing_warnings"]):
                    raise ValueError("official GT endpoint exceeds media duration; inspect annotation_timing_warnings")
                reader = AVReader(sample.video_path, info)
                row["media_info"] = info
                row["windows"] = [reader.read(s, e, 2, 2, audio=not args.visual_only).audit for s, e in
                                  [(0, min(0.75, info["duration_sec"])),
                                   (max(0, info["duration_sec"]-0.65), info["duration_sec"])]]
            except Exception as exc:
                row.update(status="error", error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
        summary = {"samples": len(rows), "failed": sum(r["status"] != "ok" for r in rows),
                   "annotation_warning_samples": sum(bool(r.get("annotation_timing_warnings")) for r in rows)}
        atomic_json(args.output, {**summary, "checks": rows})
        print(json.dumps(summary))
        return int(any(r["status"] != "ok" for r in rows))
    elif args.command == "infer":
        if args.phase != "online" and args.mode != "B2":
            raise ValueError("staged inference is only defined for B2")
        if args.phase == "summarize" and not args.observations:
            raise ValueError("--observations required for B2 summarize")
        config = load_config(args.config)
        directory = Path(args.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        public_config = redact(config)
        metadata = {"mode": args.mode, "phase": args.phase, "config": public_config,
                    "annotation_pattern": args.annotations, "samples": [s.sample_id for s in samples],
                    "annotation_inventory": annotation_inventory(args.annotations),
                    "software_versions": software_versions(),
                    "side_channels": {"subtitles": False, "initial_frames": False, "subject_registry": False,
                                      "forced_stitched_summary": False},
                    "cost_policy": "submitted media; repeats/retries charged; no cache; tokens unavailable when backend omits them"}
        manifest_path = directory/"manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != metadata:
            raise ValueError("output directory belongs to a different experiment; choose a new directory")
        atomic_json(manifest_path, metadata)
        saved = {row["sample_id"]: row for row, _ in read_records(args.observations)} if args.observations else {}
        all_results = []
        for index, sample in enumerate(samples, 1):
            result_path = directory/"samples"/(sample.sample_id+".json")
            expected = fingerprint(sample, args.mode, public_config, args.phase)
            if args.phase == "summarize":
                if sample.sample_id not in saved:
                    raise ValueError("saved observations do not cover all selected samples")
                # Freeze the actual prior evidence as well as current model/sampling configuration.
                expected = hashlib.sha256((expected+json.dumps(saved[sample.sample_id], sort_keys=True)).encode()).hexdigest()
            previous = json.loads(result_path.read_text()) if result_path.exists() else None
            if previous and not args.resume:
                raise ValueError("existing sample result; use --resume or a new output directory")
            if previous and previous.get("fingerprint") != expected:
                raise ValueError("resume fingerprint differs (code/config/media/observations changed)")
            if previous and previous["status"] in ("ok", "insufficient_evidence"):
                result = previous
            else:
                result = run_sample(sample, args.mode, config, phase=args.phase,
                                    saved_observations=saved.get(sample.sample_id))
                if previous:
                    result["previous_attempts"] = [*previous.get("previous_attempts", []),
                                                   {k: v for k, v in previous.items() if k != "previous_attempts"}]
                result["fingerprint"] = expected
                atomic_json(result_path, result)
            all_results.append(result)
            print(json.dumps({"progress": f"{index}/{len(samples)}", "sample_id": sample.sample_id,
                              "status": result["status"], "budget": result.get("budget")}), flush=True)
        target = directory/"predictions.jsonl"
        temp = target.with_suffix(".jsonl.tmp")
        temp.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in all_results), encoding="utf-8")
        temp.replace(target)
        return int(any(r["status"] not in ("ok", "insufficient_evidence") for r in all_results))
    else:
        results = [row for row, _ in read_records(args.predictions)]
        report = evaluate(results, samples, args.task, args.iou_threshold, args.official_dir)
        atomic_json(args.output, report)
        print(json.dumps({k: v for k, v in report.items() if k not in ("per_sample", "matched_category_confusion")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
