from __future__ import annotations

from dataclasses import dataclass
import glob
import hashlib
import json
from pathlib import Path
import re


def read_records(pattern: str):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    for name in paths:
        path = Path(name)
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if line.strip():
                        yield json.loads(line), f"{path.resolve()}:{line_no}"
        else:
            value = json.loads(path.read_text(encoding="utf-8"))
            rows = value if isinstance(value, list) else value.get("samples", value.get("data", [value]))
            for index, row in enumerate(rows):
                yield row, f"{path.resolve()}:{index}"


def source_group(row: dict, qa_id: str) -> tuple[str, bool]:
    for field in ("source_id", "source_video_id", "original_video_id"):
        if row.get(field):
            return str(row[field]), False
    # Published qa_ids: neg_full_<source>, pos_full_<source>, neg_<source>_<segment>.
    value = re.sub(r"^(?:neg|pos)_", "", qa_id)
    if value.startswith("full_"):
        return value[5:], True
    return re.sub(r"_\d+$", "", value), True


@dataclass(frozen=True)
class Sample:
    sample_id: str
    qa_id: str
    source_id: str
    group_inferred: bool
    video_path: Path
    ground_truth: dict
    annotation_ref: str
    declared_duration: float | None

    def model_input(self, duration: float) -> dict:
        # Explicit allowlist: no question, filename, qa_id, labels or GT intervals.
        return {"sample_id": self.sample_id, "duration_sec": duration}


def load_samples(annotations: str, media_root: str):
    seen = set()
    for row, ref in read_records(annotations):
        qa_id = str(row.get("qa_id", row.get("id", "")))
        if not qa_id or qa_id in seen:
            raise ValueError(f"missing/duplicate qa_id at {ref}")
        seen.add(qa_id)
        raw_path = row.get("video_path", row.get("video_path_abs"))
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f"missing video_path at {ref}")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = Path(media_root) / path
        gt = row.get("ground_truth", row.get("label"))
        if not isinstance(gt, dict):
            raise ValueError(f"expected ground_truth object at {ref}")
        group, inferred = source_group(row, qa_id)
        duration = row.get("duration", row.get("video_duration"))
        yield Sample(
            "sample_" + hashlib.sha256(qa_id.encode()).hexdigest()[:16],
            qa_id, group, inferred, path.resolve(), gt, ref,
            float(duration) if duration is not None else None,
        )


def group_split(samples, seed: int, dev_fraction: float) -> dict:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between zero and one")
    assignments = {}
    for sample in samples:
        digest = hashlib.sha256(f"{seed}:{sample.source_id}".encode()).digest()
        fraction = int.from_bytes(digest[:8], "big") / 2**64
        assignments[sample.sample_id] = "dev" if fraction < dev_fraction else "test"
    return {"seed": seed, "dev_fraction": dev_fraction, "assignments": assignments,
            "grouping": {s.sample_id: s.source_id for s in samples},
            "inferred_groups": [s.sample_id for s in samples if s.group_inferred]}
