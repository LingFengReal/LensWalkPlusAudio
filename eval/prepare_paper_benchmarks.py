"""CLI for native-paper-data -> existing LensWalk multiple-choice QA entry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.paper_benchmarks import PROTOCOLS, prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PROTOCOLS)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--annotations", nargs="+", help="JSON / JSONL / Parquet files")
    parser.add_argument("--answers", help="EgoSchema subset_answers.json, when separate")
    parser.add_argument("--video-root")
    parser.add_argument("--subtitle-root", help="Required for paper-protocol LongVideoBench")
    parser.add_argument("--image-root", help="Local question images for Video-MMMU")
    parser.add_argument("--output", help="New normalized JSONL path")
    parser.add_argument("--probe", action="store_true", help="ffprobe every unique video")
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(PROTOCOLS, ensure_ascii=False, indent=2))
        return
    if not all([args.dataset, args.annotations, args.video_root, args.output]):
        parser.error("--dataset, --annotations, --video-root and --output are required")
    result = prepare(args.dataset, args.annotations, args.video_root, args.output,
                     answers_path=args.answers, subtitle_root=args.subtitle_root,
                     image_root=args.image_root, probe=args.probe)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
