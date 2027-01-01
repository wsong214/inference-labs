#!/usr/bin/env python3
"""Compare speculative greedy output with target-only greedy output on a few prompts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

from src.config import CORRECTNESS_CSV_PATH, run_dir
from src.correctness import run_correctness_check, summarize_correctness
from src.models import load_models, require_cuda


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Write results/correctness.csv. Required to replace the published table.",
    )
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()
    if args.publish and args.csv is not None:
        print("Use either --publish or --csv, not both.", file=sys.stderr)
        return 1
    if args.csv is not None:
        output_path = args.csv
    elif args.publish:
        output_path = CORRECTNESS_CSV_PATH
    else:
        output_path = run_dir(args.run_id) / "correctness.csv"
    try:
        device = require_cuda()
        tokenizer, draft_tokenizer, target, draft = load_models(device)
        rows = run_correctness_check(
            target, draft, tokenizer, draft_tokenizer, device, output_path=output_path
        )
    except RuntimeError as exc:
        print(f"Correctness check did not run: {exc}", file=sys.stderr)
        return 1
    print(summarize_correctness(rows))
    print(f"Wrote {output_path}")
    mismatches = [row for row in rows if not row["match"]]
    return 0 if not mismatches else 2


if __name__ == "__main__":
    raise SystemExit(main())
