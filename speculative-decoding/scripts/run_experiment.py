#!/usr/bin/env python3
"""Run the full speculative-decoding sweep on one GPU and write a raw CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_REPEATS, PUBLISHED_RESULTS, run_dir
from src.experiment import run_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefer-vllm",
        action="store_true",
        help="Probe vLLM speculative decoding. Use it only if the probe succeeds.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Where to write the raw CSV. Defaults to runs/<run-id>/raw_runs.csv.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run folder name under runs/. Ignored when --csv or --publish is set.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Write results/raw_runs.csv. Required to replace the published table.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Paired timing repeats per prompt. Default 1 matches the published run.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        print("repeats must be at least 1", file=sys.stderr)
        return 1
    if args.publish and args.csv is not None:
        print("Use either --publish or --csv, not both.", file=sys.stderr)
        return 1
    if args.csv is not None:
        csv_path = args.csv
    elif args.publish:
        csv_path = PUBLISHED_RESULTS / "raw_runs.csv"
    else:
        csv_path = run_dir(args.run_id) / "raw_runs.csv"
    try:
        path = run_experiment(
            prefer_vllm=args.prefer_vllm,
            raw_csv_path=csv_path,
            repeats=args.repeats,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Experiment did not run: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
