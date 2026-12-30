#!/usr/bin/env python3
"""Run the quantization lab and write a results CSV under runs/<run-id>/."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantlab.experiment import PRESETS, run_lab, write_unmeasured  # noqa: E402
from quantlab.load import DEFAULT_MODEL  # noqa: E402

PUBLISHED_RESULTS = ROOT / "results"


def default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_out_dir(out: str | None, publish: bool, run_id: str | None) -> Path:
    if publish and out:
        raise SystemExit("Use either --publish or --out, not both.")
    if publish:
        return PUBLISHED_RESULTS
    if out:
        return Path(out)
    return ROOT / "runs" / (run_id or default_run_id())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None)
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory. Defaults to runs/<run-id>/.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run folder name under runs/. Ignored when --out or --publish is set.",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Write results/results.csv. Required to replace the published table.",
    )
    parser.add_argument(
        "--placeholder",
        action="store_true",
        help="Write a not-yet-measured CSV without loading a model",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip run_ids already marked measured for this model in the output CSV",
    )
    args = parser.parse_args()
    out_dir = resolve_out_dir(args.out, args.publish, args.run_id)
    if args.placeholder:
        path = write_unmeasured(
            "not yet measured: run scripts/run_lab.py on a machine that can load the model",
            model_id=args.model,
            out_dir=out_dir,
        )
        print(path)
        return
    path = run_lab(
        model_id=args.model,
        device_name=args.device,
        preset_name=args.preset,
        out_dir=out_dir,
        resume=args.resume,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
