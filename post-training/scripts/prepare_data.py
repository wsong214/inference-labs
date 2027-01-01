#!/usr/bin/env python3
"""CPU data prep: license filter, length filter, contamination, pinned eval ids."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.prepare import prepare_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data"))
    parser.add_argument("--sft-n", type=int, default=6000)
    parser.add_argument("--dpo-n", type=int, default=2000)
    args = parser.parse_args()
    summary = prepare_all(Path(args.out), sft_n=args.sft_n, dpo_n=args.dpo_n)
    print(summary["sft"]["sampled"], "SFT examples;", summary["dpo"]["sampled"], "DPO pairs")
    print("packed tokens", summary["sft"]["packed_tokens"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
