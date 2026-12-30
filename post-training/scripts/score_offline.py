#!/usr/bin/env python3
"""Score generation JSONL files that already exist."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from posttrain.score import score_all  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--generations", required=True, help="Directory with base.jsonl, sft.jsonl, dpo.jsonl")
    parser.add_argument("--out", default=str(ROOT / "results" / "scores.json"))
    args = parser.parse_args()
    gen = Path(args.generations)
    paths = {name: gen / f"{name}.jsonl" for name in ("base", "sft", "dpo") if (gen / f"{name}.jsonl").exists()}
    if not paths:
        raise SystemExit("No generation files found")
    payload = score_all(Path(args.data), paths, Path(args.out))
    for name, row in payload["checkpoints"].items():
        print(
            name,
            "IFEval",
            round(row["ifeval_prompt_strict"], 4),
            "GSM8K-strict",
            round(row["gsm8k_strict_acc"], 4),
            "GSM8K-flexible",
            round(row["gsm8k_flexible_acc"], 4),
            "GSM8K-parse-fail",
            row["gsm8k_parse_failures"],
            "MMLU",
            round(row["mmlu_acc"], 4),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
