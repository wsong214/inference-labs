"""Prepare a 50-trace sample for human labels. Does not invent labels."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from eval.config import N_HUMAN_LABELS, SEED

TAXONOMY = (
    "retrieval",
    "reasoning",
    "schema_or_tool_misuse",
    "premature_stopping",
    "hallucinated_evidence",
    "verifier_failure",
    "correct",
    "other",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=N_HUMAN_LABELS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    rows = []
    for path in args.traces:
        with Path(path).open() as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    if len(rows) < args.n:
        raise SystemExit(
            f"Need at least {args.n} real traces to sample; found {len(rows)}. "
            "Run the GPU eval first. Do not fill this file with model-made labels."
        )
    rng = random.Random(args.seed)
    sample = rng.sample(rows, args.n)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for index, row in enumerate(sample, start=1):
            packet = {
                "sample_id": f"human-{index:02d}",
                "task_id": row["task"]["id"],
                "category": row["task"]["category"],
                "policy": row["trace"]["policy"],
                "prompt": row["task"]["prompt"],
                "output": row["trace"]["output"],
                "tool_calls": row["trace"].get("tool_calls") or [],
                "programmatic_success": row["grade"]["success"],
                "programmatic_reason": row["grade"]["reason"],
                "human_label": None,
                "human_taxonomy": None,
                "human_notes": None,
                "allowed_taxonomy": list(TAXONOMY),
            }
            handle.write(json.dumps(packet) + "\n")
    print(f"Wrote {args.n} unlabeled traces to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
