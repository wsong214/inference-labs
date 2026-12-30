"""Write a short markdown report from a summary.json. Does not invent metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text())
    if summary.get("mock"):
        raise SystemExit("Refusing to write a results report from a mock run.")
    lines = [
        "# Lab 4 report",
        "",
        f"Model: `{summary['model']}` revision `{summary['revision']}`",
        f"vLLM {summary['vllm']}",
        f"Tasks: {summary['n_tasks']}",
        f"Planned MDE at q=0.25: {summary['planned_mde_q25']:.3f}",
        "",
        "## Policy table",
        "",
        "| Policy | Success | Mean tokens | Mean latency s | Cost USD | Cost / success |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in summary.get("policies", {}).items():
        cps = row.get("cost_per_success_usd")
        cps_s = f"{cps:.4f}" if cps is not None else "n/a"
        lines.append(
            f"| {name} | {row['success_rate']:.3f} | {row['mean_tokens']:.1f} | "
            f"{row['mean_latency_s']:.2f} | {row['cost_usd']:.4f} | {cps_s} |"
        )
    lines.extend(["", "## Paired comparisons", ""])
    for name, row in summary.get("paired", {}).items():
        lines.append(
            f"- {name}: delta {row['delta']:.3f}, 95% CI {row['ci95']}, "
            f"q={row['q']:.3f}, MDE={row['mde']:.3f}"
        )
    Path(args.out).write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
