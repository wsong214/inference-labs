"""Build Lab 1 tables and plots from measured CSV/JSON. Refuses empty or placeholder results."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def measured(rows, **filters):
    out = []
    for row in rows:
        if row.get("status") != "measured":
            continue
        if all(str(row.get(key)) == str(value) for key, value in filters.items()):
            out.append(row)
    return out


def as_float(row, key):
    value = row.get(key)
    if value in (None, "", "None"):
        return None
    return float(value)


def summarize_phase1(rows):
    groups = defaultdict(list)
    for row in measured(rows, phase="phase1"):
        groups[(row["precision"], row["workload"], row["concurrency"])].append(row)
    summary = []
    for key, group in sorted(groups.items()):
        precision, workload, concurrency = key
        summary.append(
            {
                "precision": precision,
                "workload": workload,
                "concurrency": int(concurrency),
                "repeats": len(group),
                "ttft_p50_ms": median(as_float(row, "ttft_p50_ms") for row in group),
                "ttft_p95_ms": median(as_float(row, "ttft_p95_ms") for row in group),
                "tpot_p50_ms": median(as_float(row, "tpot_p50_ms") for row in group),
                "tpot_p95_ms": median(as_float(row, "tpot_p95_ms") for row in group),
                "output_tok_s": median(as_float(row, "output_tok_s") for row in group),
                "usd_per_million_output_tokens": median(
                    as_float(row, "usd_per_million_output_tokens") for row in group
                ),
            }
        )
    return summary


def plot_pareto(summary, destination: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, workload in zip(axes, ("short", "rag")):
        for precision, marker in (("bf16", "o"), ("fp8", "s"), ("awq", "D")):
            points = [row for row in summary if row["precision"] == precision and row["workload"] == workload]
            if not points:
                continue
            ax.scatter(
                [row["usd_per_million_output_tokens"] for row in points],
                [row["tpot_p50_ms"] for row in points],
                marker=marker,
                label=precision,
            )
            for row in points:
                ax.annotate(f"c{row['concurrency']}", (row["usd_per_million_output_tokens"], row["tpot_p50_ms"]))
        ax.set_title(workload)
        ax.set_xlabel("USD / million output tokens")
        ax.set_ylabel("p50 TPOT (ms)")
        ax.legend()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def write_report(out: Path, summary, quality, winners, run_meta) -> None:
    lines = [
        "# Lab 1 report",
        "",
        "Measured Qwen2.5-7B-Instruct serving on one L40S. CUDA graphs were on for every measured cell.",
        "Prefix caching stayed off during the precision sweep. Chunked prefill stayed on.",
        "",
        f"Winners by short-chat cost per million output tokens: {', '.join(winners)}.",
        "",
        "## Quality",
        "",
    ]
    if quality:
        lines.append("| Precision | GSM8K strict | GSM8K flexible | MMLU | Gate |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for precision, row in quality.items():
            lines.append(
                f"| {precision} | {row['gsm8k_strict_acc']:.3f} | {row['gsm8k_flexible_acc']:.3f} | "
                f"{row['mmlu_acc']:.3f} | {row.get('gate', '')} |"
            )
        lines.append("")
        for precision in ("fp8", "awq"):
            if precision in quality and "gsm8k" in quality[precision]:
                gsm = quality[precision]["gsm8k"]
                mmlu = quality[precision]["mmlu"]
                lines.append(
                    f"{precision} vs BF16: GSM8K delta {gsm['delta']:+.3f} "
                    f"(95% CI {gsm['delta_ci95'][0]:+.3f} to {gsm['delta_ci95'][1]:+.3f}, "
                    f"McNemar p={gsm['mcnemar_p']:.3g}); "
                    f"MMLU delta {mmlu['delta']:+.3f} "
                    f"(95% CI {mmlu['delta_ci95'][0]:+.3f} to {mmlu['delta_ci95'][1]:+.3f}, "
                    f"McNemar p={mmlu['mcnemar_p']:.3g})."
                )
        lines.append("")
    lines.extend(["## Phase 1 medians", "", "| Precision | Workload | Conc. | p50 TTFT | p50 TPOT | out tok/s | $/M out |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in summary:
        lines.append(
            f"| {row['precision']} | {row['workload']} | {row['concurrency']} | "
            f"{row['ttft_p50_ms']:.1f} | {row['tpot_p50_ms']:.1f} | {row['output_tok_s']:.1f} | "
            f"{row['usd_per_million_output_tokens']:.2f} |"
        )
    if run_meta:
        lines.extend(
            [
                "",
                "## Run",
                "",
                f"Elapsed hours: {run_meta.get('elapsed_h')}",
                f"Estimated L40S spend at $2.44/h: {run_meta.get('estimated_l4_usd')}",
            ]
        )
    lines.extend(
        [
            "",
            "Cite `llm-serving/` for chunked prefill on 0.5B and `kv-cache/` for INT8 KV internals.",
            "",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    results = args.run / "results.csv"
    if not results.exists():
        raise SystemExit(f"no measured results at {results}")
    rows = read_rows(results)
    if not any(row.get("status") == "measured" for row in rows):
        raise SystemExit("results.csv has no measured rows; refusing to invent a report")
    summary = summarize_phase1(rows)
    plot_pareto(summary, args.run / "pareto.png")
    quality = {}
    quality_path = args.run / "quality_summary.json"
    if quality_path.exists():
        quality = json.loads(quality_path.read_text())
    winners = []
    winners_path = args.run / "winners.json"
    if winners_path.exists():
        winners = json.loads(winners_path.read_text()).get("winners", [])
    run_meta = {}
    run_path = args.run / "run.json"
    if run_path.exists():
        run_meta = json.loads(run_path.read_text())
    write_report(args.run, summary, quality, winners, run_meta)
    print(f"wrote {args.run / 'REPORT.md'} and {args.run / 'pareto.png'}")


if __name__ == "__main__":
    main()
