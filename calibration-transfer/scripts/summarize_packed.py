"""Consolidate a completed packed validation run from its downloaded records."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re

import numpy as np


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def numeric_box(response):
    final = response.rsplit("</think>", 1)[-1]
    boxes = re.findall(r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}", final)
    return str(Decimal(boxes[-1].replace(",", "")).normalize()) if boxes else None


def summarize(root):
    results = []
    comparisons = []
    rng = np.random.default_rng(0)
    tulu_reference = None
    for stage in (1, 2, 3):
        finish = sorted((root / f"stage-{stage}").glob("*/summary.json"))
        if not finish:
            continue
        summary_path = finish[-1]
        attempt = summary_path.parent
        summary = json.loads(summary_path.read_text())
        truth = {item["id"]: item.get("answer")
                 for item in json.loads((attempt / "inputs.json").read_text())}
        predictions = {}
        for condition, data in summary.items():
            rows = {r["id"]: r for r in read_jsonl(attempt / condition / "predictions.jsonl")}
            if set(rows) != set(truth):
                raise ValueError(f"{attempt.name}/{condition}: prediction IDs do not match the inputs")
            predictions[condition] = rows
            if condition == "bf16" and stage == 1:
                tulu_reference = rows
            if condition != "bf16" and not data["verification"]["packed_kernel_verified"]:
                raise ValueError(f"{attempt.name}/{condition}: packed kernel unverified")
            if condition == "transfer" and (data["timing"]["calibration_s"] != 0
                                            or data["timing"]["target_calibrated"]):
                raise ValueError(f"{attempt.name}/{condition}: transfer re-fit target calibration")
            seconds = sum(data["timing"][k] for k in ("calibration_s", "transform_s", "packing_s"))
            results.append({"stage": stage, "condition": condition, "prep_seconds": seconds,
                            "kernel_verified": data["verification"]["packed_kernel_verified"],
                            "metrics": data["metrics"], "summary": str(summary_path.relative_to(root))})

        native, transfer = predictions["native"], predictions["transfer"]
        for task in sorted({row["task"] for row in native.values()}):
            keys = [key for key in native if native[key]["task"] == task]
            delta = np.array([int(transfer[key]["correct"]) - int(native[key]["correct"]) for key in keys])
            resamples = rng.choice(delta, size=(20_000, len(delta))).mean(axis=1)
            comparisons.append({"stage": stage, "task": task, "n": len(keys),
                                "transfer_minus_native": float(delta.mean()),
                                "paired_prompt_bootstrap_95": np.quantile(resamples, [0.025, 0.975]).tolist(),
                                "native_only_correct": int((delta < 0).sum()),
                                "transfer_only_correct": int((delta > 0).sum())})
            if stage == 2 and (tulu_reference is None or not set(keys) <= set(tulu_reference)):
                raise ValueError("Stage 2 must use the Stage 1 Tülu reference prompts")

        if stage == 3:
            def answers(rows):
                return {key: row["answer"] or numeric_box(row["response"]) for key, row in rows.items()}

            reference = answers(predictions["bf16"])
            for condition, rows in predictions.items():
                parsed = answers(rows)
                results_row = next(r for r in results if r["stage"] == stage and r["condition"] == condition)
                results_row["boxed_numeric_sensitivity"] = {
                    "accuracy": sum(parsed[k] == truth[k] for k in truth) / len(truth),
                    "agreement": sum(parsed[k] == reference[k] for k in truth) / len(truth),
                    "unparsed": sum(parsed[k] is None for k in truth),
                }
    return {"conditions": results, "paired_comparisons": comparisons,
            "bootstrap_scope": "prompt variation conditional on the single calibration fit"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    path = args.run / "validation_summary.json"
    path.write_text(json.dumps(summarize(args.run), indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
