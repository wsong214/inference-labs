"""Paired success metrics, MDE, cost, and abstention scores."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from eval.config import L4_ALL_IN_USD_PER_HOUR, N_TASKS


def summarize_policy(rows: list[dict], wall_s: float | None = None) -> dict:
    n = len(rows)
    successes = sum(1 for row in rows if row["grade"]["success"])
    tokens = [row["trace"]["input_tokens"] + row["trace"]["output_tokens"] for row in rows]
    latencies = [row["trace"]["latency_s"] for row in rows]
    tool_calls = [len(row["trace"].get("tool_calls") or []) for row in rows]
    invalid = 0
    total_tools = 0
    unnecessary = 0
    for row in rows:
        for call in row["trace"].get("tool_calls") or []:
            total_tools += 1
            if not call.get("ok"):
                invalid += 1
        if row["task"]["category"] in {"clarify", "abstain"} and (row["trace"].get("tool_calls") or []):
            unnecessary += 1
    busy = wall_s if wall_s is not None else sum(latencies)
    cost = (busy / 3600.0) * L4_ALL_IN_USD_PER_HOUR
    return {
        "n": n,
        "successes": successes,
        "success_rate": successes / n if n else 0.0,
        "mean_tokens": _mean(tokens),
        "mean_latency_s": _mean(latencies),
        "mean_steps": _mean([row["trace"].get("steps") or 0 for row in rows]),
        "tool_calls": total_tools,
        "invalid_tool_rate": (invalid / total_tools) if total_tools else 0.0,
        "unnecessary_tool_tasks": unnecessary,
        "cost_usd": cost,
        "cost_per_success_usd": (cost / successes) if successes else None,
        "by_category": _by_category(rows),
        "abstention": abstention_scores(rows),
        "citation_rate": _citation_rate(rows),
    }


def paired_delta(rows_a: list[dict], rows_b: list[dict], seed: int = 2026, draws: int = 2000) -> dict:
    by_a = {row["task"]["id"]: row["grade"]["success"] for row in rows_a}
    by_b = {row["task"]["id"]: row["grade"]["success"] for row in rows_b}
    ids = sorted(set(by_a) & set(by_b))
    diffs = [int(by_b[i]) - int(by_a[i]) for i in ids]
    n = len(diffs)
    delta = sum(diffs) / n if n else 0.0
    rng = random.Random(seed)
    boots = []
    for _ in range(draws):
        sample = [diffs[rng.randrange(n)] for _ in range(n)] if n else [0]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    lo = boots[int(0.025 * (draws - 1))] if boots else 0.0
    hi = boots[int(0.975 * (draws - 1))] if boots else 0.0
    b01 = sum(1 for i in ids if (not by_a[i]) and by_b[i])
    b10 = sum(1 for i in ids if by_a[i] and (not by_b[i]))
    q = (b01 + b10) / n if n else 0.0
    return {
        "n": n,
        "delta": delta,
        "ci95": [lo, hi],
        "q": q,
        "mcnemar_b01": b01,
        "mcnemar_b10": b10,
        "mde": mde(n, q if q > 0 else 0.25),
    }


def mde(n: int, q: float) -> float:
    if n <= 0:
        return float("nan")
    return math.sqrt(7.85 * q / n)


def planned_mde(n: int = N_TASKS, q: float = 0.25) -> float:
    return mde(n, q)


def recovery_rate(rows: list[dict]) -> float:
    injected = [row for row in rows if row.get("injection")]
    if not injected:
        return float("nan")
    return sum(1 for row in injected if row["grade"]["success"]) / len(injected)


def abstention_scores(rows: list[dict]) -> dict:
    tp = fp = fn = 0
    for row in rows:
        gold_abs = row["task"]["gold"]["status"] == "abstain"
        pred = row["grade"]["parsed"]["status"] in {"abstain", "unanswerable"}
        if pred and gold_abs:
            tp += 1
        elif pred and not gold_abs:
            fp += 1
        elif gold_abs and not pred:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    return {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}


def failure_counts(rows: list[dict]) -> dict:
    counts = Counter()
    for row in rows:
        if row["grade"]["success"]:
            continue
        counts[row["grade"]["reason"]] += 1
    return dict(counts)


def _by_category(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"]["category"]].append(row["grade"]["success"])
    return {
        category: {
            "n": len(values),
            "success_rate": sum(values) / len(values) if values else 0.0,
        }
        for category, values in groups.items()
    }


def _citation_rate(rows: list[dict]) -> float | None:
    needed = [row for row in rows if row["task"]["gold"].get("require_citations")]
    if not needed:
        return None
    return sum(1 for row in needed if row["grade"]["citation_ok"]) / len(needed)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
