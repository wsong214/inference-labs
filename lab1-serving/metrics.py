"""Latency, goodput, cost, and paired quality statistics."""

from __future__ import annotations

import math
from statistics import median

from pins import GOODPUT_PROFILES, L4_ALL_IN_USD_PER_HOUR


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def ttft_ms(trace) -> float:
    return (trace.token_events[0][0] - trace.sent_s) * 1000


def tpot_ms(trace) -> float | None:
    if trace.output_tokens < 2 or len(trace.token_events) < 2:
        return None
    return (trace.token_events[-1][0] - trace.token_events[0][0]) * 1000 / (trace.output_tokens - 1)


def e2e_ms(trace) -> float:
    return (trace.done_s - trace.sent_s) * 1000


def cell_metrics(start, traces, samples, expected_requests) -> dict:
    good = [trace for trace in traces if not trace.error]
    metrics = {
        "requests": len(traces),
        "ok": len(good),
        "errors": len(traces) - len(good),
        "gpu_idle_mib": samples[0] if samples else None,
        "gpu_peak_mib": max(samples) if samples else None,
        "gpu_samples": len(samples),
    }
    if len(good) != expected_requests or len(traces) != expected_requests:
        return {**metrics, "status": "incomplete", "note": "request failures or incomplete batch"}
    if any(not trace.token_events for trace in good):
        return {**metrics, "status": "incomplete", "note": "a successful stream had no token events"}
    duration = max(trace.done_s for trace in good) - start
    output_tokens = sum(trace.output_tokens for trace in good)
    prompt_tokens = sum(trace.prompt_tokens for trace in good)
    metrics.update(
        status="measured",
        note="",
        duration_s=duration,
        output_tok_s=output_tokens / duration,
        input_tok_s=prompt_tokens / duration,
        total_tok_s=(output_tokens + prompt_tokens) / duration,
        requests_s=len(good) / duration,
        output_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        client_lag_p99_ms=quantile([(trace.sent_s - trace.scheduled_s) * 1000 for trace in good], 0.99),
    )
    kinds = sorted({trace.kind for trace in good})
    for kind in kinds:
        group = [trace for trace in good if trace.kind == kind]
        ttft = [ttft_ms(trace) for trace in group]
        e2e = [e2e_ms(trace) for trace in group]
        tpot = [value for trace in group if (value := tpot_ms(trace)) is not None]
        metrics[f"{kind}_n"] = len(group)
        for pct in (50, 95):
            metrics[f"{kind}_ttft_p{pct}_ms"] = quantile(ttft, pct / 100)
            metrics[f"{kind}_e2e_p{pct}_ms"] = quantile(e2e, pct / 100)
            metrics[f"{kind}_tpot_p{pct}_ms"] = quantile(tpot, pct / 100)
    # Convenience aliases when a cell has a single class.
    if len(kinds) == 1:
        kind = kinds[0]
        for pct in (50, 95):
            metrics[f"ttft_p{pct}_ms"] = metrics[f"{kind}_ttft_p{pct}_ms"]
            metrics[f"e2e_p{pct}_ms"] = metrics[f"{kind}_e2e_p{pct}_ms"]
            metrics[f"tpot_p{pct}_ms"] = metrics[f"{kind}_tpot_p{pct}_ms"]
    metrics.update(cost_fields(metrics["output_tok_s"], metrics["input_tok_s"], metrics["requests_s"]))
    metrics.update(goodput_fields(good, duration))
    return metrics


def cost_fields(output_tok_s, input_tok_s, requests_s, hourly=L4_ALL_IN_USD_PER_HOUR) -> dict:
    def per_million(rate):
        if not rate:
            return None
        return hourly / (rate * 3600) * 1_000_000

    return {
        "hourly_usd": hourly,
        "usd_per_million_output_tokens": per_million(output_tok_s),
        "usd_per_million_input_tokens": per_million(input_tok_s),
        "usd_per_million_requests": per_million(requests_s),
        "utilization_note": "busy-GPU throughput at this cell's concurrency; idle time outside the cell is excluded",
    }


def goodput_fields(traces, duration) -> dict:
    fields = {}
    for profile, targets in GOODPUT_PROFILES.items():
        passed = 0
        considered = 0
        for trace in traces:
            ttft_target, tpot_target = targets.get(trace.kind, targets["short"])
            tpot = tpot_ms(trace)
            considered += 1
            if tpot is not None and ttft_ms(trace) <= ttft_target and tpot <= tpot_target:
                passed += 1
        fields[f"goodput_{profile}_n"] = passed
        fields[f"goodput_{profile}_attainment"] = passed / considered if considered else None
        fields[f"goodput_{profile}_req_s"] = passed / duration if duration else None
    return fields


def median_repeats(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return median(values) if values else None


def mcnemar_exact(n_bf16_only: int, n_other_only: int) -> float:
    """Two-sided exact McNemar p-value on discordant pairs."""
    n = n_bf16_only + n_other_only
    if n == 0:
        return 1.0
    k = min(n_bf16_only, n_other_only)
    # 2 * Binomial CDF, capped at 1.
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * cdf)


def paired_delta_ci(bf16_correct: list[bool], other_correct: list[bool], z: float = 1.96):
    if len(bf16_correct) != len(other_correct) or not bf16_correct:
        raise ValueError("paired scores must be aligned and non-empty")
    n = len(bf16_correct)
    deltas = [int(other) - int(base) for base, other in zip(bf16_correct, other_correct)]
    mean = sum(deltas) / n
    var = sum((delta - mean) ** 2 for delta in deltas) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    n_bf16_only = sum(base and not other for base, other in zip(bf16_correct, other_correct))
    n_other_only = sum(other and not base for base, other in zip(bf16_correct, other_correct))
    return {
        "n": n,
        "bf16_acc": sum(bf16_correct) / n,
        "other_acc": sum(other_correct) / n,
        "delta": mean,
        "delta_ci95": (mean - z * se, mean + z * se),
        "mcnemar_p": mcnemar_exact(n_bf16_only, n_other_only),
        "n_bf16_only": n_bf16_only,
        "n_other_only": n_other_only,
    }


def spend_usd(hours: float, hourly: float) -> float:
    return hours * hourly
