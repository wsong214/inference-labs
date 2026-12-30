import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from client import Request, Trace
from metrics import cell_metrics, cost_fields, mcnemar_exact, paired_delta_ci, quantile, tpot_ms
from pins import ENFORCE_EAGER, PRECISIONS, SEED
from quality import (
    gsm8k_flexible,
    gsm8k_gold,
    gsm8k_strict,
    load_eval_items,
    mmlu_letter,
    mmlu_prompt,
)
from server import fp8_backend_status, parse_kv_log, vllm_command
from workloads import (
    hashed_tail,
    mixed_open_loop,
    prefix_requests,
    rag_requests,
    request_count,
    shared_prefix,
    short_requests,
)


POOL = list(range(100, 400))
ROOT = Path(__file__).resolve().parents[1]


def test_measured_servers_keep_cuda_graphs():
    assert ENFORCE_EAGER is False
    cmd = vllm_command("vllm", 8000, "bf16", False)
    assert "--enforce-eager" not in cmd
    assert "--no-enable-prefix-caching" in cmd
    assert "--gpu-memory-utilization" in cmd
    assert cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.9"
    assert cmd[cmd.index("--max-model-len") + 1] == "8192"
    on = vllm_command("vllm", 8000, "fp8", True)
    assert "--enable-prefix-caching" in on
    awq = vllm_command("vllm", 8000, "awq", False)
    assert "--quantization" in awq and "awq" in awq


def test_pinned_revisions():
    assert PRECISIONS["bf16"]["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
    assert PRECISIONS["fp8"]["revision"] == "ac476eaa998e2828f703e2be7d2a36f4cdfa2d4a"
    assert PRECISIONS["awq"]["revision"] == "b25037543e9394b818fdfca67ab2a00ecc7dd641"


def test_short_and_rag_lengths():
    short = short_requests(4, SEED, POOL)
    rag = rag_requests(4, SEED, POOL)
    assert all(len(req.prompt) == 128 and req.output_tokens == 128 for req in short)
    assert all(len(req.prompt) == 2000 and req.output_tokens == 256 for req in rag)
    assert short_requests(4, SEED, POOL) == short


def test_shared_prefix_tails_are_unique_and_hashed():
    requests = prefix_requests(16, SEED, POOL)
    prefix = shared_prefix(POOL, SEED)
    tails = [tuple(req.prompt[2000:]) for req in requests]
    assert all(req.prompt[:2000] == prefix for req in requests)
    assert all(len(req.prompt) == 2128 and req.output_tokens == 128 for req in requests)
    assert len(set(tails)) == 16
    assert hashed_tail(POOL, 0, SEED) != hashed_tail(POOL, 1, SEED)


def test_mixed_open_loop_is_ninety_ten():
    requests = mixed_open_loop(150, 4.0, SEED, POOL)
    assert len(requests) == 150
    assert sum(req.kind == "rag" for req in requests) == 15
    assert requests[0].offset_s == 0
    assert all(later.offset_s >= earlier.offset_s for earlier, later in zip(requests, requests[1:]))
    with pytest.raises(ValueError):
        mixed_open_loop(8, 1.0, SEED, POOL)


def test_request_counts():
    assert request_count(1) == 32
    assert request_count(8) == 64
    assert request_count(32) == 96


def _trace(index, kind, output, start=0.0):
    events = [(start + 0.05 + 0.04 * i, 1) for i in range(output)]
    return Trace(
        request_id=index,
        kind=kind,
        scheduled_s=start,
        sent_s=start,
        done_s=events[-1][0],
        token_events=events,
        prompt_tokens=128 if kind == "short" else 2000,
        output_tokens=output,
    )


def test_cell_metrics_and_cost():
    traces = [_trace(i, "short", 128) for i in range(4)]
    metrics = cell_metrics(0.0, traces, [1000, 2000], 4)
    assert metrics["status"] == "measured"
    assert metrics["ok"] == 4
    assert metrics["tpot_p50_ms"] == pytest.approx(40.0)
    assert metrics["usd_per_million_output_tokens"] > 0
    incomplete = cell_metrics(0.0, traces[:3], [1000], 4)
    assert incomplete["status"] == "incomplete"
    costs = cost_fields(100.0, 200.0, 2.0, hourly=1.19)
    assert costs["usd_per_million_output_tokens"] == pytest.approx(1.19 / (100 * 3600) * 1_000_000)


def test_quantile_and_tpot():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    trace = _trace(0, "short", 3)
    assert tpot_ms(trace) == pytest.approx(40.0)


def test_kv_log_and_fp8_backend():
    log = """
    INFO GPU KV cache size: 79,872 tokens
    INFO Maximum concurrency for 8,192 tokens per request: 9.75x
    INFO Maximum concurrency for 256 tokens per request: 312.00x
    """
    parsed = parse_kv_log(log)
    assert parsed["kv_cache_tokens"] == 79872
    assert parsed["max_concurrency_256"] == 312.0
    assert parsed["max_concurrency_8192"] == 9.75
    ok = fp8_backend_status("Using CompressedTensorsW8A8Fp8 for fp8 cutlass")
    assert ok["ok"] is True
    bad = fp8_backend_status("Falling back to Marlin fp8 weight-only kernel")
    assert bad["marlin_fallback"] is True
    assert bad["ok"] is False


def test_quality_extractors_and_frozen_items():
    assert gsm8k_gold("Janet has 3.\n#### 18") == "18"
    assert gsm8k_strict("work\n#### 1,024") == "1024"
    assert gsm8k_flexible("the answer is 42") == "42"
    assert mmlu_letter("The answer is B.") == "B"
    items = load_eval_items(ROOT / "eval")
    assert len(items["gsm8k"]) == 500
    assert len(items["mmlu"]) == 1000
    subjects = {row["subject"] for row in items["mmlu"]}
    assert len(subjects) == 57
    prompt = mmlu_prompt(items["mmlu"][0])
    assert "A." in prompt and "D." in prompt
    manifest = json.loads((ROOT / "eval" / "eval_manifest.json").read_text())
    assert manifest["seed"] == 2026
    assert manifest["gsm8k"]["n"] == 500


def test_mcnemar_and_paired_ci():
    assert mcnemar_exact(0, 0) == 1.0
    p = mcnemar_exact(0, 10)
    assert 0 < p < 0.01
    bf16 = [True] * 80 + [False] * 20
    other = [True] * 78 + [False] * 22
    stats = paired_delta_ci(bf16, other)
    assert stats["n"] == 100
    assert stats["delta"] == pytest.approx(-0.02)
    lo, hi = stats["delta_ci95"]
    assert lo < stats["delta"] < hi


def test_analyze_refuses_unmeasured(tmp_path):
    from analyze import main as analyze_main
    import sys

    run = tmp_path / "run"
    run.mkdir()
    (run / "results.csv").write_text("status\nnot yet measured\n")
    sys.argv = ["analyze.py", "--run", str(run)]
    with pytest.raises(SystemExit):
        analyze_main()
