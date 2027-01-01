"""Microbenchmarks and correctness sweeps for Kernel A, Kernel B, and baselines."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .baselines import compile_callable, kernel_a_then_sdpa, pytorch_dequant, pytorch_dequant_sdpa
from .metrics import compare_outputs
from .quantize import quantize_labcache
from .reference import decode_attention_fp32, dequantize_kv_fp32
from .shapes import (
    AUTOTUNE_LENGTHS,
    BENCH_LENGTHS,
    CORRECTNESS_LENGTHS,
    QWEN_05B,
    QWEN_7B_LIKE,
    SHORT_GRAPH_LENGTHS,
)
from .timing import (
    cuda_event_median_ms,
    flush_l2,
    kernel_traffic_bytes_decode,
    kernel_traffic_bytes_dequant,
    make_l2_flush_buffer,
    measure_copy_bandwidth_gbs,
    triton_do_bench_ms,
)


def _make_problem(shape, seq, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    query = torch.randn(shape["hq"], shape["dim"], device=device, dtype=torch.float16, generator=generator)
    key = torch.randn(shape["hkv"], seq, shape["dim"], device=device, dtype=torch.float16, generator=generator)
    value = torch.randn(shape["hkv"], seq, shape["dim"], device=device, dtype=torch.float16, generator=generator)
    k_q, k_s = quantize_labcache(key)
    v_q, v_s = quantize_labcache(value)
    return query, key, value, k_q, k_s, v_q, v_s


def correctness_kernel_a(device="cuda") -> list[dict]:
    from .triton_kernels import dequant_int8

    rows = []
    for seq in CORRECTNESS_LENGTHS:
        key = torch.randn(QWEN_05B["hkv"], seq, QWEN_05B["dim"], device=device, dtype=torch.float16)
        q, scales = quantize_labcache(key)
        got = dequant_int8(q, scales)
        ref = dequantize_kv_fp32(q, scales)
        stats = compare_outputs(got, ref)
        torch.testing.assert_close(got, ref.to(torch.float16), atol=2e-2, rtol=2e-2)
        rows.append({"kernel": "A", "seq": seq, **stats})
    return rows


def correctness_kernel_b(device="cuda", num_splits=1) -> list[dict]:
    from .triton_kernels import decode_attention_int8

    rows = []
    shape = QWEN_05B
    for seq in CORRECTNESS_LENGTHS:
        query, _, value, k_q, k_s, v_q, v_s = _make_problem(shape, seq, device, seed=seq)
        got = decode_attention_int8(query, k_q, k_s, v_q, v_s, shape["gqa_group"], num_splits=num_splits)
        ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, shape["gqa_group"])
        stats = compare_outputs(got, ref)
        torch.testing.assert_close(got, ref.to(torch.float16), atol=2e-2, rtol=2e-2)
        rows.append({"kernel": "B", "seq": seq, "num_splits": num_splits, **stats})
    # All-zero V
    query = torch.randn(shape["hq"], shape["dim"], device=device, dtype=torch.float16)
    key = torch.randn(shape["hkv"], 8, shape["dim"], device=device, dtype=torch.float16)
    value = torch.zeros(shape["hkv"], 8, shape["dim"], device=device, dtype=torch.float16)
    k_q, k_s = quantize_labcache(key)
    v_q, v_s = quantize_labcache(value)
    got = decode_attention_int8(query, k_q, k_s, v_q, v_s, shape["gqa_group"])
    ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, shape["gqa_group"])
    torch.testing.assert_close(got, ref.to(torch.float16), atol=2e-2, rtol=2e-2)
    rows.append({"kernel": "B", "seq": 8, "case": "all_zero_v", **compare_outputs(got, ref)})
    return rows


def quantization_error_row(device="cuda", seq=1024) -> dict:
    from .triton_kernels import decode_attention_int8

    shape = QWEN_05B
    query, key, value, k_q, k_s, v_q, v_s = _make_problem(shape, seq, device, seed=7)
    kernel = decode_attention_int8(query, k_q, k_s, v_q, v_s, shape["gqa_group"])
    int8_ref = decode_attention_fp32(query, k_q, k_s, v_q, v_s, shape["gqa_group"])
    # Original FP16 KV attention, still float32 math.
    from .reference import _expand_gqa
    import math
    key_e = _expand_gqa(key.float(), shape["gqa_group"])
    value_e = _expand_gqa(value.float(), shape["gqa_group"])
    scores = torch.matmul(key_e, query.float().unsqueeze(-1)).squeeze(-1) / math.sqrt(shape["dim"])
    fp16_ref = torch.matmul(torch.softmax(scores, dim=-1).unsqueeze(-2), value_e).squeeze(-2)
    return {
        "seq": seq,
        "kernel_vs_int8_fp32": compare_outputs(kernel, int8_ref),
        "int8_vs_fp16_kv": compare_outputs(int8_ref, fp16_ref),
    }


def _time_fn(fn, flush_buf, cold: bool):
    def wrapped():
        if cold:
            flush_l2(flush_buf)
        fn()

    bench = triton_do_bench_ms(wrapped)
    events = cuda_event_median_ms(wrapped)
    return {"do_bench": bench, "cuda_events": events}


def _gbs(bytes_moved, median_ms, copy_gbs):
    kernel_gbs = bytes_moved / (median_ms * 1e-3) / 1e9
    return {
        "bytes": bytes_moved,
        "kernel_gbs": kernel_gbs,
        "pct_copy_bandwidth": 100.0 * kernel_gbs / copy_gbs if copy_gbs else None,
    }


def run_microbenchmarks(copy_gbs: float, out_dir: Path) -> dict:
    from .cuda_dequant import dequant_int8_cuda
    from .triton_kernels import decode_attention_int8, dequant_int8

    flush_buf = make_l2_flush_buffer()
    compiled_dequant_sdpa = compile_callable(pytorch_dequant_sdpa)
    # Warm compile on a representative shape before timing.
    warm = _make_problem(QWEN_05B, 64, "cuda", 0)
    for _ in range(3):
        compiled_dequant_sdpa(warm[0], warm[3], warm[4], warm[5], warm[6], QWEN_05B["gqa_group"])
    torch.cuda.synchronize()

    results = {"kernel_a": [], "kernel_b": [], "baselines": [], "cuda_dequant": [], "graph": [], "wide": []}

    for seq in AUTOTUNE_LENGTHS:
        problem = _make_problem(QWEN_05B, seq, "cuda", seq)
        dequant_int8(problem[3], problem[4])
        decode_attention_int8(problem[0], problem[3], problem[4], problem[5], problem[6], 7)
    torch.cuda.synchronize()

    for seq in BENCH_LENGTHS:
        query, _, _, k_q, k_s, v_q, v_s = _make_problem(QWEN_05B, seq, "cuda", 1000 + seq)
        a_bytes = 2 * kernel_traffic_bytes_dequant(QWEN_05B["hkv"], seq, QWEN_05B["dim"])
        b_bytes = kernel_traffic_bytes_decode(QWEN_05B["hkv"], QWEN_05B["hq"], seq, QWEN_05B["dim"])

        def run_a():
            dequant_int8(k_q, k_s)
            dequant_int8(v_q, v_s)

        def run_b():
            decode_attention_int8(query, k_q, k_s, v_q, v_s, 7)

        def run_base():
            pytorch_dequant_sdpa(query, k_q, k_s, v_q, v_s, 7)

        def run_a_sdpa():
            kernel_a_then_sdpa(query, k_q, k_s, v_q, v_s, 7, dequant_int8)

        def run_compile():
            compiled_dequant_sdpa(query, k_q, k_s, v_q, v_s, 7)

        def run_cuda():
            dequant_int8_cuda(k_q, k_s)
            dequant_int8_cuda(v_q, v_s)

        for cold in (True, False):
            tag = "cold" if cold else "hot"
            a_t = _time_fn(run_a, flush_buf, cold)
            b_t = _time_fn(run_b, flush_buf, cold)
            base_t = _time_fn(run_base, flush_buf, cold)
            a_sdpa_t = _time_fn(run_a_sdpa, flush_buf, cold)
            comp_t = _time_fn(run_compile, flush_buf, cold)
            cuda_t = _time_fn(run_cuda, flush_buf, cold)
            results["kernel_a"].append({
                "seq": seq, "cache": tag, **a_t,
                **_gbs(a_bytes, a_t["do_bench"]["median_ms"], copy_gbs),
            })
            results["kernel_b"].append({
                "seq": seq, "cache": tag, **b_t,
                **_gbs(b_bytes, b_t["do_bench"]["median_ms"], copy_gbs),
            })
            results["baselines"].append({
                "seq": seq, "cache": tag,
                "pytorch_dequant_sdpa": base_t,
                "kernel_a_sdpa": a_sdpa_t,
                "compile_dequant_sdpa": comp_t,
            })
            results["cuda_dequant"].append({
                "seq": seq, "cache": tag, **cuda_t,
                **_gbs(a_bytes, cuda_t["do_bench"]["median_ms"], copy_gbs),
            })

        # Split-KV probe at long S.
        if seq >= 2048:
            for splits in (4, 8):
                def run_split(splits=splits):
                    decode_attention_int8(query, k_q, k_s, v_q, v_s, 7, num_splits=splits)
                split_t = _time_fn(run_split, flush_buf, True)
                results["kernel_b"].append({
                    "seq": seq, "cache": "cold", "num_splits": splits, **split_t,
                    **_gbs(b_bytes, split_t["do_bench"]["median_ms"], copy_gbs),
                })

    for seq in SHORT_GRAPH_LENGTHS:
        query, _, _, k_q, k_s, v_q, v_s = _make_problem(QWEN_05B, seq, "cuda", 50 + seq)
        static_out = torch.empty_like(query)

        def run_b():
            static_out.copy_(decode_attention_int8(query, k_q, k_s, v_q, v_s, 7))

        eager = cuda_event_median_ms(run_b)
        graph_ms = None
        graph_error = None
        try:
            run_b()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_b()
            graph_ms = cuda_event_median_ms(graph.replay)
        except Exception as exc:
            graph_error = str(exc)
        results["graph"].append({
            "seq": seq, "eager": eager, "graph_median_ms": None if graph_ms is None else graph_ms["median_ms"],
            "graph_error": graph_error,
        })

    query, _, _, k_q, k_s, v_q, v_s = _make_problem(QWEN_7B_LIKE, 4096, "cuda", 9)
    b_bytes = kernel_traffic_bytes_decode(QWEN_7B_LIKE["hkv"], QWEN_7B_LIKE["hq"], 4096, QWEN_7B_LIKE["dim"])
    def run_wide():
        decode_attention_int8(query, k_q, k_s, v_q, v_s, QWEN_7B_LIKE["gqa_group"])
    wide_t = _time_fn(run_wide, flush_buf, True)
    results["wide"].append({
        "shape": QWEN_7B_LIKE, "seq": 4096, "cache": "cold", **wide_t,
        **_gbs(b_bytes, wide_t["do_bench"]["median_ms"], copy_gbs),
    })

    from .triton_kernels import autotune_cache_sizes

    results["autotune"] = autotune_cache_sizes()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "microbench.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
