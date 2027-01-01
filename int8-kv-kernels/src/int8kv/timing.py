"""Copy bandwidth, L2 flush, CUDA events, and Triton do_bench helpers."""

from __future__ import annotations

import torch

L2_FLUSH_BYTES = 96 * 1024 * 1024
COPY_BYTES = 256 * 1024 * 1024


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def make_l2_flush_buffer(device="cuda"):
    numel = L2_FLUSH_BYTES // 4
    return torch.empty(numel, device=device, dtype=torch.float32).fill_(1.0)


def flush_l2(buf: torch.Tensor) -> torch.Tensor:
    # Read flush: avoid a dirty write-back into the timed kernel.
    return buf.sum()


def measure_copy_bandwidth_gbs(nbytes: int = COPY_BYTES, warmup: int = 10, repeats: int = 30) -> dict:
    src = torch.empty(nbytes, device="cuda", dtype=torch.uint8)
    dst = torch.empty_like(src)
    for _ in range(warmup):
        dst.copy_(src)
    synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times_ms = []
    for _ in range(repeats):
        start.record()
        dst.copy_(src)
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    # Count read + write traffic.
    gbs = (2 * nbytes) / (median_ms * 1e-3) / 1e9
    return {
        "bytes": nbytes,
        "median_ms": median_ms,
        "copy_gbs": gbs,
        "repeats": repeats,
    }


def cuda_event_median_ms(fn, warmup: int = 10, repeats: int = 30) -> dict:
    for _ in range(warmup):
        fn()
    synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return {
        "median_ms": times[len(times) // 2],
        "p20_ms": times[max(0, int(0.2 * (len(times) - 1)))],
        "p80_ms": times[min(len(times) - 1, int(0.8 * (len(times) - 1)))],
        "min_ms": times[0],
        "max_ms": times[-1],
    }


def triton_do_bench_ms(fn) -> dict:
    import triton

    median, p20, p80 = triton.testing.do_bench(
        fn, quantiles=[0.2, 0.5, 0.8], return_mode="median"
    )
    # Older/newer Triton APIs differ: do_bench with quantiles may return a tuple
    # or a single median depending on return_mode. Normalize here.
    if isinstance(median, (tuple, list)):
        p20, median, p80 = median
    return {"median_ms": float(median), "p20_ms": float(p20), "p80_ms": float(p80)}


def kernel_traffic_bytes_dequant(hkv: int, seq: int, dim: int) -> int:
    # INT8 read + FP16 scale read + FP16 write, K and V separately when called twice.
    return hkv * seq * (dim * 1 + 2 + dim * 2)


def kernel_traffic_bytes_decode(hkv: int, hq: int, seq: int, dim: int) -> int:
    # Q read, INT8 K/V read, FP16 scales, FP16 output. No FP16 KV write.
    q_bytes = hq * dim * 2
    kv_bytes = 2 * hkv * seq * (dim + 2)
    o_bytes = hq * dim * 2
    return q_bytes + kv_bytes + o_bytes
