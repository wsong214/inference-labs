"""Triton Kernel A (INT8 dequant) and Kernel B (INT8 decode attention)."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU environments may omit Triton
    triton = None
    tl = None


def _require_triton():
    if triton is None:
        raise RuntimeError("Triton is required for the GPU kernels")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the GPU kernels")


def _as_2d_scales(scales: torch.Tensor) -> torch.Tensor:
    if scales.ndim == 3 and scales.shape[-1] == 1:
        return scales.squeeze(-1)
    return scales


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_ROWS": 1}, num_warps=2),
            triton.Config({"BLOCK_ROWS": 1}, num_warps=4),
            triton.Config({"BLOCK_ROWS": 1}, num_warps=8),
            triton.Config({"BLOCK_ROWS": 4}, num_warps=2),
            triton.Config({"BLOCK_ROWS": 4}, num_warps=4),
            triton.Config({"BLOCK_ROWS": 4}, num_warps=8),
        ],
        key=["n_rows", "D"],
    )
    @triton.jit
    def _dequant_kernel(
        q_ptr, s_ptr, o_ptr,
        n_rows, D,
        stride_qr, stride_qd,
        stride_sr,
        stride_or, stride_od,
        BLOCK_D: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
    ):
        row0 = tl.program_id(0) * BLOCK_ROWS
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        for row_off in range(BLOCK_ROWS):
            row = row0 + row_off
            valid = row < n_rows
            q = tl.load(
                q_ptr + row * stride_qr + offs_d * stride_qd,
                mask=valid & mask_d, other=0,
            ).to(tl.float32)
            scale = tl.load(s_ptr + row * stride_sr, mask=valid, other=0.0).to(tl.float32)
            out = (q * scale).to(tl.float16)
            tl.store(
                o_ptr + row * stride_or + offs_d * stride_od,
                out, mask=valid & mask_d,
            )

    # Plan cap: at most 8 configs per kernel. Kernel B uses 8.
    KERNEL_B_CONFIGS = [
        triton.Config({"BLOCK_S": 32}, num_warps=4),
        triton.Config({"BLOCK_S": 32}, num_warps=8),
        triton.Config({"BLOCK_S": 64}, num_warps=2),
        triton.Config({"BLOCK_S": 64}, num_warps=4),
        triton.Config({"BLOCK_S": 64}, num_warps=8),
        triton.Config({"BLOCK_S": 128}, num_warps=2),
        triton.Config({"BLOCK_S": 128}, num_warps=4),
        triton.Config({"BLOCK_S": 128}, num_warps=8),
    ]
    if len(KERNEL_B_CONFIGS) > 8:
        raise RuntimeError("Kernel B autotune exceeds the 8-config cap")

    @triton.autotune(
        configs=KERNEL_B_CONFIGS,
        key=["S", "D"],
    )
    @triton.jit
    def _decode_kernel(
        q_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, o_ptr,
        S, D, GQA_GROUP: tl.constexpr,
        stride_qh, stride_qd,
        stride_kh, stride_ks, stride_kd,
        stride_ksh, stride_kss,
        stride_vh, stride_vs, stride_vd,
        stride_vsh, stride_vss,
        stride_oh, stride_od,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        STORE_STATS: tl.constexpr,
        m_ptr, l_ptr,
    ):
        head = tl.program_id(0)
        split = tl.program_id(1)
        kv_head = head // GQA_GROUP
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        q = tl.load(q_ptr + head * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)
        sm_scale = 1.0 / tl.sqrt(D * 1.0)

        split_len = tl.cdiv(S, NUM_SPLITS)
        start_s = split * split_len
        end_s = tl.minimum(S, start_s + split_len)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for tile in range(start_s, end_s, BLOCK_S):
            offs_s = tile + tl.arange(0, BLOCK_S)
            mask_s = offs_s < end_s
            k = tl.load(
                k_ptr + kv_head * stride_kh + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                mask=mask_s[:, None] & mask_d[None, :], other=0,
            ).to(tl.float32)
            ks = tl.load(
                ks_ptr + kv_head * stride_ksh + offs_s * stride_kss,
                mask=mask_s, other=0.0,
            ).to(tl.float32)
            k = k * ks[:, None]
            scores = tl.sum(k * q[None, :], axis=1) * sm_scale
            scores = tl.where(mask_s, scores, -float("inf"))
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha
            v = tl.load(
                v_ptr + kv_head * stride_vh + offs_s[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                mask=mask_s[:, None] & mask_d[None, :], other=0,
            ).to(tl.float32)
            vs = tl.load(
                vs_ptr + kv_head * stride_vsh + offs_s * stride_vss,
                mask=mask_s, other=0.0,
            ).to(tl.float32)
            v = v * vs[:, None]
            acc = acc + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        if STORE_STATS:
            tl.store(m_ptr + split * tl.num_programs(0) + head, m_i)
            tl.store(l_ptr + split * tl.num_programs(0) + head, l_i)
            tl.store(
                o_ptr + (split * tl.num_programs(0) + head) * stride_oh + offs_d * stride_od,
                acc, mask=mask_d,
            )
        else:
            out = acc / l_i
            tl.store(o_ptr + head * stride_oh + offs_d * stride_od, out.to(tl.float16), mask=mask_d)

    @triton.jit
    def _merge_kernel(
        acc_ptr, m_ptr, l_ptr, o_ptr,
        HQ, D, NUM_SPLITS: tl.constexpr,
        stride_as, stride_ah, stride_ad,
        stride_oh, stride_od,
        BLOCK_D: tl.constexpr,
    ):
        head = tl.program_id(0)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for split in range(NUM_SPLITS):
            m_s = tl.load(m_ptr + split * HQ + head)
            l_s = tl.load(l_ptr + split * HQ + head)
            acc_s = tl.load(
                acc_ptr + split * stride_as + head * stride_ah + offs_d * stride_ad,
                mask=mask_d, other=0.0,
            )
            # Empty splits keep l_s = 0 and m_s = -inf. Skip them so the merge
            # does not divide by zero when S < NUM_SPLITS.
            nonempty = l_s > 0
            m_new = tl.maximum(m_i, m_s)
            acc = tl.where(
                nonempty,
                acc * tl.exp(m_i - m_new) + acc_s * tl.exp(m_s - m_new),
                acc,
            )
            l_i = tl.where(
                nonempty,
                l_i * tl.exp(m_i - m_new) + l_s * tl.exp(m_s - m_new),
                l_i,
            )
            m_i = tl.where(nonempty, m_new, m_i)
        out = acc / l_i
        tl.store(o_ptr + head * stride_oh + offs_d * stride_od, out.to(tl.float16), mask=mask_d)


def dequant_int8(quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Kernel A. quantized [H, S, D] int8, scales [H, S] or [H, S, 1] fp16."""
    _require_triton()
    quantized = quantized.contiguous()
    scales = _as_2d_scales(scales).contiguous()
    heads, seq, dim = quantized.shape
    out = torch.empty(heads, seq, dim, device=quantized.device, dtype=torch.float16)
    rows = quantized.view(heads * seq, dim)
    scale_rows = scales.view(heads * seq)
    out_rows = out.view(heads * seq, dim)
    n_rows = rows.shape[0]
    block_d = triton.next_power_of_2(dim)
    grid = lambda meta: (triton.cdiv(n_rows, meta["BLOCK_ROWS"]),)
    _dequant_kernel[grid](
        rows, scale_rows, out_rows,
        n_rows, dim,
        rows.stride(0), rows.stride(1),
        scale_rows.stride(0),
        out_rows.stride(0), out_rows.stride(1),
        BLOCK_D=block_d,
    )
    return out


def decode_attention_int8(
    query, key_q, key_scales, value_q, value_scales, gqa_group: int, num_splits: int = 1,
):
    """Kernel B. query [Hq, D] fp16; KV INT8 [Hkv, S, D]; scales FP16."""
    _require_triton()
    query = query.contiguous()
    key_q = key_q.contiguous()
    value_q = value_q.contiguous()
    key_scales = _as_2d_scales(key_scales).contiguous()
    value_scales = _as_2d_scales(value_scales).contiguous()
    hq, dim = query.shape
    seq = key_q.shape[1]
    block_d = triton.next_power_of_2(dim)
    if num_splits == 1:
        out = torch.empty(hq, dim, device=query.device, dtype=torch.float16)
        dummy = torch.empty(1, device=query.device, dtype=torch.float32)
        _decode_kernel[(hq, 1)](
            query, key_q, key_scales, value_q, value_scales, out,
            seq, dim, gqa_group,
            query.stride(0), query.stride(1),
            key_q.stride(0), key_q.stride(1), key_q.stride(2),
            key_scales.stride(0), key_scales.stride(1),
            value_q.stride(0), value_q.stride(1), value_q.stride(2),
            value_scales.stride(0), value_scales.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_D=block_d, NUM_SPLITS=1, STORE_STATS=False,
            m_ptr=dummy, l_ptr=dummy,
        )
        return out

    acc = torch.empty(num_splits, hq, dim, device=query.device, dtype=torch.float32)
    running_max = torch.empty(num_splits, hq, device=query.device, dtype=torch.float32)
    running_sum = torch.empty(num_splits, hq, device=query.device, dtype=torch.float32)
    _decode_kernel[(hq, num_splits)](
        query, key_q, key_scales, value_q, value_scales, acc,
        seq, dim, gqa_group,
        query.stride(0), query.stride(1),
        key_q.stride(0), key_q.stride(1), key_q.stride(2),
        key_scales.stride(0), key_scales.stride(1),
        value_q.stride(0), value_q.stride(1), value_q.stride(2),
        value_scales.stride(0), value_scales.stride(1),
        acc.stride(1), acc.stride(2),
        BLOCK_D=block_d, NUM_SPLITS=num_splits, STORE_STATS=True,
        m_ptr=running_max, l_ptr=running_sum,
    )
    out = torch.empty(hq, dim, device=query.device, dtype=torch.float16)
    _merge_kernel[(hq,)](
        acc, running_max, running_sum, out,
        hq, dim, num_splits,
        acc.stride(0), acc.stride(1), acc.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_D=block_d,
    )
    return out


def _summarize_autotune(kernel, n_configs: int) -> dict:
    cache = getattr(kernel, "cache", {}) or {}
    winners = []
    for key, config in cache.items():
        winners.append({
            "key": list(key) if isinstance(key, tuple) else key,
            "kwargs": dict(getattr(config, "kwargs", {}) or {}),
            "num_warps": getattr(config, "num_warps", None),
            "num_stages": getattr(config, "num_stages", None),
        })
    return {"n_configs": n_configs, "winners": winners}


def autotune_cache_sizes():
    if triton is None:
        return {}
    kernel_a_configs = getattr(_dequant_kernel, "configs", None) or []
    kernel_b_configs = getattr(_decode_kernel, "configs", None) or KERNEL_B_CONFIGS
    return {
        "kernel_a": _summarize_autotune(_dequant_kernel, len(kernel_a_configs)),
        "kernel_b": _summarize_autotune(_decode_kernel, len(kernel_b_configs)),
    }
