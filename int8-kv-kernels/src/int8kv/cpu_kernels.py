"""PyTorch clones of Kernel A, Kernel B, and the split-KV merge.

These run on CPU so correctness can be checked without a GPU. The Triton
kernels implement the same math.
"""

from __future__ import annotations

import math

import torch

from .quantize import dequantize_int8


def dequant_int8_rows(quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return dequantize_int8(quantized, scales).to(torch.float16)


def decode_attention_online(
    query,
    key_q,
    key_scales,
    value_q,
    value_scales,
    gqa_group: int,
    block_s: int = 64,
    return_stats: bool = False,
):
    hq, dim = query.shape
    seq = key_q.shape[1]
    out = torch.empty(hq, dim, dtype=torch.float16)
    stats = []
    scale = 1.0 / math.sqrt(dim)
    q = query.float()
    k_scale = key_scales.float()
    v_scale = value_scales.float()
    if k_scale.ndim == 3:
        k_scale = k_scale.squeeze(-1)
        v_scale = v_scale.squeeze(-1)
    for head in range(hq):
        kv_head = head // gqa_group
        running_max = torch.tensor(float("-inf"))
        running_sum = torch.tensor(0.0)
        acc = torch.zeros(dim, dtype=torch.float32)
        qh = q[head]
        for start in range(0, seq, block_s):
            end = min(seq, start + block_s)
            key = key_q[kv_head, start:end].float() * k_scale[kv_head, start:end, None]
            value = value_q[kv_head, start:end].float() * v_scale[kv_head, start:end, None]
            scores = (key * qh).sum(dim=-1) * scale
            tile_max = scores.max()
            new_max = torch.maximum(running_max, tile_max)
            alpha = torch.exp(running_max - new_max)
            weights = torch.exp(scores - new_max)
            running_sum = running_sum * alpha + weights.sum()
            acc = acc * alpha + (weights[:, None] * value).sum(dim=0)
            running_max = new_max
        if return_stats:
            stats.append((acc, running_max, running_sum))
        elif seq == 0:
            out[head] = 0
        else:
            out[head] = (acc / running_sum).to(torch.float16)
    if return_stats:
        acc = torch.stack([item[0] for item in stats])
        running_max = torch.stack([item[1] for item in stats])
        running_sum = torch.stack([item[2] for item in stats])
        return acc, running_max, running_sum
    return out


def merge_split_kv(partials) -> torch.Tensor:
    """Merge split-KV partial (acc, max, sum) triples in FP32.

    Empty splits have running_sum 0. Skip them so S < num_splits cannot divide by zero.
    """
    nonempty = [part for part in partials if torch.any(part[2] > 0)]
    if not nonempty:
        raise ValueError("split-KV merge needs at least one nonempty split")
    acc = nonempty[0][0].clone()
    running_max = nonempty[0][1].clone()
    running_sum = nonempty[0][2].clone()
    for part_acc, part_max, part_sum in nonempty[1:]:
        new_max = torch.maximum(running_max, part_max)
        acc = acc * torch.exp(running_max - new_max)[:, None] + part_acc * torch.exp(part_max - new_max)[:, None]
        running_sum = running_sum * torch.exp(running_max - new_max) + part_sum * torch.exp(part_max - new_max)
        running_max = new_max
    return (acc / running_sum[:, None]).to(torch.float16)
