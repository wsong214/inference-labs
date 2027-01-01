"""PyTorch dequant+SDPA baselines, including a post-warmup torch.compile path."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .quantize import dequantize_int8


def pytorch_dequant(quantized, scales):
    scale = scales if scales.ndim == quantized.ndim else scales.unsqueeze(-1)
    return quantized.to(torch.float16) * scale.to(torch.float16)


def pytorch_dequant_sdpa(query, key_q, key_scales, value_q, value_scales, gqa_group: int):
    key = pytorch_dequant(key_q, key_scales).repeat_interleave(gqa_group, dim=0)
    value = pytorch_dequant(value_q, value_scales).repeat_interleave(gqa_group, dim=0)
    q = query[None, :, None, :]
    k = key[None]
    v = value[None]
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    return out[0, :, 0, :]


def kernel_a_then_sdpa(query, key_q, key_scales, value_q, value_scales, gqa_group: int, dequant_fn):
    key = dequant_fn(key_q, key_scales).repeat_interleave(gqa_group, dim=0)
    value = dequant_fn(value_q, value_scales).repeat_interleave(gqa_group, dim=0)
    q = query[None, :, None, :]
    out = F.scaled_dot_product_attention(q, key[None], value[None], dropout_p=0.0, is_causal=False)
    return out[0, :, 0, :]


def compile_callable(fn):
    compiled = torch.compile(fn, fullgraph=False)
    return compiled


def fp32_dequant_sdpa(query, key_q, key_scales, value_q, value_scales, gqa_group: int):
    key = dequantize_int8(key_q, key_scales).repeat_interleave(gqa_group, dim=0)
    value = dequantize_int8(value_q, value_scales).repeat_interleave(gqa_group, dim=0)
    scale = 1.0 / math.sqrt(query.shape[-1])
    q = query.float()[None, :, None, :]
    out = F.scaled_dot_product_attention(q, key[None], value[None], dropout_p=0.0, is_causal=False, scale=scale)
    return out[0, :, 0, :]
