"""Float32 references that isolate kernel error from INT8 quantization error."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .quantize import dequantize_int8


def dequantize_kv_fp32(quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return dequantize_int8(quantized, scales)


def _expand_gqa(kv: torch.Tensor, group: int) -> torch.Tensor:
    return kv.repeat_interleave(group, dim=0)


def decode_attention_fp32(query, key_q, key_scales, value_q, value_scales, gqa_group: int):
    """Online-softmax-equivalent decode attention in float32."""
    key = _expand_gqa(dequantize_kv_fp32(key_q, key_scales), gqa_group)
    value = _expand_gqa(dequantize_kv_fp32(value_q, value_scales), gqa_group)
    scale = 1.0 / math.sqrt(query.shape[-1])
    scores = torch.matmul(key, query.float().unsqueeze(-1)).squeeze(-1) * scale
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights.unsqueeze(-2), value).squeeze(-2)


def dequant_then_sdpa_fp32(query, key_q, key_scales, value_q, value_scales, gqa_group: int):
    key = _expand_gqa(dequantize_kv_fp32(key_q, key_scales), gqa_group)
    value = _expand_gqa(dequantize_kv_fp32(value_q, value_scales), gqa_group)
    q = query.float()[None, :, None, :]
    k = key[None]
    v = value[None]
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    return out[0, :, 0, :]
