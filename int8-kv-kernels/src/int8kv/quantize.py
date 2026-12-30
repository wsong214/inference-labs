"""LabCache-compatible INT8 quantization: one FP16 scale per head vector."""

from __future__ import annotations

import torch

SCALE_FLOOR = 2**-24


def quantize_labcache(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    work = values.float()
    scales = (work.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(SCALE_FLOOR)
    scales = scales.to(torch.float16)
    quantized = (work / scales.float()).round().clamp_(-127, 127).to(torch.int8)
    return quantized, scales


def dequantize_int8(quantized: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    scale = scales.float()
    if scale.shape[-1] != 1:
        scale = scale.unsqueeze(-1)
    return quantized.float() * scale
