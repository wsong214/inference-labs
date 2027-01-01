"""Simulated quantizers. All return dequantized float32 tensors."""

from __future__ import annotations

import torch

FP8_MAX = 448.0
EPS = 1e-8


def int_params(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit an asymmetric integer grid including zero along the last dimension.

    The unsigned grid clamps the zero point to ``[0, qmax]``, so a group whose
    values exclude zero cannot be reconstructed unless the range is expanded to
    include zero. Groups that already straddle zero are unchanged.
    """
    qmax = 2**bits - 1
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    lo = torch.minimum(lo, torch.zeros_like(lo))
    hi = torch.maximum(hi, torch.zeros_like(hi))
    scale = (hi - lo).clamp(min=1e-5) / qmax
    zero = (-torch.round(lo / scale)).clamp(0, qmax)
    return scale, zero


def quant_int_group(w: torch.Tensor, bits: int = 4, group: int = 128) -> torch.Tensor:
    w = w.float()
    if w.shape[-1] % group:
        raise ValueError(f"width {w.shape[-1]} not divisible by group {group}")
    g = w.reshape(-1, group)
    scale, zero = int_params(g, bits)
    q = (torch.round(g / scale) + zero).clamp(0, 2**bits - 1)
    return ((q - zero) * scale).reshape(w.shape)


def _round(x: torch.Tensor, amax: torch.Tensor, fmt: str) -> torch.Tensor:
    amax = amax.clamp(min=EPS)
    if fmt == "int8":
        s = amax / 127.0
        return torch.round(x / s).clamp(-127, 127) * s
    if fmt == "fp8":
        s = amax / FP8_MAX
        y = (x / s).clamp(-FP8_MAX, FP8_MAX)
        return y.to(torch.float8_e4m3fn).float() * s
    raise ValueError(fmt)


def quant8_weight(w: torch.Tensor, fmt: str, granularity: str = "channel") -> torch.Tensor:
    w = w.float()
    amax = w.abs().amax(1, keepdim=True) if granularity == "channel" else w.abs().amax()
    return _round(w, amax, fmt)


def quant8_act(x: torch.Tensor, fmt: str, amax: torch.Tensor | None = None) -> torch.Tensor:
    """Static per-tensor when amax is given, otherwise dynamic per-token."""
    x = x.float()
    if amax is None:
        amax = x.abs().amax(-1, keepdim=True)
    return _round(x, amax, fmt)
