"""Non-sequential GPTQ (Frantar et al.) with lazy block Hessian updates."""

from __future__ import annotations

import torch

from .config import MethodConfig
from .model import BlockPatch, Model
from .quant import int_params
from .types import GROUPS, GroupStats

BLOCKSIZE = 128
_DAMP_TRIES = 5


def fit_block(cfg: MethodConfig, model: Model, i: int, stats: dict[str, GroupStats]) -> dict[str, dict[str, torch.Tensor]]:
    """Store each group's unquantized activation gram on CPU."""
    del cfg, model, i
    out = {}
    for g in GROUPS:
        gram = stats[g].gram
        if gram is None:
            raise ValueError(f"GPTQ fit requires gram statistics for group {g}")
        out[g] = {"gram": gram.detach().to(dtype=torch.float32, device="cpu").contiguous()}
    return out


def build_patch(cfg: MethodConfig, model: Model, i: int, block_state: dict[str, dict[str, torch.Tensor]],
                quantize: bool = True) -> BlockPatch:
    """Quantize every linear in the block. Weights stay in original coordinates."""
    weights = {}
    for g in GROUPS:
        hinv = None
        dead = None
        if quantize:
            gram = block_state[g]["gram"].to(device=model.device, dtype=torch.float32)
            hinv, dead = _inverse_hessian(gram, cfg.damp)
        for n, w in model.group_weights(i, g).items():
            if not quantize:
                weights[n] = w.detach().clone()
                continue
            q = _gptq_quantize(w.detach().float(), hinv, dead, cfg.bits, cfg.group_size)
            weights[n] = q.to(dtype=model.dtype)
    return BlockPatch(weights, {})


def _inverse_hessian(gram: torch.Tensor, damp: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Dead-column fix, diagonal damping, and upper-triangular Cholesky of H^{-1}."""
    h = gram.float().clone()
    dead = torch.diag(h) == 0
    h[dead, dead] = 1
    diag_mean = torch.mean(torch.diag(h)).clamp(min=1e-8)
    idx = torch.arange(h.shape[0], device=h.device)
    last_err = None
    scale = float(damp)
    for _ in range(_DAMP_TRIES):
        hd = h.clone()
        hd[idx, idx] += scale * diag_mean
        try:
            chol = torch.linalg.cholesky(hd)
            hinv = torch.cholesky_inverse(chol)
            hinv = torch.linalg.cholesky(hinv, upper=True)
            return hinv, dead
        except (torch.linalg.LinAlgError, RuntimeError) as err:
            last_err = err
            scale *= 10.0
    raise RuntimeError(f"GPTQ Cholesky failed after increasing damping {_DAMP_TRIES} times") from last_err


def _gptq_quantize(w: torch.Tensor, hinv: torch.Tensor, dead: torch.Tensor, bits: int, group_size: int,
                   blocksize: int = BLOCKSIZE) -> torch.Tensor:
    """Column-wise GPTQ. Group scales come from the current weights at each group start."""
    w = w.clone()
    w[:, dead] = 0
    rows, cols = w.shape
    if group_size <= 0 or cols % group_size:
        raise ValueError(f"width {cols} not divisible by group {group_size}")
    if blocksize % group_size:
        raise ValueError("blocksize must be a multiple of group size")
    qmax = 2**bits - 1
    q = torch.zeros_like(w)
    scale = zero = None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hinv1 = hinv[i1:i2, i1:i2]
        for j in range(count):
            col = i1 + j
            if col % group_size == 0:
                g = w1[:, j:j + group_size]
                scale, zero = int_params(g, bits)
            wij = w1[:, j]
            d = hinv1[j, j]
            codes = (torch.round(wij.unsqueeze(1) / scale) + zero).clamp(0, qmax)
            qij = ((codes - zero) * scale).squeeze(1)
            q1[:, j] = qij
            err = (wij - qij) / d
            w1[:, j:] -= err.unsqueeze(1) * hinv1[j, j:]
            err1[:, j] = err
        q[:, i1:i2] = q1
        w[:, i1:i2] = q1
        if i2 < cols:
            w[:, i2:] -= err1 @ hinv[i1:i2, i2:]
    del rows
    return q
