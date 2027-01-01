"""Fit calibration state and turn it into quantized blocks.

Every method is fitted on unquantized activations, so blocks are independent and
a hybrid of two states equals what a selective refit of those blocks would give.
"""

from __future__ import annotations

import torch

from .config import MethodConfig
from .model import BlockPatch, Model
from .quant import quant8_act, quant8_weight, quant_int_group
from .types import GROUPS, CalibState, GroupStats

BlockState = dict[str, dict[str, torch.Tensor]]


def needs(methods) -> dict:
    """What stats collection must gather to fit these methods."""
    return {"sample_tokens": max([m.search_tokens for m in methods if m.kind == "awq"], default=0),
            "gram": any(m.kind == "gptq" for m in methods)}


# ---------- AWQ ----------

def awq_scale(mean_abs: torch.Tensor, alpha: float) -> torch.Tensor:
    s = mean_abs.float().pow(alpha).clamp(min=1e-4)
    return s / (s.max() * s.min()).sqrt()


def _awq_groups(cfg: MethodConfig) -> tuple[str, ...]:
    return tuple(g for g in GROUPS if g != "o" or cfg.scale_o_proj)


def _fit_awq(cfg, model, i, stats) -> BlockState:
    out = {}
    grid = [k / cfg.n_grid for k in range(cfg.n_grid)]
    for g in _awq_groups(cfg):
        st = stats[g]
        x = st.sample[: cfg.search_tokens].to(model.device).float()
        ws = [w.float() for w in model.group_weights(i, g).values()]
        mean_abs = st.mean_abs.to(model.device)
        curve = []
        for a in grid:
            s = awq_scale(mean_abs, a)
            err = 0.0
            for w in ws:
                d = quant_int_group(w * s, cfg.bits, cfg.group_size) / s - w
                err += float((x @ d.T).pow(2).sum())
            curve.append(err / x.shape[0])
        k = min(range(len(grid)), key=curve.__getitem__)
        out[g] = {"scale": awq_scale(st.mean_abs, grid[k]), "alpha": torch.tensor(grid[k]),
                  "curve": torch.tensor(curve)}
    return out


def _patch_awq(cfg, model, i, state, quantize) -> BlockPatch:
    weights = {}
    for g in GROUPS:
        for n, w in model.group_weights(i, g).items():
            w = w.float()
            s = state[g]["scale"].to(w.device) if state and g in state else torch.ones(w.shape[1], device=w.device)
            ws = w * s
            weights[n] = ((quant_int_group(ws, cfg.bits, cfg.group_size) if quantize else ws) / s).to(model.dtype)
    return BlockPatch(weights, {})


# ---------- W8A8 ----------

def smooth_scale(max_abs: torch.Tensor, ws: list[torch.Tensor], alpha: float) -> torch.Tensor:
    wmax = torch.stack([w.float().abs().amax(0).cpu() for w in ws]).amax(0).clamp(min=1e-5)
    return (max_abs.float().clamp(min=1e-5).pow(alpha) / wmax.pow(1 - alpha)).clamp(min=1e-5)


def act_range(cfg: MethodConfig, st: GroupStats, s: torch.Tensor) -> torch.Tensor:
    """Static activation range in smoothed coordinates. Exact from channel maxima."""
    if cfg.observer == "max":
        return (st.max_abs / s).max()
    if cfg.observer == "mean_seq_max":
        return (st.seq_max / s).amax(1).mean()
    raise ValueError(cfg.observer)


def _fit_w8a8(cfg, model, i, stats) -> BlockState:
    out = {}
    for g in GROUPS:
        st = stats[g]
        if cfg.smooth_alpha is not None and g in cfg.smooth_groups:
            s = smooth_scale(st.max_abs, list(model.group_weights(i, g).values()), cfg.smooth_alpha)
        else:
            s = torch.ones_like(st.max_abs)
        out[g] = {"scale": s, "act_max": act_range(cfg, st, s)}
    return out


def refresh_ranges(cfg: MethodConfig, state: CalibState, stats: list[dict[str, GroupStats]], source: str) -> CalibState:
    """Keep the smoothing scales of `state` and refit only activation ranges."""
    blocks = [{g: {"scale": v["scale"], "act_max": act_range(cfg, stats[i][g], v["scale"])}
               for g, v in b.items()} for i, b in enumerate(state.blocks)]
    return CalibState(state.method, f"{state.source}|ranges:{source}", state.fit, blocks)


def unsmoothed(cfg: MethodConfig, stats: list[dict[str, GroupStats]], source: str, fit: int) -> CalibState:
    """Static ranges with smoothing switched off: the reference for what smoothing buys."""
    blocks = [{g: {"scale": (s := torch.ones_like(st.max_abs)), "act_max": act_range(cfg, st, s)}
               for g, st in b.items()} for b in stats]
    return CalibState(cfg.name, f"nosmooth:{source}", fit, blocks)


def has_gain_reference(cfg: MethodConfig) -> bool:
    """Whether a same-format reference exists that measures what the fitted transform buys."""
    return cfg.kind in ("awq", "gptq") or cfg.smooth_alpha is not None


def _act_fn(s, fmt, amax, quantize):
    def fn(x):
        y = x.float() / s
        return (quant8_act(y, fmt, amax) if quantize else y) * s
    return fn


def _patch_w8a8(cfg, model, i, state, quantize) -> BlockPatch:
    weights, act = {}, {}
    for g in GROUPS:
        gw = model.group_weights(i, g)
        c = next(iter(gw.values())).shape[1]
        s = state[g]["scale"].to(model.device) if state else torch.ones(c, device=model.device)
        amax = state[g]["act_max"].to(model.device) if state else None
        for n, w in gw.items():
            ws = w.float() * s
            weights[n] = ((quant8_weight(ws, cfg.fmt, cfg.weight_granularity) if quantize else ws) / s).to(model.dtype)
        act[g] = _act_fn(s, cfg.fmt, amax, quantize)
    return BlockPatch(weights, act)


# ---------- dispatch ----------

@torch.no_grad()
def fit_block(cfg: MethodConfig, model: Model, i: int, stats: dict[str, GroupStats]) -> BlockState:
    if cfg.kind == "awq":
        return _fit_awq(cfg, model, i, stats)
    if cfg.kind == "w8a8":
        return _fit_w8a8(cfg, model, i, stats)
    if cfg.kind == "gptq":
        from . import gptq
        return gptq.fit_block(cfg, model, i, stats)
    raise ValueError(cfg.kind)


@torch.no_grad()
def build_patch(cfg: MethodConfig, model: Model, i: int, state: CalibState | None, quantize: bool = True) -> BlockPatch:
    """state=None gives the calibration-free reference: plain rounding for awq/gptq,
    unsmoothed dynamic per-token activations for w8a8."""
    if state is not None and (state.method != cfg.name or len(state.blocks) != model.n_blocks):
        raise ValueError(f"state {state.method} does not fit {cfg.name}")
    b = None if state is None else state.blocks[i]
    if cfg.kind == "awq":
        return _patch_awq(cfg, model, i, b, quantize)
    if cfg.kind == "w8a8":
        return _patch_w8a8(cfg, model, i, b, quantize)
    if cfg.kind == "gptq":
        if b is None:
            return _patch_awq(cfg, model, i, None, quantize)
        from . import gptq
        return gptq.build_patch(cfg, model, i, b, quantize)
    raise ValueError(cfg.kind)


def corrupt(cfg: MethodConfig, state: CalibState, seed: int = 0) -> CalibState:
    """Deliberately wrong state, used to prove the harness can see bad calibration."""
    gen = torch.Generator().manual_seed(seed)
    blocks = []
    for b in state.blocks:
        nb = {}
        for g, v in b.items():
            v = dict(v)
            if "scale" in v:
                v["scale"] = v["scale"][torch.randperm(len(v["scale"]), generator=gen)]
            if "act_max" in v:
                v["act_max"] = v["act_max"] * 0.25
            if "gram" in v:
                p = torch.randperm(len(v["gram"]), generator=gen)
                v["gram"] = v["gram"][p][:, p]
            nb[g] = v
        blocks.append(nb)
    return CalibState(state.method, f"corrupt:{state.source}", state.fit, blocks)
