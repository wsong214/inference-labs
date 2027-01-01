"""JSON-serializable drift summaries for weights, activation stats, and fitted state."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import torch

from .config import MethodConfig
from .model import Model
from .quant import int_params
from .types import GROUPS, CalibState, GroupStats

EPS = 1e-12
GetTensor = Callable[[str], torch.Tensor]


def model_reader(model: Model) -> GetTensor:
    """Getter over a live model's parameters, for tests."""

    def get_src(name: str) -> torch.Tensor:
        return model.hf.get_parameter(name).detach()

    return get_src


def safetensors_reader(repo: str, revision: str) -> GetTensor:
    """Lazy getter backed by safetensors shards from a Hub snapshot."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path(snapshot_download(
        repo,
        revision=revision,
        allow_patterns=["*.safetensors", "*.json"],
    ))
    index_path = root / "model.safetensors.index.json"
    weight_map: dict[str, str] = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        shards = sorted(root.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no safetensors shards in {root}")
        for shard in shards:
            with safe_open(str(shard), framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    weight_map[key] = shard.name

    handles: dict[str, object] = {}

    def get_src(name: str) -> torch.Tensor:
        shard = weight_map[name]
        fh = handles.get(shard)
        if fh is None:
            fh = safe_open(str(root / shard), framework="pt", device="cpu")
            handles[shard] = fh
        return fh.get_tensor(name)

    return get_src


def weight_drift(get_src: GetTensor, model: Model, bits: int = 4, group: int = 128) -> dict:
    """Compare block linears of `model` against a streaming source checkpoint."""
    tot_diff2 = 0.0
    tot_src2 = 0.0
    n_same = 0
    n_elem = 0
    n_code_diff = 0
    n_code = 0
    per_proj: dict[str, dict[str, float]] = {}
    per_block = []

    for i in range(model.n_blocks):
        b_diff2 = b_src2 = 0.0
        b_same = b_elem = b_code_diff = b_code = 0
        b_proj: dict[str, dict[str, float]] = {}
        for names in GROUPS.values():
            for n in names:
                src = get_src(f"model.layers.{i}.{n}.weight").detach().to(model.device).float()
                tgt = model.layers[i].get_submodule(n).weight.detach().float()
                diff2 = float((tgt - src).pow(2).sum())
                src2 = float(src.pow(2).sum())
                same = int((tgt == src).sum())
                elem = src.numel()
                code_diff, code_n = _code_changes(src, tgt, bits, group)
                _accum_proj(per_proj, n, diff2, src2, same, elem, code_diff, code_n)
                _accum_proj(b_proj, n, diff2, src2, same, elem, code_diff, code_n)
                b_diff2 += diff2
                b_src2 += src2
                b_same += same
                b_elem += elem
                b_code_diff += code_diff
                b_code += code_n
                del src, tgt
        tot_diff2 += b_diff2
        tot_src2 += b_src2
        n_same += b_same
        n_elem += b_elem
        n_code_diff += b_code_diff
        n_code += b_code
        per_block.append({
            "block": i,
            "rel_l2": _rel_l2(b_diff2, b_src2),
            "frac_unchanged": b_same / b_elem,
            "frac_code_changed": b_code_diff / b_code,
            "per_proj": {k: _finish_proj(v) for k, v in b_proj.items()},
        })

    return {
        "probe_bits": bits,
        "probe_group_size": group,
        "rel_l2": _rel_l2(tot_diff2, tot_src2),
        "frac_unchanged": n_same / n_elem,
        "frac_code_changed": n_code_diff / n_code,
        "per_proj": {k: _finish_proj(v) for k, v in per_proj.items()},
        "per_block": per_block,
    }


def stats_drift(a: list[dict[str, GroupStats]], b: list[dict[str, GroupStats]]) -> dict:
    """Activation-stat drift between two lists of per-block GroupStats."""
    if len(a) != len(b):
        raise ValueError("stats lists must cover the same blocks")
    mean_vals, max_vals, overlaps = [], [], []
    by_type: dict[str, dict[str, list[float]]] = {g: {"mean": [], "max": [], "overlap": []} for g in GROUPS}
    per_block = []
    for i, (sa, sb) in enumerate(zip(a, b)):
        groups = {}
        for g in GROUPS:
            mean_d = _median_abs_log_ratio(sb[g].mean_abs, sa[g].mean_abs)
            max_d = _median_abs_log_ratio(sb[g].max_abs, sa[g].max_abs)
            ov = _topk_overlap(sa[g].mean_abs, sb[g].mean_abs)
            groups[g] = {"mean_abs": mean_d, "max_abs": max_d, "overlap": ov}
            mean_vals.append(mean_d)
            max_vals.append(max_d)
            overlaps.append(ov)
            by_type[g]["mean"].append(mean_d)
            by_type[g]["max"].append(max_d)
            by_type[g]["overlap"].append(ov)
        per_block.append({"block": i, "groups": groups})
    return {
        "median_mean_abs": _median(mean_vals),
        "p90_mean_abs": _p90(mean_vals),
        "median_max_abs": _median(max_vals),
        "p90_max_abs": _p90(max_vals),
        "median_overlap": _median(overlaps),
        "p90_overlap": _p90(overlaps),
        "per_group": {
            g: {
                "median_mean_abs": _median(v["mean"]),
                "p90_mean_abs": _p90(v["mean"]),
                "median_max_abs": _median(v["max"]),
                "p90_max_abs": _p90(v["max"]),
                "median_overlap": _median(v["overlap"]),
            }
            for g, v in by_type.items()
        },
        "per_block": per_block,
    }


def state_drift(cfg: MethodConfig, a: CalibState, b: CalibState) -> dict:
    """Fitted-state drift. Fields depend on cfg.kind."""
    if len(a.blocks) != len(b.blocks):
        raise ValueError("states must cover the same blocks")
    if cfg.kind == "awq":
        return _state_drift_awq(a, b)
    if cfg.kind == "w8a8":
        return _state_drift_w8a8(a, b)
    if cfg.kind == "gptq":
        return _state_drift_gptq(a, b)
    raise ValueError(cfg.kind)


def _state_drift_awq(a: CalibState, b: CalibState) -> dict:
    changed = 0
    n = 0
    alpha_abs = []
    scale_logs = []
    regrets = []
    per_block = []
    for i, (ba, bb) in enumerate(zip(a.blocks, b.blocks)):
        groups = {}
        for g in ba:
            if g not in bb or "alpha" not in ba[g]:
                continue
            alpha_a = float(ba[g]["alpha"])
            alpha_b = float(bb[g]["alpha"])
            d_alpha = abs(alpha_a - alpha_b)
            scale_log = _median_abs_log_ratio(bb[g]["scale"], ba[g]["scale"])
            regret = _awq_regret(ba[g], bb[g])
            groups[g] = {
                "alpha_changed": float(d_alpha > 0),
                "abs_alpha_diff": d_alpha,
                "median_abs_log_scale_ratio": scale_log,
                "regret": regret,
            }
            changed += int(d_alpha > 0)
            n += 1
            alpha_abs.append(d_alpha)
            scale_logs.append(scale_log)
            regrets.append(regret)
        per_block.append({"block": i, "groups": groups})
    return {
        "frac_alpha_changed": changed / n if n else 0.0,
        "mean_abs_alpha_diff": _mean(alpha_abs),
        "median_abs_log_scale_ratio": _median(scale_logs),
        "regret": _mean(regrets),
        "per_block": per_block,
    }


def _state_drift_w8a8(a: CalibState, b: CalibState) -> dict:
    scale_logs = []
    act_abs = []
    act_signed = []
    per_block = []
    for i, (ba, bb) in enumerate(zip(a.blocks, b.blocks)):
        groups = {}
        for g in ba:
            if g not in bb:
                continue
            scale_log = _median_abs_log_ratio(bb[g]["scale"], ba[g]["scale"])
            la = math.log(max(float(ba[g]["act_max"]), EPS))
            lb = math.log(max(float(bb[g]["act_max"]), EPS))
            signed = lb - la
            groups[g] = {
                "median_abs_log_scale_ratio": scale_log,
                "abs_log_act_max_ratio": abs(signed),
                "log_act_max_ratio": signed,
            }
            scale_logs.append(scale_log)
            act_abs.append(abs(signed))
            act_signed.append(signed)
        per_block.append({"block": i, "groups": groups})
    return {
        "median_abs_log_scale_ratio": _median(scale_logs),
        "median_abs_log_act_max_ratio": _median(act_abs),
        "max_abs_log_act_max_ratio": max(act_abs) if act_abs else 0.0,
        "mean_log_act_max_ratio": _mean(act_signed),
        "per_block": per_block,
    }


def _state_drift_gptq(a: CalibState, b: CalibState) -> dict:
    diffs = []
    per_block = []
    for i, (ba, bb) in enumerate(zip(a.blocks, b.blocks)):
        groups = {}
        for g in ba:
            if g not in bb or "gram" not in ba[g]:
                continue
            ga = ba[g]["gram"].float()
            gb = bb[g]["gram"].float()
            rel = float((gb - ga).norm() / ga.norm().clamp(min=EPS))
            groups[g] = {"rel_gram": rel}
            diffs.append(rel)
        per_block.append({"block": i, "groups": groups})
    return {
        "median_rel_gram": _median(diffs),
        "mean_rel_gram": _mean(diffs),
        "max_rel_gram": max(diffs) if diffs else 0.0,
        "per_block": per_block,
    }


def _awq_regret(sa: dict[str, torch.Tensor], sb: dict[str, torch.Tensor]) -> float:
    curve = sb["curve"].float().flatten()
    n_grid = int(curve.numel())
    k = int(round(float(sa["alpha"]) * n_grid))
    k = min(max(k, 0), n_grid - 1)
    best = float(curve.min())
    at_a = float(curve[k])
    return (at_a - best) / max(best, EPS)


def _code_changes(src: torch.Tensor, tgt: torch.Tensor, bits: int, group: int) -> tuple[int, int]:
    if src.shape[-1] % group:
        raise ValueError(f"width {src.shape[-1]} not divisible by group {group}")
    qmax = 2**bits - 1
    gs = src.reshape(-1, group)
    gt = tgt.reshape(-1, group)
    scale, zero = int_params(gs, bits)
    code_s = (torch.round(gs / scale) + zero).clamp(0, qmax)
    code_t = (torch.round(gt / scale) + zero).clamp(0, qmax)
    return int((code_s != code_t).sum()), int(code_s.numel())


def _accum_proj(store, name, diff2, src2, same, elem, code_diff, code_n) -> None:
    slot = store.setdefault(name, {"diff2": 0.0, "src2": 0.0, "same": 0, "elem": 0, "code_diff": 0, "code": 0})
    slot["diff2"] += diff2
    slot["src2"] += src2
    slot["same"] += same
    slot["elem"] += elem
    slot["code_diff"] += code_diff
    slot["code"] += code_n


def _finish_proj(slot: dict) -> dict:
    return {
        "rel_l2": _rel_l2(slot["diff2"], slot["src2"]),
        "frac_unchanged": slot["same"] / slot["elem"],
        "frac_code_changed": slot["code_diff"] / slot["code"],
    }


def _rel_l2(diff2: float, src2: float) -> float:
    return math.sqrt(diff2) / math.sqrt(max(src2, EPS))


def _median_abs_log_ratio(num: torch.Tensor, den: torch.Tensor) -> float:
    ratio = (num.float().clamp(min=EPS) / den.float().clamp(min=EPS)).log().abs()
    return float(ratio.median())


def _topk_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    c = int(a.numel())
    k = max(1, math.ceil(0.01 * c))
    ia = set(torch.topk(a.float(), k).indices.tolist())
    ib = set(torch.topk(b.float(), k).indices.tolist())
    return len(ia & ib) / k


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return float(torch.tensor(xs, dtype=torch.float64).median())


def _mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return float(sum(xs) / len(xs))


def _p90(xs: list[float]) -> float:
    if not xs:
        return 0.0
    t = torch.tensor(xs, dtype=torch.float64)
    return float(torch.quantile(t, 0.9))
