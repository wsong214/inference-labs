"""Drift summaries on tiny_model."""

from __future__ import annotations

import json

import torch

from calibx.config import TINY
from calibx.drift import model_reader, state_drift, stats_drift, weight_drift
from calibx.methods import fit_block
from calibx.model import make_batches, tiny_model
from calibx.stats import collect_block
from calibx.types import GROUPS, CalibState, Example


def _cfg(kind: str):
    return next(m for m in TINY.methods if m.kind == kind)


def _examples(n=6, length=24, seed=0):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        ids = tuple(int(x) for x in torch.randint(1, 96, (length,), generator=gen))
        out.append(Example(id=f"e{i}", domain="math", ids=ids, n_prompt=1))
    return out


def _collect(model, gram=False, sample_tokens=0):
    examples = _examples()
    batches = make_batches(examples, 256, model.device)
    hidden = [model.embed(b) for b in batches]
    stats = []
    for i in range(model.n_blocks):
        st, hidden = collect_block(
            model, i, hidden, batches, sample_tokens=sample_tokens, gram=gram, seed=0)
        stats.append(st)
    return stats


def _fit_state(cfg, model, stats, source="t"):
    blocks = [fit_block(cfg, model, i, stats[i]) for i in range(model.n_blocks)]
    return CalibState(cfg.name, source, 0, blocks)


def _assert_json(d):
    json.dumps(d)
    assert "per_block" in d
    assert isinstance(d["per_block"], list)


def test_weight_drift_identity_and_perturbed():
    src = tiny_model(drift=0.0, seed=0, n_blocks=2)
    same = tiny_model(drift=0.0, seed=0, n_blocks=2)
    drifted = tiny_model(drift=0.3, seed=0, n_blocks=2)
    ident = weight_drift(model_reader(src), same, bits=4, group=16)
    _assert_json(ident)
    assert ident["rel_l2"] == 0.0
    assert ident["frac_unchanged"] == 1.0
    assert ident["frac_code_changed"] == 0.0
    assert len(ident["per_block"]) == 2
    moved = weight_drift(model_reader(src), drifted, bits=4, group=16)
    _assert_json(moved)
    assert moved["rel_l2"] > 0.0
    assert moved["frac_unchanged"] < 1.0
    assert moved["frac_code_changed"] > 0.0
    assert "mlp.up_proj" in moved["per_proj"]
    assert set(moved["per_block"][0]["per_proj"]) == {n for names in GROUPS.values() for n in names}


def test_stats_drift_identity_and_shift():
    a_model = tiny_model(drift=0.0, seed=0, n_blocks=2)
    b_model = tiny_model(drift=0.3, seed=0, n_blocks=2)
    sa = _collect(a_model)
    sb_same = _collect(tiny_model(drift=0.0, seed=0, n_blocks=2))
    sb = _collect(b_model)
    ident = stats_drift(sa, sb_same)
    _assert_json(ident)
    assert ident["median_mean_abs"] == 0.0
    assert ident["median_max_abs"] == 0.0
    assert ident["median_overlap"] == 1.0
    shifted = stats_drift(sa, sb)
    _assert_json(shifted)
    assert shifted["median_mean_abs"] > 0.0
    assert "qkv" in shifted["per_group"]
    assert shifted["p90_mean_abs"] >= shifted["median_mean_abs"]


def test_state_drift_awq_w8a8_gptq():
    base = tiny_model(drift=0.0, seed=0, n_blocks=2)
    other = tiny_model(drift=0.3, seed=0, n_blocks=2)
    stats_a_awq = _collect(base, sample_tokens=256)
    stats_b_awq = _collect(other, sample_tokens=256)
    stats_a = _collect(base, gram=True)
    stats_b = _collect(other, gram=True)

    awq = _cfg("awq")
    da = state_drift(awq, _fit_state(awq, base, stats_a_awq), _fit_state(awq, base, stats_a_awq, "t2"))
    _assert_json(da)
    assert da["frac_alpha_changed"] == 0.0
    assert da["mean_abs_alpha_diff"] == 0.0
    assert da["regret"] >= 0.0
    db = state_drift(awq, _fit_state(awq, base, stats_a_awq), _fit_state(awq, other, stats_b_awq, "far"))
    _assert_json(db)
    assert db["median_abs_log_scale_ratio"] >= 0.0

    w8 = _cfg("w8a8")
    wa = _fit_state(w8, base, stats_a)
    wb = _fit_state(w8, other, stats_b, "far")
    ident = state_drift(w8, wa, wa)
    _assert_json(ident)
    assert ident["median_abs_log_scale_ratio"] == 0.0
    assert ident["median_abs_log_act_max_ratio"] == 0.0
    moved = state_drift(w8, wa, wb)
    _assert_json(moved)
    assert "mean_log_act_max_ratio" in moved
    assert moved["max_abs_log_act_max_ratio"] >= moved["median_abs_log_act_max_ratio"]

    gptq = _cfg("gptq")
    ga = _fit_state(gptq, base, stats_a)
    gb = _fit_state(gptq, other, stats_b, "far")
    gident = state_drift(gptq, ga, ga)
    _assert_json(gident)
    assert gident["median_rel_gram"] == 0.0
    gmoved = state_drift(gptq, ga, gb)
    _assert_json(gmoved)
    assert gmoved["median_rel_gram"] > 0.0
