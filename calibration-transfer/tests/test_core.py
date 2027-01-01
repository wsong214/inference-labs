"""Core tests: config, quantizers, block walking, stats, and calibration state."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from calibx.config import TINY, from_dict
from calibx.methods import (
    act_range,
    build_patch,
    corrupt,
    fit_block,
    refresh_ranges,
)
from calibx.model import make_batches, tiny_model
from calibx.quant import (
    FP8_MAX,
    int_params,
    quant8_act,
    quant8_weight,
    quant_int_group,
)
from calibx.stats import collect_block
from calibx.types import GROUPS, CalibState, Example


def _examples(specs=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    specs = specs or [("e0", 12, 3), ("e1", 20, 4), ("e2", 16, 3), ("e3", 9, 2)]
    out = []
    for eid, length, n_prompt in specs:
        ids = tuple(int(x) for x in torch.randint(1, 96, (length,), generator=g))
        out.append(Example(eid, "math", ids, n_prompt))
    return out


def _awq():
    return next(m for m in TINY.methods if m.kind == "awq")


def _w8a8():
    return next(m for m in TINY.methods if m.kind == "w8a8" and m.fmt == "int8")


def _walk(model, batches):
    hs = [model.embed(b) for b in batches]
    for i in range(model.n_blocks):
        hs = [model.run_block(i, h, b) for h, b in zip(hs, batches)]
    return hs


def _fit_state(model, examples, cfg, sample_tokens=0, gram=False):
    batches = make_batches(examples, 256, model.device)
    hidden = [model.embed(b) for b in batches]
    blocks = []
    stats = []
    for i in range(model.n_blocks):
        st, hidden = collect_block(
            model, i, hidden, batches, sample_tokens=sample_tokens, gram=gram, seed=0)
        stats.append(st)
        blocks.append(fit_block(cfg, model, i, st))
    return CalibState(cfg.name, "t", 0, blocks), stats, batches


def _snapshot(model):
    return {n: p.detach().clone() for n, p in model.hf.named_parameters()}


def test_config_round_trip_and_fingerprint():
    restored = from_dict(TINY.to_dict())
    assert restored == TINY
    assert restored.fingerprint() == TINY.fingerprint()
    assert len(TINY.fingerprint()) == 16
    assert TINY.fingerprint() == TINY.fingerprint()
    changed = replace(TINY, seed=TINY.seed + 1)
    assert changed.fingerprint() != TINY.fingerprint()
    assert from_dict(changed.to_dict()) == changed


def test_quant_int_group_levels_and_error_bounds():
    torch.manual_seed(0)
    bits, group = 4, 16
    w = torch.randn(5, 32)
    q = quant_int_group(w, bits=bits, group=group)
    assert q.shape == w.shape
    g = w.reshape(-1, group)
    qg = q.reshape(-1, group)
    scale, _ = int_params(g, bits)
    qmax = 2**bits - 1
    for row, qr, sc in zip(g, qg, scale.squeeze(-1)):
        assert torch.unique(qr).numel() <= qmax + 1
        err = (qr - row).abs().max()
        assert float(err) <= float(sc) * 0.5 + 1e-5
    with pytest.raises(ValueError, match="not divisible"):
        quant_int_group(torch.randn(2, 30), bits=4, group=16)


def test_quant_int_group_reconstructs_onesided_and_constant_groups():
    bits, group = 4, 16
    qmax = 2**bits - 1
    pos = torch.rand(3, group) + 1.0
    neg = -torch.rand(3, group) - 1.0
    const = torch.full((2, group), 1.25)
    for w in (pos, neg, const):
        q = quant_int_group(w, bits=bits, group=group)
        scale, zero = int_params(w, bits)
        assert torch.all((zero >= 0) & (zero <= qmax))
        err = (q - w).abs().max()
        assert float(err) <= float(scale.max()) * 0.5 + 1e-5
    assert torch.allclose(quant_int_group(const, bits=bits, group=group), const, atol=1e-5)
    # Groups that already contain zero keep the tight AWQ min/max range.
    mixed = torch.randn(4, group)
    mixed[:, 0] = -1.0
    mixed[:, 1] = 1.0
    lo, hi = mixed.amin(-1, keepdim=True), mixed.amax(-1, keepdim=True)
    scale, _ = int_params(mixed, bits)
    expect = (hi - lo).clamp(min=1e-5) / qmax
    assert torch.allclose(scale, expect)


def test_quant_fp8_saturation_without_nan():
    x = torch.tensor([[1000.0, -800.0, 1.0, 0.0]])
    amax = torch.tensor(2.0)
    y = quant8_act(x, "fp8", amax=amax)
    assert torch.isfinite(y).all()
    scale = amax / FP8_MAX
    sat = FP8_MAX * scale
    assert float(y[0, 0]) == pytest.approx(float(sat), rel=1e-5, abs=1e-5)
    assert float(y[0, 1]) == pytest.approx(-float(sat), rel=1e-5, abs=1e-5)
    # Unclamped conversion of the same scaled values is NaN in e4m3.
    raw = (x / scale).to(torch.float8_e4m3fn)
    assert torch.isnan(raw.float()).any()
    big = torch.tensor([[1e6, -1e6, 3.0]])
    y_dyn = quant8_act(big, "fp8")
    assert torch.isfinite(y_dyn).all()
    w = torch.tensor([[1e5, -2e5, 0.5, -0.25]])
    qw = quant8_weight(w, "fp8", granularity="tensor")
    assert torch.isfinite(qw).all()


def test_quant_int8_weight_and_act():
    torch.manual_seed(1)
    w = torch.randn(4, 8) * 3
    q = quant8_weight(w, "int8", granularity="channel")
    assert q.shape == w.shape
    assert torch.isfinite(q).all()
    amax = w.abs().amax(1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    err = (q - w).abs()
    assert torch.all(err <= scale * 0.5 + 1e-5)
    codes = torch.round(q / scale)
    assert torch.all(codes.abs() <= 127)
    x = torch.randn(3, 8) * 2
    y = quant8_act(x, "int8")
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    tok_scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0
    assert torch.all((y - x).abs() <= tok_scale * 0.5 + 1e-5)


def test_block_walking_equals_hf_forward():
    model = tiny_model(n_blocks=2)
    examples = _examples()
    batches = make_batches(examples, 256, model.device)
    hs = _walk(model, batches)
    for batch, h in zip(batches, hs):
        for row, idx in enumerate(batch.index):
            length = int(batch.lengths[row])
            ids = torch.tensor([examples[idx].ids], device=model.device)
            walked = model.logits(h[row : row + 1, :length])[0]
            ref = model.hf(input_ids=ids, use_cache=False).logits[0].float()
            assert torch.allclose(walked, ref, atol=1e-5, rtol=1e-5)
            last = model.hf.model(input_ids=ids, use_cache=False).last_hidden_state[0]
            normed = model.hf.model.norm(h[row, :length])
            assert torch.allclose(normed, last, atol=1e-5, rtol=1e-5)


def test_right_padding_does_not_leak():
    model = tiny_model(n_blocks=2)
    examples = _examples([("short", 9, 2), ("long", 20, 4)])
    packed = make_batches(examples, 256, model.device)
    assert len(packed) == 1
    assert packed[0].ids.shape[0] == 2
    assert int(packed[0].lengths.min()) < int(packed[0].lengths.max())
    hp = _walk(model, packed)
    for ex in examples:
        alone = make_batches([ex], 256, model.device)
        ha = _walk(model, alone)
        row = packed[0].index.index(examples.index(ex))
        length = len(ex.ids)
        assert torch.allclose(hp[0][row, :length], ha[0][0, :length], atol=1e-5, rtol=1e-5)


def test_patched_restores_weights_on_exception():
    model = tiny_model(n_blocks=2)
    examples = _examples()
    cfg = _awq()
    state, _, batches = _fit_state(model, examples, cfg, sample_tokens=cfg.search_tokens)
    snap = _snapshot(model)
    patch = build_patch(cfg, model, 0, state, quantize=True)
    before = model.layers[0].self_attn.q_proj.weight.data.detach().clone()
    with pytest.raises(RuntimeError, match="boom"):
        with model.patched(0, patch):
            during = model.layers[0].self_attn.q_proj.weight.data
            assert not torch.equal(during, before)
            raise RuntimeError("boom")
    for name, param in model.hf.named_parameters():
        assert torch.equal(param.detach(), snap[name]), name
    # Identity patch path is a no-op.
    with model.patched(0, None):
        pass
    for name, param in model.hf.named_parameters():
        assert torch.equal(param.detach(), snap[name]), name


def test_stats_match_naive_and_ignore_padding():
    model = tiny_model(n_blocks=2)
    examples = _examples()
    packed = make_batches(examples, 40, model.device)
    assert any(int(b.ids.shape[1]) > int(b.lengths.min()) for b in packed)
    hidden = [model.embed(b) for b in packed]
    stats, _ = collect_block(model, 0, hidden, packed, sample_tokens=16, gram=True, seed=0)
    total = sum(len(ex.ids) for ex in examples)
    padded = sum(int(b.ids.numel()) for b in packed)
    assert padded > total

    captured = {g: [] for g in GROUPS}
    seq_max = {g: [] for g in GROUPS}
    hidden = [model.embed(b) for b in packed]
    for h, batch in zip(hidden, packed):
        buf = {g: [] for g in GROUPS}

        def fn(g, x, buf=buf):
            buf[g].append(x.detach().clone())

        with model.capture(0, fn):
            model.run_block(0, h, batch)
        for g in GROUPS:
            x = buf[g][0]
            xa = x.float().abs()
            seq_max[g].append((xa * batch.valid[..., None]).amax(1).cpu())
            captured[g].append(x[batch.valid].float().cpu())

    for g in GROUPS:
        valid = torch.cat(captured[g])
        seq = torch.cat(seq_max[g])
        st = stats[g]
        assert st.n == total
        assert torch.allclose(st.mean_abs, valid.abs().mean(0), atol=1e-6, rtol=1e-5)
        assert torch.allclose(st.max_abs, seq.amax(0), atol=1e-6, rtol=1e-5)
        assert torch.allclose(st.seq_max, seq, atol=1e-6, rtol=1e-5)
        gram = valid.T @ valid / valid.shape[0]
        assert torch.allclose(st.gram.cpu(), gram, atol=1e-4, rtol=1e-4)
        assert st.sample is not None and st.sample.shape[0] == 16

    # Per-sequence batches have no padding; channel stats must match the packed run.
    singles = []
    for ex in examples:
        singles.extend(make_batches([ex], 256, model.device))
    hidden = [model.embed(b) for b in singles]
    loose, _ = collect_block(model, 0, hidden, singles, gram=True, seed=0)
    for g in GROUPS:
        assert loose[g].n == stats[g].n
        assert torch.allclose(loose[g].mean_abs, stats[g].mean_abs, atol=1e-5, rtol=1e-5)
        assert torch.allclose(loose[g].max_abs, stats[g].max_abs, atol=1e-5, rtol=1e-5)


def test_awq_and_w8a8_quantize_false_are_lossless():
    model = tiny_model(n_blocks=2)
    examples = _examples()
    batches = make_batches(examples, 256, model.device)
    ref = _walk(model, batches)
    awq = _awq()
    w8 = _w8a8()
    state_awq, _, _ = _fit_state(model, examples, awq, sample_tokens=awq.search_tokens)
    state_w8, _, _ = _fit_state(model, examples, w8)
    for cfg, state in ((awq, state_awq), (w8, state_w8)):
        hs = [model.embed(b) for b in batches]
        for i in range(model.n_blocks):
            patch = build_patch(cfg, model, i, state, quantize=False)
            with model.patched(i, patch):
                hs = [model.run_block(i, h, b) for h, b in zip(hs, batches)]
        for got, want in zip(hs, ref):
            assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)


def test_awq_chosen_alpha_minimizes_curve_and_beats_zero():
    model = tiny_model(n_blocks=2)
    examples = _examples()
    cfg = _awq()
    batches = make_batches(examples, 256, model.device)
    hidden = [model.embed(b) for b in batches]
    stats, _ = collect_block(model, 0, hidden, batches, sample_tokens=cfg.search_tokens, seed=0)
    fitted = fit_block(cfg, model, 0, stats)
    assert fitted
    for group, block in fitted.items():
        curve = block["curve"]
        alpha = float(block["alpha"])
        k = int(round(alpha * cfg.n_grid))
        assert 0 <= k < cfg.n_grid
        assert alpha == pytest.approx(k / cfg.n_grid)
        assert float(curve[k]) == pytest.approx(float(curve.min()))
        assert float(curve[k]) < float(curve[0])
        assert group in GROUPS


def test_act_range_from_channel_maxima_equals_true_max():
    model = tiny_model(n_blocks=2)
    examples = _examples()
    cfg = _w8a8()
    batches = make_batches(examples, 256, model.device)
    hidden = [model.embed(b) for b in batches]
    stats, _ = collect_block(model, 0, hidden, batches, seed=0)
    fitted = fit_block(cfg, model, 0, stats)
    scale = fitted["qkv"]["scale"]
    xs = []
    hidden = [model.embed(b) for b in batches]
    for h, batch in zip(hidden, batches):
        buf = []

        def fn(g, x, buf=buf, batch=batch):
            if g == "qkv":
                buf.append(x[batch.valid].float().cpu())

        with model.capture(0, fn):
            model.run_block(0, h, batch)
        xs.extend(buf)
    x = torch.cat(xs)
    true = (x / scale).abs().max()
    got = act_range(cfg, stats["qkv"], scale)
    assert torch.allclose(got, true, atol=1e-6, rtol=1e-6)
    assert torch.allclose(fitted["qkv"]["act_max"], true, atol=1e-6, rtol=1e-6)


def test_calib_state_save_load_hybrid(tmp_path: Path):
    blocks_a = [{"qkv": {"scale": torch.arange(4.0), "act_max": torch.tensor(1.5)}}]
    blocks_b = [{"qkv": {"scale": torch.arange(4.0) + 10, "act_max": torch.tensor(3.0)}}]
    a = CalibState("sq_int8", "src", 1, blocks_a, {"k": 1})
    b = CalibState("sq_int8", "tgt", 1, blocks_b)
    path = tmp_path / "state.pt"
    a.save(path)
    loaded = CalibState.load(path)
    assert loaded.method == a.method
    assert loaded.source == a.source
    assert loaded.fit == a.fit
    assert loaded.meta == a.meta
    assert torch.equal(loaded.blocks[0]["qkv"]["scale"], a.blocks[0]["qkv"]["scale"])
    hybrid = a.hybrid(b, {0})
    assert hybrid.source == "src+tgt"
    assert hybrid.meta["refresh"] == [0]
    assert torch.equal(hybrid.blocks[0]["qkv"]["scale"], b.blocks[0]["qkv"]["scale"])
    kept = a.hybrid(b, set())
    assert torch.equal(kept.blocks[0]["qkv"]["scale"], a.blocks[0]["qkv"]["scale"])
    with pytest.raises(ValueError, match="incompatible"):
        a.hybrid(CalibState("awq_w4", "x", 1, blocks_b), {0})


def test_corrupt_changes_state():
    model = tiny_model(n_blocks=2)
    examples = _examples()
    cfg = _w8a8()
    state, _, _ = _fit_state(model, examples, cfg)
    bad = corrupt(cfg, state, seed=0)
    assert bad.source == f"corrupt:{state.source}"
    assert bad.method == state.method
    changed = False
    for i, block in enumerate(state.blocks):
        for g, vals in block.items():
            if not torch.equal(bad.blocks[i][g]["scale"], vals["scale"]):
                changed = True
            assert torch.allclose(bad.blocks[i][g]["act_max"], vals["act_max"] * 0.25)
    assert changed


def test_refresh_ranges_keeps_scales_and_updates_act_max():
    model = tiny_model(n_blocks=2)
    other = tiny_model(drift=0.3, n_blocks=2)
    examples = _examples()
    cfg = _w8a8()
    state, stats, _ = _fit_state(model, examples, cfg)
    _, stats_other, _ = _fit_state(other, examples, cfg)
    refreshed = refresh_ranges(cfg, state, stats_other, "t")
    assert refreshed.source == f"{state.source}|ranges:t"
    assert refreshed.method == state.method
    moved = False
    for i, block in enumerate(state.blocks):
        for g, vals in block.items():
            assert torch.equal(refreshed.blocks[i][g]["scale"], vals["scale"])
            expect = act_range(cfg, stats_other[i][g], vals["scale"])
            assert torch.allclose(refreshed.blocks[i][g]["act_max"], expect)
            if not torch.allclose(refreshed.blocks[i][g]["act_max"], vals["act_max"]):
                moved = True
    assert moved
    same = refresh_ranges(cfg, state, stats, "t")
    for i, block in enumerate(state.blocks):
        for g, vals in block.items():
            assert torch.allclose(same.blocks[i][g]["act_max"], vals["act_max"])
