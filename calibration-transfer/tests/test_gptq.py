"""GPTQ fit/patch tests on the tiny random Llama."""

from __future__ import annotations

import json

import torch

from calibx.config import TINY
from calibx.methods import build_patch, fit_block
from calibx.model import make_batches, tiny_model
from calibx.quant import quant_int_group
from calibx.stats import collect_block
from calibx.types import GROUPS, Example


def _gptq_cfg():
    return next(m for m in TINY.methods if m.kind == "gptq")


def _examples(n=8, length=32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        ids = tuple(int(x) for x in torch.randint(1, 96, (length,), generator=gen))
        out.append(Example(id=f"e{i}", domain="math", ids=ids, n_prompt=1))
    return out


def _block0_stats(model, sample_tokens=256):
    examples = _examples()
    batches = make_batches(examples, 256, model.device)
    hidden = [model.embed(b) for b in batches]
    stats, _ = collect_block(model, 0, hidden, batches, sample_tokens=sample_tokens, gram=True, seed=0)
    return stats


def _on_group_grid(w: torch.Tensor, bits: int, group: int) -> bool:
    qmax = 2**bits - 1
    g = w.float().reshape(-1, group)
    for row in g:
        uniq = torch.unique(row)
        if uniq.numel() > qmax + 1:
            return False
        if uniq.numel() <= 1:
            continue
        pair = (uniq[:, None] - uniq[None, :]).abs()
        pair = pair[pair > 1e-8]
        if pair.numel() == 0:
            continue
        base = float(pair.min())
        step = None
        for k in range(1, qmax + 1):
            cand = base / k
            rel = pair / cand
            if torch.allclose(rel, torch.round(rel), rtol=1e-4, atol=1e-3):
                step = cand
                break
        if step is None:
            return False
        span = torch.round((uniq[-1] - uniq[0]) / step)
        if int(span) > qmax:
            return False
        codes = torch.round((row - uniq[0]) / step)
        recon = uniq[0] + codes * step
        if not torch.allclose(recon, row, rtol=1e-4, atol=1e-5):
            return False
    return True


def test_fit_block_stores_cpu_gram():
    model = tiny_model(n_blocks=2)
    cfg = _gptq_cfg()
    stats = _block0_stats(model)
    state = fit_block(cfg, model, 0, stats)
    assert set(state) == set(GROUPS)
    for g, st in stats.items():
        gram = state[g]["gram"]
        assert gram.device.type == "cpu"
        assert gram.dtype == torch.float32
        assert gram.shape == st.gram.shape
        assert torch.allclose(gram, st.gram.cpu().float())


def test_quantize_false_returns_original_weights():
    model = tiny_model(n_blocks=2)
    cfg = _gptq_cfg()
    stats = _block0_stats(model)
    state = fit_block(cfg, model, 0, stats)
    patch = build_patch(cfg, model, 0, _wrap(cfg, model, state), quantize=False)
    assert patch.act == {}
    for n, lin in model.linears(0).items():
        assert torch.equal(patch.weights[n], lin.weight.data)


def test_gptq_beats_rtn_and_lies_on_grid():
    model = tiny_model(n_blocks=2)
    cfg = _gptq_cfg()
    stats = _block0_stats(model, sample_tokens=256)
    state = fit_block(cfg, model, 0, stats)
    patch = build_patch(cfg, model, 0, _wrap(cfg, model, state), quantize=True)
    assert patch.act == {}
    err_gptq = 0.0
    err_rtn = 0.0
    for g, names in GROUPS.items():
        x = stats[g].sample.float()
        for n in names:
            w = model.group_weights(0, g)[n].float()
            wq = patch.weights[n].float()
            wr = quant_int_group(w, cfg.bits, cfg.group_size)
            err_gptq += float((x @ (wq - w).T).pow(2).mean())
            err_rtn += float((x @ (wr - w).T).pow(2).mean())
            assert wq.dtype == torch.float32
            assert _on_group_grid(wq, cfg.bits, cfg.group_size)
    assert err_gptq < err_rtn


def test_dead_columns_and_cholesky_damping():
    from calibx.gptq import _gptq_quantize, _inverse_hessian

    c = 16
    gram = torch.eye(c)
    gram[0, 0] = 0
    gram[0, :] = 0
    gram[:, 0] = 0
    hinv, dead = _inverse_hessian(gram, damp=0.01)
    assert bool(dead[0])
    assert hinv.shape == (c, c)
    w = torch.randn(8, c)
    q = _gptq_quantize(w, hinv, dead, bits=4, group_size=8)
    assert q.shape == w.shape
    assert _on_group_grid(q, 4, 8)


def test_methods_dispatch_roundtrip_json_free():
    model = tiny_model(n_blocks=2)
    cfg = _gptq_cfg()
    stats = _block0_stats(model)
    state = fit_block(cfg, model, 0, stats)
    patch = build_patch(cfg, model, 0, _wrap(cfg, model, state))
    assert set(patch.weights) == {n for names in GROUPS.values() for n in names}
    json.dumps({"n": len(patch.weights)})


def _wrap(cfg, model, block_state):
    from calibx.types import CalibState

    empty = {g: {"gram": torch.eye(model.group_weights(0, g)[GROUPS[g][0]].shape[1])} for g in GROUPS}
    blocks = [block_state] + [empty for _ in range(model.n_blocks - 1)]
    return CalibState(cfg.name, "tiny", 0, blocks)
