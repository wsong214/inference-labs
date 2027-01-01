"""Tests for calibx.evaluate on the tiny random Llama."""

from __future__ import annotations

import torch

from calibx.config import TINY
from calibx.evaluate import Evaluator, noise_floor, shift
from calibx.methods import fit_block
from calibx.model import make_batches, tiny_model
from calibx.stats import collect_block
from calibx.types import CalibState, Example


def _examples() -> list[Example]:
    g = torch.Generator().manual_seed(0)
    specs = [
        ("e0", "math", 24, 10),
        ("e1", "chat", 16, 6),
        ("e2", "math", 32, 12),
        ("e3", "onpolicy_chat", 20, 8),
    ]
    out = []
    for eid, domain, length, n_prompt in specs:
        ids = tuple(int(x) for x in torch.randint(1, 96, (length,), generator=g))
        out.append(Example(eid, domain, ids, n_prompt))
    return out


def _method(kind: str):
    if kind == "awq":
        return next(m for m in TINY.methods if m.kind == "awq")
    return next(m for m in TINY.methods if m.kind == "w8a8" and m.fmt == "int8")


def _fit_state(model, examples, cfg, batch_tokens: int) -> CalibState:
    batches = make_batches(examples, batch_tokens, model.device)
    hidden = [model.embed(b) for b in batches]
    sample = cfg.search_tokens if cfg.kind == "awq" else 0
    blocks = []
    for i in range(model.n_blocks):
        stats, hidden = collect_block(
            model, i, hidden, batches, sample_tokens=sample, seed=0)
        blocks.append(fit_block(cfg, model, i, stats))
    return CalibState(cfg.name, "t", 0, blocks)


def _snapshot_weights(model) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.hf.named_parameters()}


def _assert_weights_equal(model, snap: dict[str, torch.Tensor]) -> None:
    for n, p in model.hf.named_parameters():
        assert torch.equal(p.detach(), snap[n]), n


def _naive_logits(model, example: Example) -> torch.Tensor:
    ids = torch.tensor([example.ids], device=model.device)
    with torch.no_grad():
        logits = model.hf(input_ids=ids, use_cache=False).logits[0].float()
    start, end = example.n_prompt - 1, len(example.ids) - 1
    return logits[start:end]


def test_unquantized_kl_zero_and_matches_hf():
    model = tiny_model()
    examples = _examples()
    ev = Evaluator(model, examples, batch_tokens=40)
    result = ev.evaluate(quantized=False)
    assert [r["id"] for r in result["examples"]] == [e.id for e in examples]
    for ex, row, ref_h in zip(examples, result["examples"], ev.reference):
        assert row["n"] == ex.n_scored
        assert row["kl"] == 0.0
        assert row["flip"] == 0.0
        assert row["margin_delta"] == 0.0
        assert ref_h.shape == (ex.n_scored, model.hf.config.hidden_size)
        ours = model.logits(ref_h.to(model.device))
        naive = _naive_logits(model, ex)
        assert torch.allclose(ours, naive, atol=1e-5, rtol=1e-5)


def test_batch_size_and_padding_invariance():
    model = tiny_model()
    examples = _examples()
    cfg = _method("w8a8")
    state = _fit_state(model, examples, cfg, batch_tokens=64)
    a = Evaluator(model, examples, batch_tokens=24)
    b = Evaluator(model, examples, batch_tokens=256)
    ra = a.evaluate(cfg, state, quantized=True)
    rb = b.evaluate(cfg, state, quantized=True)
    for xa, xb in zip(ra["examples"], rb["examples"]):
        assert xa["id"] == xb["id"]
        assert xa["n"] == xb["n"]
        assert abs(xa["kl"] - xb["kl"]) < 1e-5
        assert abs(xa["flip"] - xb["flip"]) < 1e-5
        assert abs(xa["margin_delta"] - xb["margin_delta"]) < 1e-4
    # Unquantized scored logits stay aligned with a single-sequence HF forward
    # even when the Evaluator packed mixed-length padded batches.
    for ex, h in zip(examples, a.reference):
        ours = model.logits(h.to(model.device))
        naive = _naive_logits(model, ex)
        assert torch.allclose(ours, naive, atol=1e-5, rtol=1e-5)


def test_weights_restored_after_awq_and_w8a8():
    model = tiny_model()
    examples = _examples()
    snap = _snapshot_weights(model)
    ev = Evaluator(model, examples, batch_tokens=48, local_ids=("e0", "e2"))
    for kind in ("awq", "w8a8"):
        cfg = _method(kind)
        state = _fit_state(model, examples, cfg, batch_tokens=48)
        result = ev.evaluate(cfg, state, quantized=True, local=True)
        assert result["local"] is not None
        assert any(row["kl"] > 0.0 for row in result["examples"])
        _assert_weights_equal(model, snap)
        nocal = ev.evaluate(cfg, None, quantized=True)
        assert nocal["examples"][0]["n"] == examples[0].n_scored
        _assert_weights_equal(model, snap)


def test_local_errors_shape_and_zero_when_unchanged():
    model = tiny_model()
    examples = _examples()
    local_ids = ("e1", "e3")
    ev = Evaluator(model, examples, batch_tokens=40, local_ids=local_ids)
    unchanged = ev.evaluate(quantized=False, local=True)
    assert unchanged["local_ids"] == list(local_ids)
    assert unchanged["local"] is not None
    assert len(unchanged["local"]) == len(local_ids)
    for row in unchanged["local"]:
        assert len(row) == model.n_blocks
        assert all(abs(v) < 1e-8 for v in row)

    cfg = _method("awq")
    state = _fit_state(model, examples, cfg, batch_tokens=40)
    changed = ev.evaluate(cfg, state, quantized=True, local=True)
    assert len(changed["local"]) == len(local_ids)
    assert all(len(row) == model.n_blocks for row in changed["local"])
    assert any(v > 0.0 for row in changed["local"] for v in row)


def test_shift_self_consistency_and_export():
    model = tiny_model()
    examples = _examples()
    ev = Evaluator(model, examples, batch_tokens=40)
    exported = ev.export_reference()
    assert set(exported) == {e.id for e in examples}
    for ex in examples:
        assert exported[ex.id].device.type == "cpu"
        assert exported[ex.id].shape[0] == ex.n_scored

    same = ev.shift_from(ev)
    assert [r["id"] for r in same] == [e.id for e in examples]
    for row in same:
        assert row["kl"] == 0.0
        assert row["flip"] == 0.0
        assert abs(row["margin_delta"]) == 0.0
        assert row["vocab_compared"] == 96

    bundle = ev.store_reference_for_shift()
    from_bundle = ev.shift_from(bundle)
    for row in from_bundle:
        assert row["kl"] < 1e-6
        assert row["flip"] == 0.0

    via_fn = shift(ev, bundle)
    for row in via_fn:
        assert row["kl"] < 1e-6

    hidden = ev.export_reference()

    def logits_fn(h):
        return model.logits(h.to(device=model.device, dtype=model.dtype))

    from_callable = ev.shift_from((hidden, logits_fn))
    for row in from_callable:
        assert row["kl"] == 0.0


def test_shift_vocab_prefix_and_drifted_model():
    target = tiny_model(drift=0.0, seed=0)
    source = tiny_model(drift=0.3, seed=0)
    examples = _examples()
    t_ev = Evaluator(target, examples, batch_tokens=48)
    s_ev = Evaluator(source, examples, batch_tokens=48)
    drifted = t_ev.shift_from(s_ev)
    assert any(r["kl"] > 0.0 for r in drifted)

    bundle = s_ev.store_reference_for_shift()
    # Pretend the source vocab is a strict prefix, as with Llama vs Tulu.
    bundle["lm_head"] = bundle["lm_head"][:80].contiguous()
    bundle["vocab_size"] = 80
    truncated = t_ev.shift_from(bundle)
    assert t_ev.shift_meta["truncated"] is True
    assert t_ev.shift_meta["vocab_compared"] == 80
    assert t_ev.shift_meta["vocab_this"] == 96
    assert t_ev.shift_meta["vocab_other"] == 80
    for row in truncated:
        assert row["vocab_compared"] == 80
        assert row["n"] > 0
        assert row["kl"] >= 0.0


def test_noise_floor_runs():
    model = tiny_model()
    examples = _examples()
    rows = noise_floor(model, examples, batch_tokens=40)
    assert [r["id"] for r in rows] == [e.id for e in examples]
    for ex, row in zip(examples, rows):
        assert row["n"] == ex.n_scored
        assert row["kl"] >= 0.0
        assert 0.0 <= row["flip"] <= 1.0
