"""Runner tests on a reduced TINY preset."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from calibx.analysis import domain_balanced_mean, load_cells
from calibx.config import INT8, TINY, Checkpoint
from calibx.data import (
    CHAT_REPO,
    CHAT_REVISION,
    CHAT_TEST,
    CHAT_TRAIN,
    MATH_REPO,
    MATH_REVISION,
    MATH_TEST,
    MATH_TRAIN,
)
from calibx.evaluate import Evaluator
from calibx.model import tiny_model
from calibx.runner import Runner, fit_all, main


def _awq():
    return next(m for m in TINY.methods if m.kind == "awq")


def reduced(**kwargs):
    base = dict(
        sources=("near",),
        methods=(_awq(),),
        primary=("awq_w4", "near"),
        n_fits=2,
        calib_tokens_per_domain=64,
        eval_per_domain=2,
        onpolicy_per_domain=1,
        onpolicy_max_new=4,
        max_len=32,
        batch_tokens=128,
        local_eval_per_domain=1,
        recovery="never",
        n_random_sets=1,
        decision=replace(TINY.decision, n_boot=40),
    )
    base.update(kwargs)
    return replace(TINY, **base)


def tiny_loader(n_blocks=2):
    def loader(ckpt, dtype, device):
        return tiny_model(float(ckpt.revision), n_blocks=n_blocks)

    return loader


def expected_cells(cfg) -> set[str]:
    names = {"noise"}
    for src in cfg.sources:
        names.add(f"shift__{src}")
    for mc in cfg.methods:
        names.add(f"nocal__{mc.name}")
        names.add(f"selfcheck__{mc.name}__f0")
        names.add(f"corrupt__{mc.name}__f0")
        for k in range(cfg.n_fits):
            names.add(f"native__{mc.name}__f{k}")
            if mc.kind == "w8a8" and mc.smooth_alpha is not None:
                names.add(f"nosmooth__{mc.name}__f{k}")
            for src in cfg.sources:
                names.add(f"transfer__{mc.name}__{src}__f{k}")
                if cfg.recovery == "always":
                    if mc.kind == "w8a8" and mc.smooth_alpha is not None:
                        names.add(f"ranges__{mc.name}__{src}__f{k}")
                    for tag in ("xfit", "first", "last", "uniform"):
                        names.add(f"hybrid__{mc.name}__{src}__f{k}__{tag}")
                    for j in range(cfg.n_random_sets):
                        names.add(f"hybrid__{mc.name}__{src}__f{k}__random{j}")
                    names.add(f"cheap__{mc.name}__f{k}")
    return names


def _cell_map(out: Path) -> dict[str, dict]:
    return {c["cell"]: c for c in load_cells(out)}


def _penalty(cells: dict[str, dict], method: str, source: str, fit: int) -> float:
    native = cells[f"native__{method}__f{fit}"]
    transfer = cells[f"transfer__{method}__{source}__f{fit}"]
    return domain_balanced_mean(transfer["examples"]) - domain_balanced_mean(native["examples"])


class FakeTok:
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 0

    def encode(self, text: str) -> list[int]:
        return [3 + (ord(c) % 90) for c in text]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.unk_token_id


def _long(text: str, n: int = 40) -> str:
    return (text + " ") * ((n // max(1, len(text) + 1)) + 1)


def make_data_loader(n_train=40, n_test=16):
    math_train, chat_train, math_test, chat_test = [], [], [], []
    for i in range(n_train):
        math_train.append({
            "question": f"math train question {i}?",
            "answer": _long(f"reason {i} so the answer is {i}.", 40) + f"\n#### {i}",
        })
        chat_train.append({
            "messages": [
                {"role": "user", "content": f"chat train prompt {i}?"},
                {"role": "assistant", "content": _long(f"chat train answer {i}.", 40)},
            ]
        })
    for i in range(n_test):
        math_test.append({
            "question": f"math test question {i}?",
            "answer": _long(f"test work {i} #### {i}", 40),
        })
        chat_test.append({
            "messages": [
                {"role": "user", "content": f"chat test prompt {i}?"},
                {"role": "assistant", "content": _long(f"chat test answer {i}.", 40)},
            ]
        })
    tables = {
        (MATH_REPO, MATH_REVISION, MATH_TRAIN): math_train,
        (MATH_REPO, MATH_REVISION, MATH_TEST): math_test,
        (CHAT_REPO, CHAT_REVISION, CHAT_TRAIN): chat_train,
        (CHAT_REPO, CHAT_REVISION, CHAT_TEST): chat_test,
    }

    def loader(repo, revision, filename):
        return list(tables[(repo, revision, filename)])

    return loader


def test_end_to_end_completion_and_expected_cells(tmp_path: Path):
    cfg = reduced()
    out = tmp_path / "run"
    status = Runner(cfg, out, loader=tiny_loader()).run()
    assert status == "complete"
    cells = _cell_map(out)
    assert set(cells) == expected_cells(cfg)
    assert all(c["status"] == "ok" for c in cells.values())
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["fingerprint"] == cfg.fingerprint()
    assert (out / "report.md").is_file()
    assert (out / "cache" / "near__awq_w4__f0.pt").is_file()


def test_resume_skips_finished_cells_and_does_not_refit(tmp_path: Path, monkeypatch):
    cfg = reduced()
    out = tmp_path / "run"
    loader = tiny_loader()
    assert Runner(cfg, out, loader=loader).run() == "complete"
    cache = {p.name: p.read_bytes() for p in (out / "cache").glob("*")}
    cells = {p.name: p.read_bytes() for p in (out / "cells").glob("*.json")}
    calls = {"n": 0}
    orig = fit_all

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr("calibx.runner.fit_all", wrapped)
    assert Runner(cfg, out, loader=loader).run() == "complete"
    assert calls["n"] == 0
    assert cache == {p.name: p.read_bytes() for p in (out / "cache").glob("*")}
    assert cells == {p.name: p.read_bytes() for p in (out / "cells").glob("*.json")}


def test_mismatched_config_refuses_resume(tmp_path: Path):
    cfg = reduced()
    out = tmp_path / "run"
    loader = tiny_loader()
    assert Runner(cfg, out, loader=loader).run() == "complete"
    with pytest.raises(RuntimeError, match="different code or settings"):
        Runner(replace(cfg, seed=cfg.seed + 1), out, loader=loader).run()


def test_failing_cell_is_recorded_and_retried_on_resume(tmp_path: Path, monkeypatch):
    cfg = reduced()
    out = tmp_path / "run"
    loader = tiny_loader()
    orig = Evaluator.evaluate
    hits = {"n": 0}

    def flaky(self, *args, **kwargs):
        hits["n"] += 1
        if hits["n"] == 1:
            raise RuntimeError("injected cell failure")
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(Evaluator, "evaluate", flaky)
    status = Runner(cfg, out, loader=loader).run()
    assert status == "complete_with_failures"
    failed = [c for c in load_cells(out) if c["status"] == "failed"]
    assert len(failed) == 1
    assert failed[0]["cell"] == "nocal__awq_w4"
    assert "injected cell failure" in (failed[0]["error"] or "")

    monkeypatch.setattr(Evaluator, "evaluate", orig)
    assert Runner(cfg, out, loader=loader).run() == "complete"
    cells = _cell_map(out)
    assert cells["nocal__awq_w4"]["status"] == "ok"
    assert all(c["status"] == "ok" for c in cells.values())


def test_budget_exhaustion_yields_stopped_budget(tmp_path: Path):
    cfg = reduced(budget_usd=0.0)
    out = tmp_path / "run"
    status = Runner(cfg, out, loader=tiny_loader()).run()
    assert status == "stopped_budget"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "stopped_budget"


def test_identical_source_and_target_give_zero_penalty(tmp_path: Path):
    cfg = reduced(sources=("t",), primary=("awq_w4", "t"))
    out = tmp_path / "run"
    assert Runner(cfg, out, loader=tiny_loader()).run() == "complete"
    cells = _cell_map(out)
    for k in range(cfg.n_fits):
        native = cells[f"native__awq_w4__f{k}"]["examples"]
        transfer = cells[f"transfer__awq_w4__t__f{k}"]["examples"]
        assert [e["id"] for e in native] == [e["id"] for e in transfer]
        for a, b in zip(native, transfer):
            assert a["kl"] == b["kl"]
            assert a["flip"] == b["flip"]
            assert a["margin_delta"] == b["margin_delta"]
        assert _penalty(cells, "awq_w4", "t", k) == 0.0


def test_recovery_always_produces_hybrid_and_cheap_cells(tmp_path: Path):
    cfg = reduced(recovery="always")
    out = tmp_path / "run"
    assert Runner(cfg, out, loader=tiny_loader()).run() == "complete"
    cells = _cell_map(out)
    assert set(cells) == expected_cells(cfg)
    hybrids = [c for c in cells.values() if c["kind"] == "hybrid"]
    cheaps = [c for c in cells.values() if c["kind"] == "cheap"]
    assert hybrids and cheaps
    assert all(c["status"] == "ok" and c["blocks"] for c in hybrids)
    assert all(c["status"] == "ok" for c in cheaps)
    assert {c["tag"] for c in hybrids} >= {"xfit", "first", "last", "uniform", "random0"}


def test_cli_refuses_non_tiny_presets_without_allow_download(tmp_path: Path):
    for preset in ("pilot", "smoke"):
        with pytest.raises(SystemExit) as ei:
            main(["--preset", preset, "--out", str(tmp_path / preset)])
        assert ei.value.code == 2
        assert not (tmp_path / preset).exists()


def test_build_data_real_branch_with_injected_tokenizer_and_loader(tmp_path: Path):
    cfg = replace(
        reduced(),
        checkpoints=(
            Checkpoint("t", "local/fake", "0"),
            Checkpoint("near", "local/fake", "0"),
        ),
        calib_tokens_per_domain=80,
        max_len=256,
        onpolicy_max_new=4,
        batch_tokens=256,
    )
    out = tmp_path / "run"
    out.mkdir()
    runner = Runner(
        cfg,
        out,
        loader=tiny_loader(),
        tokenizer=FakeTok(),
        data_loader=make_data_loader(),
    )
    assert runner._is_tiny() is False
    ds = runner._build_data(tiny_model(n_blocks=2))
    assert len(ds.calib) == cfg.n_fits
    assert all(ex.id.startswith(("gsm8k/", "no_robots/")) for fit in ds.calib for ex in fit)
    assert all(not ex.id.startswith("tiny/") for ex in ds.eval)
    domains = {ex.domain for ex in ds.eval}
    assert {"math", "chat"} <= domains
    assert {"onpolicy_math", "onpolicy_chat"} <= domains
    assert sum(1 for ex in ds.eval if ex.domain == "math") == cfg.eval_per_domain
    assert sum(1 for ex in ds.eval if ex.domain == "onpolicy_math") == cfg.onpolicy_per_domain


def test_positive_control_permuted_layernorm_gains(tmp_path: Path):
    cfg = reduced(
        sources=("far",),
        primary=("awq_w4", "far"),
        checkpoints=(Checkpoint("t", "tiny", "0"), Checkpoint("far", "tiny", "0")),
    )

    def loader(ckpt, dtype, device):
        model = tiny_model(0.0, seed=0, n_blocks=2)
        if ckpt.name != cfg.target:
            with torch.no_grad():
                for layer in model.hf.model.layers:
                    layer.input_layernorm.weight.copy_(layer.input_layernorm.weight.flip(0))
                    layer.post_attention_layernorm.weight.copy_(
                        layer.post_attention_layernorm.weight.flip(0))
        return model

    out = tmp_path / "run"
    assert Runner(cfg, out, loader=loader).run() == "complete"
    cells = _cell_map(out)
    penalties = [_penalty(cells, "awq_w4", "far", k) for k in range(cfg.n_fits)]
    assert any(p > 0.005 for p in penalties)


def test_w8a8_only_reduced_run_completes(tmp_path: Path):
    cfg = reduced(methods=(INT8,), primary=("sq_int8", "near"))
    out = tmp_path / "run"
    assert Runner(cfg, out, loader=tiny_loader()).run() == "complete"


def test_resume_rebuilds_missing_state_even_when_stats_exist(tmp_path):
    cfg = reduced()
    run = tmp_path / "resume"
    loader = tiny_loader()
    driver = Runner(cfg, run, loader=loader)
    assert driver.run() == "complete"
    state = driver._spath(cfg.methods[0].name, cfg.sources[0], 0)
    state.unlink()
    assert Runner(cfg, run, loader=loader).run() == "complete"
    assert state.is_file()


def test_interrupted_cache_write_cannot_replace_completed_file(tmp_path, monkeypatch):
    from calibx.runner import save_tensor_cache

    cache = tmp_path / "target_ref.pt"
    save_tensor_cache({"id": 1}, cache)

    def interrupted(payload, path):
        path.write_bytes(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        save_tensor_cache({"id": 2}, cache)
    assert torch.load(cache, weights_only=True) == {"id": 1}
