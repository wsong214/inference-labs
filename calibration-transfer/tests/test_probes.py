"""Offline unit tests for the failure-boundary probe queue (P1-P4)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from calibx import data, methods
from calibx.config import Checkpoint, ExperimentConfig, MethodConfig, replace
from calibx.evaluate import Evaluator
from calibx.model import tiny_model, tiny_olmo3_model
from calibx.probes import (
    DEFAULT_MODAL_CPU,
    DEFAULT_MODAL_GPU,
    DEFAULT_MODAL_MEMORY_MIB,
    DEFAULT_MODAL_TIMEOUT_S,
    DEFAULT_PILOT_DATA,
    ProbeRunner,
    ProbeSpec,
    evaluate_probe,
    load_reference_dataset,
    make_probe_spec,
    opposite_domain,
    read_jsonl,
    split_domain,
)
from calibx.runner import fit_all
from calibx.types import GROUPS, Dataset, Example

ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_dataset(tmp_path: Path, n_fits: int = 2, eval_per_domain: int = 4) -> Path:
    cfg = ExperimentConfig(
        preset="tiny-probe",
        target="t",
        sources=("near", "far"),
        checkpoints=(
            Checkpoint("t", "tiny", "0"),
            Checkpoint("near", "tiny", "0.002"),
            Checkpoint("far", "tiny", "0.2"),
        ),
        methods=(),
        primary=("fp8_static", "near"),
        n_fits=n_fits,
        calib_tokens_per_domain=128,
        eval_per_domain=eval_per_domain,
        onpolicy_per_domain=2,
        onpolicy_max_new=8,
        max_len=32,
        batch_tokens=128,
        dtype="float32",
        seed=7,
    )
    ds, onpolicy = data.tiny_dataset(cfg)
    p = tmp_path / "data.json"
    data.save_dataset(Dataset(ds.calib, ds.eval + onpolicy), p)
    return p


def _tiny_loader(ckpt: Checkpoint, dtype: str, device: str):
    return tiny_model(drift=float(ckpt.revision), seed=0, n_blocks=3)


# ---------- Check 1: exact data provenance & P1/P2/P3 split integrity ----------

def test_probes_module_does_not_import_modal():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    res = subprocess.run(
        [sys.executable, "-c", "import sys, calibx.probes; assert 'modal' not in sys.modules"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_pilot_reference_prompts_exact_128_and_hash_locked(tmp_path: Path):
    pilot_data = ROOT / DEFAULT_PILOT_DATA
    if not pilot_data.is_file():
        pytest.skip("runs/pilot-01/data.json not present")
    calib, ref_eval, sha = load_reference_dataset(pilot_data, n_fits=2)
    assert len(calib) == 2
    assert len(ref_eval) == 128
    assert sum(1 for e in ref_eval if e.domain == "math") == 64
    assert sum(1 for e in ref_eval if e.domain == "chat") == 64
    assert all(e.domain in ("math", "chat") for e in ref_eval)
    assert len(sha) == 64

    # Corrupt payload triggers SHA256 mismatch error.
    bad = json.loads(pilot_data.read_text(encoding="utf-8"))
    bad["payload"]["eval"][0]["ids"][0] += 1
    bad_path = tmp_path / "bad_data.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_reference_dataset(bad_path, n_fits=2)


def test_p3_cross_domain_splits_and_p4_pin_guard():
    spec_p1 = make_probe_spec("p1")
    assert spec_p1.methods[0].name == "fp8_static"
    assert spec_p1.methods[0].smooth_alpha is None
    assert spec_p1.methods[0].weight_granularity == "tensor"
    assert spec_p1.sources == ("sft", "base")
    assert spec_p1.target == "rlvr"
    assert spec_p1.n_fits == 2

    spec_p2 = make_probe_spec("p2")
    assert spec_p2.methods[0].name == "awq_w3"
    assert spec_p2.methods[0].bits == 3
    assert spec_p2.methods[0].group_size == 128
    assert spec_p2.methods[0].scale_o_proj is False

    spec_p3 = make_probe_spec("p3", n_fits=1)
    assert spec_p3.cross_domain is True
    assert spec_p3.sources == ("base",)
    assert spec_p3.methods[0].bits == 4
    assert spec_p3.methods[0].group_size == 128
    assert opposite_domain("math") == "chat"
    assert opposite_domain("chat") == "math"

    with pytest.raises(ValueError, match="P1 requires n_fits=2"):
        make_probe_spec("p1", n_fits=1)
    with pytest.raises(ValueError, match="P3 requires n_fits"):
        make_probe_spec("p3", n_fits=3)
    spec_p4 = make_probe_spec("p4")
    assert spec_p4.stage == "p4a"
    assert spec_p4.sources == ("base",)
    assert spec_p4.target == "think"
    assert spec_p4.methods[0].name == "awq_w4"
    assert spec_p4.checkpoint("base").repo == "allenai/Olmo-3-1025-7B"
    assert spec_p4.checkpoint("base").revision == "a81bae42db3975be1671e27b9c9a56da1a9f980f"
    assert spec_p4.checkpoint("think").revision == "d97e442d7cc678210054dbcc9b440894d62c89a4"
    spec_p4b = make_probe_spec("p4b")
    assert spec_p4b.methods[0].name == "fp8_static"
    spec_p4c = make_probe_spec("p4c")
    assert spec_p4c.cross_domain is True
    with pytest.raises(ValueError, match="pinned 40-char"):
        make_probe_spec("p4a", olmo_base_rev="not-a-pin", olmo_think_rev="d97e442d7cc678210054dbcc9b440894d62c89a4")


# ---------- Check 2: per-block MSE, activation saturation, KL/flip parity ----------

def test_evaluate_probe_matches_evaluator_and_counts_saturation(tmp_path: Path):
    data_path = _make_tiny_dataset(tmp_path, n_fits=1, eval_per_domain=3)
    calib, ref_eval, _sha = load_reference_dataset(data_path, n_fits=1)
    model = tiny_model(drift=0.0, seed=0, n_blocks=3)
    ev = Evaluator(model, ref_eval, batch_tokens=128, local_ids=[e.id for e in ref_eval])

    fp8 = MethodConfig("fp8_static", "w8a8", bits=8, fmt="fp8", smooth_alpha=None, weight_granularity="tensor")
    states, _st, _ts, _sp = fit_all(model, calib[0], [fp8], "t", 0, 128, seed=0)
    state = states["fp8_static"]

    # Deliberately shrink act_max so saturation exceeded > 0 is guaranteed.
    for b in state.blocks:
        for g in GROUPS:
            b[g]["act_max"] = b[g]["act_max"] * 0.25

    ref_res = ev.evaluate(fp8, state, local=True)
    probe_res = evaluate_probe(ev, fp8, state)

    assert len(probe_res["examples"]) == len(ref_eval)
    assert len(probe_res["blocks"]) == model.n_blocks

    # Exact KL, flip, margin_delta, and per-block relative MSE parity with Evaluator.
    for j, (r_ex, p_ex) in enumerate(zip(ref_res["examples"], probe_res["examples"])):
        assert p_ex["id"] == r_ex["id"]
        assert p_ex["kl"] == pytest.approx(r_ex["kl"], rel=1e-6, abs=1e-7)
        assert p_ex["flip"] == pytest.approx(r_ex["flip"], rel=1e-6, abs=1e-7)
        assert p_ex["margin_delta"] == pytest.approx(r_ex["margin_delta"], rel=1e-6, abs=1e-7)
        for i in range(model.n_blocks):
            assert p_ex["block_rel_mse"][i] == pytest.approx(ref_res["local"][j][i], rel=1e-5, abs=1e-6)
            assert p_ex["block_mse"][i] >= 0.0

    # Saturation counts are valid integers with exceeded > 0 under shrunk act_max
    # and total equals sum of valid tokens * hidden dim (excludes right-padding).
    valid_tokens = sum(len(e.ids) for e in ref_eval)
    for b in probe_res["blocks"]:
        assert b["n_prompts"] == len(ref_eval)
        assert b["act_saturation"] is not None
        assert set(b["act_saturation"].keys()) == set(GROUPS.keys())
        for g, counts in b["act_saturation"].items():
            assert 0 <= counts["exceeded"] <= counts["total"]
            assert counts["total"] > 0
            assert counts["rate"] == pytest.approx(counts["exceeded"] / counts["total"])
            in_dim = model.group_weights(b["block"], g)
            c = next(iter(in_dim.values())).shape[1]
            assert counts["total"] == valid_tokens * c
        assert b["act_saturation_total"]["exceeded"] > 0


# ---------- Check 3: resume, provenance lock, JSONL, commit cadence, Modal config ----------

def test_runner_commits_per_condition_and_guards_resume(tmp_path: Path):
    data_path = _make_tiny_dataset(tmp_path, n_fits=2, eval_per_domain=3)
    spec = ProbeSpec(
        stage="p1",
        target="t",
        sources=("near",),
        checkpoints=(
            Checkpoint("t", "tiny", "0"),
            Checkpoint("near", "tiny", "0.002"),
        ),
        methods=(MethodConfig("fp8_static", "w8a8", bits=8, fmt="fp8", smooth_alpha=None, weight_granularity="tensor"),),
        n_fits=2,
        batch_tokens=128,
        dtype="float32",
        seed=0,
    )
    out = tmp_path / "run-p1"
    commits = []

    def commit():
        commits.append(1)

    status = ProbeRunner(spec, out, data_path, device="cpu", checkpoint=commit, loader=_tiny_loader, fresh=True).run()
    assert status == "complete"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert len(manifest["completed"]) >= 6  # shift, nocal, 2 native, selfcheck, corrupt, 2 transfer
    assert len(commits) >= len(manifest["completed"])

    # JSONL files exist with LF line endings and expected schema.
    p_bytes = (out / "prompts.jsonl").read_bytes()
    b_bytes = (out / "blocks.jsonl").read_bytes()
    assert b"\r\n" not in p_bytes
    assert b"\r\n" not in b_bytes
    p_rows = read_jsonl(out / "prompts.jsonl")
    b_rows = read_jsonl(out / "blocks.jsonl")
    assert len(p_rows) > 0
    assert len(b_rows) > 0
    assert {"stage", "condition", "id", "domain", "kl", "flip", "block_mse"}.issubset(p_rows[0].keys())
    block_row = next(r for r in b_rows if r["kind"] == "transfer")
    assert {"block", "mse_mean", "mse_rel_mean", "act_saturation", "act_saturation_total"}.issubset(block_row.keys())

    # Fresh flag refuses to overwrite an existing run dir.
    with pytest.raises(RuntimeError, match="already exists"):
        ProbeRunner(spec, out, data_path, device="cpu", loader=_tiny_loader, fresh=True).run()

    # Resume with matching provenance succeeds and skips all completed conditions.
    commits_before = len(commits)
    status2 = ProbeRunner(spec, out, data_path, device="cpu", checkpoint=commit, loader=_tiny_loader, fresh=False).run()
    assert status2 == "complete"
    # No duplicate prompt/block rows after resume.
    assert len(read_jsonl(out / "prompts.jsonl")) == len(p_rows)
    assert len(read_jsonl(out / "blocks.jsonl")) == len(b_rows)
    assert len(commits) > commits_before

    # Resume with changed spec/stage/data refuses.
    bad_spec = replace(spec, seed=99)
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        ProbeRunner(bad_spec, out, data_path, device="cpu", loader=_tiny_loader, fresh=False).run()

    bad_data = _make_tiny_dataset(tmp_path / "other", n_fits=2, eval_per_domain=4)
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        ProbeRunner(spec, out, bad_data, device="cpu", loader=_tiny_loader, fresh=False).run()


def test_p3_cross_domain_tiny_run(tmp_path: Path):
    data_path = _make_tiny_dataset(tmp_path, n_fits=1, eval_per_domain=3)
    spec = ProbeSpec(
        stage="p3",
        target="t",
        sources=("far",),
        checkpoints=(
            Checkpoint("t", "tiny", "0"),
            Checkpoint("far", "tiny", "0.2"),
        ),
        methods=(MethodConfig("awq_w4", "awq", bits=4, group_size=16, n_grid=4, search_tokens=128, scale_o_proj=False),),
        n_fits=1,
        batch_tokens=128,
        dtype="float32",
        seed=0,
        cross_domain=True,
    )
    out = tmp_path / "run-p3"
    status = ProbeRunner(spec, out, data_path, device="cpu", loader=_tiny_loader, fresh=True).run()
    assert status == "complete"
    p_rows = read_jsonl(out / "prompts.jsonl")
    assert p_rows
    for row in p_rows:
        assert row["calib_domain"] in ("math", "chat")
        assert row["eval_domain"] == opposite_domain(row["calib_domain"])
        assert row["domain"] == row["eval_domain"]
    b_rows = read_jsonl(out / "blocks.jsonl")
    assert b_rows and all(r["act_saturation"] is None for r in b_rows)


def test_olmo_tokenization_alignment_and_no_tulu_id_reuse():
    from calibx.data import load_dataset
    from calibx.olmo_data import (
        OlmoTokenizer,
        build_olmo_probe_dataset,
        format_olmo_ids,
        split_tulu_text,
    )

    class FakeTok:
        def __init__(self, vocab, bos, eos):
            self.vocab = vocab
            self.bos_token_id = bos
            self.eos_token_id = eos

        def encode(self, text, add_special_tokens=False):
            return [self.vocab[ch] for ch in text]

        def decode(self, ids, skip_special_tokens=False):
            inv = {v: k for k, v in self.vocab.items()}
            return "".join(inv[i] for i in ids if i in inv)

    tulu_vocab = {ch: i + 10 for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz<|>/\n ?")}
    tulu = FakeTok(tulu_vocab, bos=1, eos=2)
    prompt = "<|user|>\nhi\n<|assistant|>\n"
    answer = "ok"
    tulu_ids = (1,) + tuple(tulu.encode(prompt)) + tuple(tulu.encode(answer)) + (2,)
    ex = Example("gsm8k/test/1", "math", tulu_ids, 1 + len(tulu.encode(prompt)))
    recovered_prompt, recovered_answer = split_tulu_text(tulu, ex)
    assert recovered_prompt == prompt
    assert recovered_answer == answer

    olmo_vocab = {ch: i + 20 for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz<|>/\n ?")}
    olmo = OlmoTokenizer(FakeTok(olmo_vocab, bos=None, eos=3))
    ids, n_prompt = format_olmo_ids(olmo, recovered_prompt, recovered_answer)
    assert ids != tulu_ids
    assert n_prompt == len(olmo.encode(prompt))
    assert ids[-1] == 3

    pilot = ROOT / "runs/pilot-01/data.json"
    if not pilot.is_file():
        pytest.skip("runs/pilot-01/data.json not present")
    # Alignment against the locked IDs and domains uses the real tokenizers.
    ds = build_olmo_probe_dataset(pilot)
    src = load_dataset(pilot)
    assert [ex.id for ex in ds.eval] == [ex.id for ex in src.eval if ex.domain in ("math", "chat")]
    assert [ex.domain for ex in ds.eval] == [ex.domain for ex in src.eval if ex.domain in ("math", "chat")]
    assert len(ds.eval) == 128
    assert all(ex.ids != src_ex.ids for ex, src_ex in zip(ds.eval, [e for e in src.eval if e.domain in ("math", "chat")]))
    assert all(1 <= ex.n_prompt < len(ex.ids) <= 512 for ex in ds.eval)


def test_olmo3_module_map_layer_types_and_block_walk():
    model = tiny_olmo3_model(seed=0, n_blocks=4)
    assert type(model.hf).__name__ == "Olmo3ForCausalLM"
    assert model.layer_types() == [
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ]
    for i in range(model.n_blocks):
        mapped = model.linears(i)
        assert set(mapped) == {n for names in GROUPS.values() for n in names}

    examples = [
        Example("e0", "math", tuple(range(2, 18)), 6),
        Example("e1", "chat", tuple(range(3, 16)), 5),
    ]
    ev = Evaluator(model, examples, batch_tokens=64)
    # Per-layer kwargs must reproduce the unquantized block walk.
    hs = [model.embed(b) for b in ev.batches]
    assert all(b.layer_kwargs is not None and len(b.layer_kwargs) == 4 for b in ev.batches)
    assert ev.batches[0].layer_kwargs[0]["attention_mask"] is not ev.batches[0].layer_kwargs[3]["attention_mask"]
    for i in range(model.n_blocks):
        hs = [model.run_block(i, h, b) for h, b in zip(hs, ev.batches)]
    walked = ev._gather_scored(ev.batches, hs)
    for a, b in zip(walked, ev.reference):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)

    fp8 = MethodConfig("fp8_static", "w8a8", bits=8, fmt="fp8", smooth_alpha=None, weight_granularity="tensor")
    data_path_states = None
    from calibx.runner import fit_all
    calib = [Example("c0", "math", tuple(range(2, 20)), 6)]
    states, *_ = fit_all(model, calib, [fp8], "think", 0, 64, seed=0)
    state = states["fp8_static"]
    before = [
        {g: {k: v.clone() for k, v in block[g].items()} for g in block}
        for block in state.blocks
    ]
    evaluate_probe(ev, fp8, state)
    after = state.blocks
    for i, block in enumerate(after):
        for g in GROUPS:
            assert torch.equal(block[g]["scale"], before[i][g]["scale"])
            assert torch.equal(block[g]["act_max"], before[i][g]["act_max"])
    probe = evaluate_probe(ev, fp8, state)
    assert [b["layer_type"] for b in probe["blocks"]] == model.layer_types()
    assert all(b["act_saturation"] is not None for b in probe["blocks"])


def test_modal_probe_defaults_and_file_config():
    assert DEFAULT_MODAL_GPU == "L40S"
    assert DEFAULT_MODAL_CPU == 4.0
    assert DEFAULT_MODAL_MEMORY_MIB == 32768
    assert DEFAULT_MODAL_TIMEOUT_S == 3600
    text = (ROOT / "modal_probes.py").read_text(encoding="utf-8")
    assert "gpu=GPU" in text
    assert "cpu=CPU" in text
    assert "memory=MEMORY_MIB" in text
    assert "timeout=TIMEOUT_S" in text
    assert "checkpoint=results_vol.commit" in text
