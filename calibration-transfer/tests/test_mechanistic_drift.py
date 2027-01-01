"""Offline unit tests for Stage 0 mechanistic drift analysis."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import torch

from scripts.mechanistic_drift import build_stage0_report, compare_tensors, write_outputs


def test_compare_tensors_identical_vector():
    a = torch.linspace(1.0, 100.0, 100)
    m = compare_tensors(a, a)
    assert not m["is_scalar"]
    assert not m["is_constant"]
    assert m["n_channels"] == 100
    assert m["topk_k"] == 1
    assert math.isclose(m["cosine"], 1.0, abs_tol=1e-12)
    assert m["rel_l2"] == 0.0
    assert m["topk_jaccard"] == 1.0
    assert m["topk_overlap_frac"] == 1.0
    assert m["topk_undefined_reason"] is None
    assert m["abs_log_ratio"] == 0.0


def test_compare_tensors_topk_jaccard_partial_overlap():
    # 200 channels -> k = ceil(0.01 * 200) = 2
    a = torch.zeros(200)
    b = torch.zeros(200)
    a[[10, 20]] = 5.0
    b[[20, 30]] = 5.0
    m = compare_tensors(a, b)
    assert m["topk_k"] == 2
    # intersection = {20} (1), union = {10, 20, 30} (3) -> Jaccard = 1/3, overlap = 1/2
    assert math.isclose(m["topk_jaccard"], 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(m["topk_overlap_frac"], 0.5, abs_tol=1e-12)
    assert math.isclose(m["cosine"], 0.5, abs_tol=1e-12)
    assert math.isclose(m["rel_l2"], 1.0, abs_tol=1e-12)


def test_compare_tensors_scalar_undefined_jaccard():
    a = torch.tensor(2.0)
    b = torch.tensor(4.0)
    m = compare_tensors(a, b)
    assert m["is_scalar"] is True
    assert m["n_channels"] == 1
    assert m["topk_k"] is None
    assert m["topk_jaccard"] is None
    assert m["topk_overlap_frac"] is None
    assert m["topk_undefined_reason"] == "scalar_act_max_no_channel_axis"
    assert m["cosine"] == 1.0
    assert m["cosine_note"] == "trivial_for_scalar"
    assert math.isclose(m["rel_l2"], 1.0, abs_tol=1e-12)
    assert math.isclose(m["abs_log_ratio"], math.log(2.0), abs_tol=1e-12)


def test_compare_tensors_constant_vector_undefined_jaccard():
    ones = torch.ones(128)
    m = compare_tensors(ones, ones)
    assert m["is_constant"] is True
    assert m["topk_jaccard"] is None
    assert m["topk_undefined_reason"] == "constant_vector_both"
    assert math.isclose(m["cosine"], 1.0, abs_tol=1e-12)
    assert m["rel_l2"] == 0.0


def test_build_stage0_report_distinguishes_artifacts_and_missing(tmp_path: Path):
    runs_root = tmp_path / "runs"
    cache_root = tmp_path / "cache"
    (cache_root / "pilot-01").mkdir(parents=True)
    (cache_root / "probe-p4-01" / "p4a").mkdir(parents=True)
    (cache_root / "probe-p4-01" / "p4b").mkdir(parents=True)
    (cache_root / "probe-p1-01").mkdir(parents=True)

    # Synthetic pilot-01 for f0 only (others missing should be reported, not crash).
    for who, mult in (("base", 1.0), ("sft", 1.1), ("dpo", 1.2), ("rlvr", 1.3)):
        v = torch.linspace(1.0, 100.0, 100) * mult
        stats_blocks = [{
            "qkv": {"n": 10, "mean_abs": v, "max_abs": v * 2.0, "seq_max": (v * 2.0)[None]},
            "o": {"n": 10, "mean_abs": v, "max_abs": v * 2.0, "seq_max": (v * 2.0)[None]},
            "gate_up": {"n": 10, "mean_abs": v, "max_abs": v * 2.0, "seq_max": (v * 2.0)[None]},
            "down": {"n": 10, "mean_abs": v, "max_abs": v * 2.0, "seq_max": (v * 2.0)[None]},
        }]
        torch.save(stats_blocks, cache_root / "pilot-01" / f"{who}__stats__f0.pt")
        awq_blocks = [{
            g: {"scale": v.pow(0.5), "alpha": torch.tensor(0.5), "curve": torch.zeros(4)}
            for g in ("qkv", "gate_up", "down")
        }]
        torch.save({"blocks": awq_blocks}, cache_root / "pilot-01" / f"{who}__awq_w4__f0.pt")
        fp8_blocks = [{
            g: {"scale": torch.ones(100), "act_max": torch.tensor(10.0 * mult)}
            for g in ("qkv", "o", "gate_up", "down")
        }]
        torch.save({"blocks": fp8_blocks}, cache_root / "pilot-01" / f"{who}__fp8_static__f0.pt")

    rows, report = build_stage0_report(runs_root, cache_root)
    kinds = {r["artifact_kind"] for r in rows}
    assert kinds == {
        "awq_salience_mean_abs",
        "awq_applied_scale",
        "fp8_act_scale_scalar",
        "fp8_proxy_max_abs_stats",
    }
    for r in rows:
        if r["artifact_kind"] == "fp8_act_scale_scalar":
            assert r["is_scalar"] is True
            assert r["topk_jaccard"] is None
            assert r["is_proxy"] is False
        elif r["artifact_kind"] == "fp8_proxy_max_abs_stats":
            assert r["is_scalar"] is False
            assert r["is_proxy"] is True
            assert r["topk_jaccard"] == 1.0
        elif r["artifact_kind"] == "awq_salience_mean_abs":
            assert r["is_proxy"] is False
            assert r["topk_jaccard"] == 1.0

    # Missing data notes should exist for missing fits and ProbeRunner __stats__.
    assert len(report["missing_data"]) > 0

    out_dir = tmp_path / "out"
    write_outputs(out_dir, rows, report)
    assert (out_dir / "per_layer_drift.csv").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "mechanistic_drift.json").is_file()
    with open(out_dir / "per_layer_drift.csv", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == len(rows)
    loaded = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert loaded["n_per_layer_rows"] == len(rows)
