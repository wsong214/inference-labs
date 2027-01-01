"""Synthetic-cell tests for calibx.analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from calibx.analysis import (
    contrast_from_matrix,
    decide,
    domain_balanced_mean,
    forecast,
    load_cells,
    main,
    needs_recovery,
    select_sets,
    stratified_bootstrap_sd,
    student_t_ppf,
    summarize,
    tau_of,
    write_report,
    _fits_needed,
    _per_fit_means,
)
from calibx.config import TINY


def _ex(eid, domain, kl, flip=0.0, margin=0.0):
    return {"id": eid, "domain": domain, "n": 8, "kl": float(kl),
            "flip": float(flip), "margin_delta": float(margin)}


def _examples(kl_math, kl_chat, n_math=4, n_chat=4, flip=0.0, margin=0.0, math_offset=0.0):
    out = []
    for i in range(n_math):
        out.append(_ex(f"m{i}", "math", kl_math + math_offset, flip, margin))
    for i in range(n_chat):
        out.append(_ex(f"c{i}", "chat", kl_chat, flip, margin))
    return out


def _cell(kind, method, source, fit, examples, *, status="ok", tag=None, blocks=None,
          local=None, local_ids=None, error=None, cell=None):
    return {
        "cell": cell or f"{kind}-{method}-{source}-{fit}-{tag}",
        "kind": kind,
        "method": method,
        "source": source,
        "fit": fit,
        "tag": tag,
        "blocks": blocks,
        "status": status,
        "error": error,
        "examples": examples,
        "local": local,
        "local_ids": local_ids or [],
        "seconds": 0.01,
    }


def _cfg(**kwargs):
    d = TINY.to_dict()
    d["n_fits"] = kwargs.pop("n_fits", 3)
    d["seed"] = kwargs.pop("seed", 0)
    d["n_random_sets"] = kwargs.pop("n_random_sets", 2)
    d["methods"] = kwargs.pop("methods", [
        {"name": "awq_w4", "kind": "awq", "bits": 4, "group_size": 16, "n_grid": 6,
         "search_tokens": 256, "scale_o_proj": False, "fmt": "int8", "smooth_alpha": 0.5,
         "smooth_groups": ["qkv", "gate_up"], "weight_granularity": "channel",
         "observer": "max", "damp": 0.01},
    ])
    d["sources"] = kwargs.pop("sources", ["near"])
    d["primary"] = kwargs.pop("primary", ["awq_w4", "near"])
    dec = dict(d["decision"])
    dec["n_boot"] = kwargs.pop("n_boot", 80)
    dec.update(kwargs.pop("decision", {}))
    d["decision"] = dec
    d.update(kwargs)
    return d


def _base_cells(*, native=0.010, transfer=0.0104, nocal=0.030, n_fits=3,
                selfcheck=None, corrupt=None, noise=1e-7, fit_jitter=0.0,
                penalty_jitter=0.0, n_math=4, n_chat=4, method="awq_w4", source="near"):
    """Paired synthetic cells. transfer/native/nocal are domain-balanced KL levels."""
    cells = []
    rng = np.random.default_rng(1)
    for k in range(n_fits):
        jitter = fit_jitter * (k - (n_fits - 1) / 2)
        pjit = penalty_jitter * (k - (n_fits - 1) / 2)
        n_kl = native + jitter
        t_kl = transfer + jitter + pjit
        cells.append(_cell("native", method, "t", k, _examples(n_kl, n_kl, n_math, n_chat)))
        cells.append(_cell("transfer", method, source, k, _examples(t_kl, t_kl, n_math, n_chat)))
    cells.append(_cell("nocal", method, "t", None, _examples(nocal, nocal, n_math, n_chat)))
    native0 = native + fit_jitter * (0 - (n_fits - 1) / 2)
    sc = native0 if selfcheck is None else selfcheck
    cells.append(_cell("selfcheck", method, "t", 0, _examples(sc, sc, n_math, n_chat)))
    cr = native0 + 0.02 if corrupt is None else corrupt
    cells.append(_cell("corrupt", method, "t", 0, _examples(cr, cr, n_math, n_chat)))
    cells.append(_cell("noise", None, None, None, _examples(noise, noise, n_math, n_chat)))
    _ = rng
    return cells


def _pair(summary, method="awq_w4", source="near"):
    for p in summary["pairs"]:
        if p["method"] == method and p["source"] == source:
            return p
    raise AssertionError("pair missing")


def _decision_summary(**overrides):
    s = {
        "n_fits_required": 3,
        "n_complete_pairs": 3,
        "needed_failed": False,
        "kind": "awq",
        "tau": 0.001,
        "native_mean": 0.01,
        "noise_mean": 1e-7,
        "selfcheck_missing": False,
        "selfcheck_abs_diff": 0.0,
        "corrupt_missing": False,
        "corrupt_minus_native": 0.02,
        "gain": {"estimate": 0.02},
        "penalty": {"estimate": 0.0002, "low": -0.0001, "high": 0.0005},
    }
    s.update(overrides)
    return s


def _attach_local(cells, n_blocks=8, hot=(0, 1)):
    ids = ["L0", "L1"]
    for c in cells:
        if c["kind"] not in ("native", "transfer") or c.get("fit") is None:
            continue
        native_loc = [[0.0] * n_blocks for _ in ids]
        transfer_loc = [[0.0] * n_blocks for _ in ids]
        if c["kind"] == "transfer":
            for row in transfer_loc:
                for b in hot:
                    row[b] = 1.0
            c["local"] = transfer_loc
        else:
            c["local"] = native_loc
        c["local_ids"] = ids
    return cells


# ---------------------------------------------------------------------------
# Unit stats
# ---------------------------------------------------------------------------

def test_analysis_does_not_import_torch():
    import calibx.analysis as analysis
    src = Path(analysis.__file__).read_text()
    assert "import torch" not in src
    assert "from torch" not in src
    assert "scipy" not in src
    assert getattr(analysis, "torch", None) is None


def test_student_t_quantile_matches_known_values():
    assert student_t_ppf(0.975, 1) == pytest.approx(12.7062047364, rel=1e-6)
    assert student_t_ppf(0.975, 3) == pytest.approx(3.18244630528, rel=1e-6)
    assert student_t_ppf(0.975, 30) == pytest.approx(2.0422724563, rel=1e-5)
    assert student_t_ppf(0.5, 5) == pytest.approx(0.0, abs=1e-12)


def test_domain_balancing_equal_domain_weight():
    examples = _examples(1.0, 0.0, n_math=10, n_chat=2)
    balanced = domain_balanced_mean(examples)
    unweighted = float(np.mean([e["kl"] for e in examples]))
    assert balanced == pytest.approx(0.5)
    assert unweighted == pytest.approx(10 / 12)
    assert balanced != pytest.approx(unweighted)


def test_vectorized_fit_means_match_domain_balancing():
    domains = ["math"] * 10 + ["chat"] * 2
    D = np.vstack([
        np.array([0.004] * 10 + [0.0] * 2),
        np.array([0.002] * 10 + [0.001] * 2),
    ])
    got = _per_fit_means(D, domains)
    assert got[0] == pytest.approx(0.002)
    fake = [{"id": str(j), "domain": domains[j], "kl": D[1, j]} for j in range(12)]
    assert got[1] == pytest.approx(domain_balanced_mean(fake))


def test_stratified_bootstrap_is_deterministic_and_positive():
    values = np.linspace(-0.002, 0.003, 12)
    domains = ["math"] * 6 + ["chat"] * 6
    a = stratified_bootstrap_sd(values, domains, 200, seed=7)
    b = stratified_bootstrap_sd(values, domains, 200, seed=7)
    assert a == pytest.approx(b)
    assert a > 0


def test_domain_balancing_in_penalty():
    cfg = _cfg()
    cells = []
    for k in range(3):
        native = _examples(0.01, 0.01, n_math=10, n_chat=2)
        # math penalty 0.004, chat penalty 0.000; unweighted would be 0.00333
        transfer = _examples(0.014, 0.010, n_math=10, n_chat=2)
        cells.append(_cell("native", "awq_w4", "t", k, native))
        cells.append(_cell("transfer", "awq_w4", "near", k, transfer))
    cells += [
        _cell("nocal", "awq_w4", None, None, _examples(0.03, 0.03, 10, 2)),
        _cell("selfcheck", "awq_w4", "t", 0, _examples(0.01, 0.01, 10, 2)),
        _cell("corrupt", "awq_w4", "t", 0, _examples(0.04, 0.04, 10, 2)),
        _cell("noise", None, None, None, _examples(1e-7, 1e-7, 10, 2)),
    ]
    p = _pair(summarize(cells, cfg))
    assert p["penalty"]["estimate"] == pytest.approx(0.002)
    assert p["per_domain_penalties"]["math"]["estimate"] == pytest.approx(0.004)
    assert p["per_domain_penalties"]["chat"]["estimate"] == pytest.approx(0.0)


def test_fit_variance_widens_interval():
    dec = {"confidence": 0.95, "n_boot": 60, "abs_tol": 0.001, "rel_tol": 0.1,
           "recover_frac": 0.25, "min_recovery": 0.5}
    domains = ["math"] * 6 + ["chat"] * 6
    # Same prompt-level column means; one matrix has identical fits, the other does not.
    base = np.linspace(-0.001, 0.001, 12)
    D_same = np.vstack([base, base, base])
    D_var = np.vstack([base - 0.004, base, base + 0.004])
    same = contrast_from_matrix(D_same, domains, dec, seed=0)
    var = contrast_from_matrix(D_var, domains, dec, seed=0)
    assert same["estimate"] == pytest.approx(var["estimate"])
    assert var["se_fit"] > same["se_fit"]
    assert (var["high"] - var["low"]) > (same["high"] - same["low"])
    # Prompt-only interval would miss the fit term.
    assert var["se"] > var["se_prompt"]


def test_single_fit_uses_prompt_se_and_flags():
    dec = {"confidence": 0.95, "n_boot": 40, "abs_tol": 0.001, "rel_tol": 0.1,
           "recover_frac": 0.25, "min_recovery": 0.5}
    D = np.array([[0.001, 0.002, 0.000, 0.0015]])
    domains = ["math", "math", "chat", "chat"]
    iv = contrast_from_matrix(D, domains, dec, seed=0)
    assert iv["single_fit"] is True
    assert iv["se_fit"] is None
    assert iv["se"] == pytest.approx(iv["se_prompt"])
    z = 1.95996398454
    assert iv["crit"] == pytest.approx(z, rel=1e-6)


def test_tau_uses_abs_and_relative():
    dec = {"abs_tol": 0.001, "rel_tol": 0.10}
    assert tau_of(0.005, dec) == pytest.approx(0.001)
    assert tau_of(0.020, dec) == pytest.approx(0.002)


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------

def test_each_verdict_reachable_from_cells():
    cfg = _cfg()
    # reuse_safe: tiny penalty, tight fits, large gain
    p = _pair(summarize(_base_cells(native=0.010, transfer=0.0102, nocal=0.030), cfg))
    assert p["verdict"] == "reuse_safe"
    assert p["penalty_verdict"] == "reuse_safe"

    # material: large penalty, no fit jitter so interval excludes 0 and estimate > tau
    p = _pair(summarize(_base_cells(native=0.010, transfer=0.016, nocal=0.030), cfg))
    assert p["verdict"] == "material"
    assert p["penalty_verdict"] == "material"
    assert needs_recovery(_base_cells(native=0.010, transfer=0.016, nocal=0.030), cfg, "awq_w4", "near")

    # low_value: native almost as bad as nocal
    p = _pair(summarize(_base_cells(native=0.0295, transfer=0.0296, nocal=0.030), cfg))
    assert p["verdict"] == "low_value"
    assert p["penalty_verdict"] == "reuse_safe"

    # invalid: selfcheck drift
    p = _pair(summarize(_base_cells(selfcheck=0.012), cfg))
    assert p["verdict"] == "invalid"

    # invalid: corrupt not worse than tau
    p = _pair(summarize(_base_cells(corrupt=0.0102), cfg))
    assert p["verdict"] == "invalid"

    # incomplete: drop fit 2
    cells = [c for c in _base_cells() if not (c["kind"] in ("native", "transfer") and c["fit"] == 2)]
    p = _pair(summarize(cells, cfg))
    assert p["verdict"] == "incomplete"
    assert p["penalty_verdict"] is None

    # inconclusive: penalty near tau with large fit jitter
    p = _pair(summarize(_base_cells(native=0.010, transfer=0.0112, nocal=0.030, penalty_jitter=0.004), cfg))
    assert p["verdict"] == "inconclusive"
    assert p["penalty_verdict"] == "inconclusive"
    assert "detectable" in p
    assert p["fits_needed"] is None or (3 <= p["fits_needed"] <= 100)


def test_verdict_order_incomplete_before_invalid():
    cfg = _cfg()
    cells = [c for c in _base_cells(selfcheck=0.05) if c["fit"] != 2 or c["kind"] not in ("native", "transfer")]
    p = _pair(summarize(cells, cfg))
    assert p["verdict"] == "incomplete"


def test_low_value_before_reuse_safe():
    # Tiny P would be reuse_safe, but G <= tau wins first.
    s = _decision_summary(
        gain={"estimate": 0.0004},
        penalty={"estimate": 0.0001, "low": 0.00005, "high": 0.0002},
        tau=0.001,
    )
    assert decide(s, {})["verdict"] == "low_value"


def test_low_value_before_corrupt_invalid():
    # Calibration buys nothing, so a weak corrupt control is low value, not a broken harness.
    s = _decision_summary(
        gain={"estimate": 0.0004},
        corrupt_minus_native=0.0001,
        penalty={"estimate": 0.0001, "low": 0.00005, "high": 0.0002},
        tau=0.001,
    )
    assert decide(s, {})["verdict"] == "low_value"


def test_selfcheck_invalid_before_low_value():
    s = _decision_summary(
        selfcheck_abs_diff=0.01,
        gain={"estimate": 0.0004},
        tau=0.001,
    )
    assert decide(s, {})["verdict"] == "invalid"


def test_selfcheck_tolerance_uses_native_floor():
    # 5e-6 is above 1e-6 but below 1e-3 * native_mean=1e-5.
    s = _decision_summary(selfcheck_abs_diff=5e-6, native_mean=0.01, noise_mean=1e-7)
    assert decide(s, {})["verdict"] == "reuse_safe"
    s = _decision_summary(selfcheck_abs_diff=2e-5, native_mean=0.01, noise_mean=1e-7)
    assert decide(s, {})["verdict"] == "invalid"


def test_decide_exhaustive_grid():
    dec = {"abs_tol": 0.001, "rel_tol": 0.1, "confidence": 0.95, "n_boot": 20,
           "recover_frac": 0.25, "min_recovery": 0.5}
    seen = set()
    grid_complete = [False, True]
    grid_failed = [False, True]
    grid_self_missing = [False, True]
    grid_self_bad = [False, True]
    grid_corrupt_missing = [False, True]
    grid_corrupt_weak = [False, True]
    grid_gain = [None, 0.0005, 0.02]
    penalties = [
        {"estimate": 0.0002, "low": -0.0001, "high": 0.0004},  # reuse_safe
        {"estimate": 0.0030, "low": 0.0020, "high": 0.0040},   # material
        {"estimate": 0.0012, "low": 0.0002, "high": 0.0022},   # inconclusive detectable
        {"estimate": 0.0008, "low": -0.0004, "high": 0.0020},  # inconclusive
        {"estimate": -0.0002, "low": -0.0006, "high": 0.0002}, # reuse_safe
    ]
    for complete in grid_complete:
        for failed in grid_failed:
            for sm in grid_self_missing:
                for sb in grid_self_bad:
                    for cm in grid_corrupt_missing:
                        for cw in grid_corrupt_weak:
                            for g in grid_gain:
                                for pen in penalties:
                                    s = _decision_summary(
                                        n_complete_pairs=3 if complete else 1,
                                        needed_failed=failed,
                                        selfcheck_missing=sm,
                                        selfcheck_abs_diff=0.01 if sb else 0.0,
                                        corrupt_missing=cm,
                                        corrupt_minus_native=0.0001 if cw else 0.02,
                                        gain=None if g is None else {"estimate": g},
                                        penalty=pen,
                                        tau=0.001,
                                    )
                                    v = decide(s, dec)["verdict"]
                                    assert v in (
                                        "incomplete", "invalid", "low_value",
                                        "reuse_safe", "material", "inconclusive",
                                    )
                                    seen.add(v)
                                    if (not complete) or failed:
                                        expect = "incomplete"
                                    elif sm or sb:
                                        expect = "invalid"
                                    elif g is not None and g <= 0.001:
                                        expect = "low_value"
                                    elif cm or cw:
                                        expect = "invalid"
                                    elif pen["high"] < 0.001:
                                        expect = "reuse_safe"
                                    elif pen["estimate"] > 0.001 and pen["low"] > 0:
                                        expect = "material"
                                    else:
                                        expect = "inconclusive"
                                    assert v == expect
    assert seen == {"incomplete", "invalid", "low_value", "reuse_safe", "material", "inconclusive"}


def test_w8a8_without_smoothing_skips_low_value_and_reports_vs_dynamic():
    methods = [{
        "name": "fp8_static", "kind": "w8a8", "bits": 8, "group_size": 128, "n_grid": 20,
        "search_tokens": 2048, "scale_o_proj": False, "fmt": "fp8", "smooth_alpha": None,
        "smooth_groups": ["qkv", "gate_up"], "weight_granularity": "tensor",
        "observer": "max", "damp": 0.01,
    }]
    cfg = _cfg(methods=methods, primary=["fp8_static", "near"])
    cells = []
    for k in range(3):
        cells.append(_cell("native", "fp8_static", "t", k, _examples(0.010, 0.010)))
        cells.append(_cell("transfer", "fp8_static", "near", k, _examples(0.0102, 0.0102)))
    cells += [
        _cell("nocal", "fp8_static", None, None, _examples(0.012, 0.012)),
        _cell("selfcheck", "fp8_static", "t", 0, _examples(0.010, 0.010)),
        _cell("corrupt", "fp8_static", "t", 0, _examples(0.030, 0.030)),
        _cell("noise", None, None, None, _examples(1e-7, 1e-7)),
    ]
    p = _pair(summarize(cells, cfg), method="fp8_static")
    assert p["gain"] is None
    assert p["vs_dynamic"]["estimate"] == pytest.approx(0.002)
    assert p["verdict"] == "reuse_safe"


def test_w8a8_smooth_gain_uses_nosmooth_paired_by_fit():
    methods = [{
        "name": "sq_int8", "kind": "w8a8", "bits": 8, "group_size": 128, "n_grid": 20,
        "search_tokens": 2048, "scale_o_proj": False, "fmt": "int8", "smooth_alpha": 0.5,
        "smooth_groups": ["qkv", "gate_up"], "weight_granularity": "channel",
        "observer": "max", "damp": 0.01,
    }]
    cfg = _cfg(methods=methods, primary=["sq_int8", "near"])
    cells = []
    for k in range(3):
        cells.append(_cell("native", "sq_int8", "t", k, _examples(0.010, 0.010)))
        cells.append(_cell("transfer", "sq_int8", "near", k, _examples(0.0102, 0.0102)))
        cells.append(_cell("nosmooth", "sq_int8", "t", k, _examples(0.025, 0.025)))
    cells += [
        _cell("selfcheck", "sq_int8", "t", 0, _examples(0.010, 0.010)),
        _cell("corrupt", "sq_int8", "t", 0, _examples(0.030, 0.030)),
        _cell("noise", None, None, None, _examples(1e-7, 1e-7)),
    ]
    p = _pair(summarize(cells, cfg), method="sq_int8")
    assert p["gain"]["estimate"] == pytest.approx(0.015)
    assert p["verdict"] == "reuse_safe"


def test_w8a8_smooth_small_gain_is_not_low_value():
    methods = [{
        "name": "sq_int8", "kind": "w8a8", "bits": 8, "group_size": 128, "n_grid": 20,
        "search_tokens": 2048, "scale_o_proj": False, "fmt": "int8", "smooth_alpha": 0.5,
        "smooth_groups": ["qkv", "gate_up"], "weight_granularity": "channel",
        "observer": "max", "damp": 0.01,
    }]
    cfg = _cfg(methods=methods, primary=["sq_int8", "near"])
    cells = []
    for k in range(3):
        cells.append(_cell("native", "sq_int8", "t", k, _examples(0.010, 0.010)))
        cells.append(_cell("transfer", "sq_int8", "near", k, _examples(0.0102, 0.0102)))
        cells.append(_cell("nosmooth", "sq_int8", "t", k, _examples(0.0104, 0.0104)))
    cells += [
        _cell("selfcheck", "sq_int8", "t", 0, _examples(0.010, 0.010)),
        _cell("corrupt", "sq_int8", "t", 0, _examples(0.030, 0.030)),
        _cell("noise", None, None, None, _examples(1e-7, 1e-7)),
    ]
    p = _pair(summarize(cells, cfg), method="sq_int8")
    assert p["gain"]["estimate"] == pytest.approx(0.0004)
    assert p["retained"] == pytest.approx(1.0 - 0.0002 / 0.0004)
    assert p["verdict"] == "reuse_safe"
    s = _decision_summary(kind="w8a8", gain={"estimate": 0.0004})
    assert decide(s, {})["verdict"] == "reuse_safe"


def test_needs_recovery_only_when_material():
    cfg = _cfg()
    safe = _base_cells(native=0.010, transfer=0.0102)
    bad = _base_cells(native=0.010, transfer=0.016)
    assert needs_recovery(safe, cfg, "awq_w4", "near") is False
    assert needs_recovery(bad, cfg, "awq_w4", "near") is True


def test_fits_needed_uses_estimate_gap_and_caps_at_100():
    # Material needs lower > 0, so the gap is the estimate itself.
    penalty = {
        "estimate": 0.003,
        "se_fit": 0.002,
        "se_prompt": 0.0001,
        "n_fits": 3,
    }
    k = _fits_needed(penalty, tau=0.001, confidence=0.95)
    assert k is not None and 4 <= k <= 100
    huge = {
        "estimate": 0.0011,
        "se_fit": 1.0,
        "se_prompt": 0.5,
        "n_fits": 3,
    }
    assert _fits_needed(huge, tau=0.001, confidence=0.95) is None


# ---------------------------------------------------------------------------
# Recovery selection
# ---------------------------------------------------------------------------

def _local_cells(n_blocks=8):
    """Fit 0 excess on last blocks; fit 1 and 2 excess on first blocks."""
    cells = []
    ids = ["L0", "L1"]
    for fit, hot in [(0, "last"), (1, "first"), (2, "first")]:
        native_loc, transfer_loc = [], []
        for _ in ids:
            n = np.zeros(n_blocks)
            t = np.zeros(n_blocks)
            if hot == "last":
                t[-2:] = 1.0
            else:
                t[:2] = 1.0
            native_loc.append(n.tolist())
            transfer_loc.append(t.tolist())
        cells.append(_cell("native", "awq_w4", "t", fit, _examples(0.01, 0.01),
                           local=native_loc, local_ids=ids))
        cells.append(_cell("transfer", "awq_w4", "near", fit, _examples(0.02, 0.02),
                           local=transfer_loc, local_ids=ids))
    return cells


def test_leave_one_out_selection_ignores_held_out_fit():
    cfg = _cfg(n_fits=3, decision={"recover_frac": 0.25})
    cells = _local_cells(8)
    # k = max(1, round(0.25*8)) = 2
    s0 = select_sets(cells, cfg, "awq_w4", "near", 0, 8)
    s1 = select_sets(cells, cfg, "awq_w4", "near", 1, 8)
    assert s0["xfit"] == [0, 1]  # other fits point at first blocks; held-out fit 0 wants last
    assert s1["xfit"] == [0, 1] or s1["xfit"] == [6, 7]
    # Fit 1 held out: remaining fits are 0 (last) and 2 (first). Mean excess ties or mixes.
    # Fit 0 held out must ignore fit 0's last-block excess.
    assert 6 not in s0["xfit"] and 7 not in s0["xfit"]
    assert s0["first"] == [0, 1]
    assert s0["last"] == [6, 7]
    assert s0["uniform"] == sorted(s0["uniform"])
    assert s0["random0"] == sorted(s0["random0"])
    assert len(s0["random0"]) == 2
    # Deterministic random tags
    s0b = select_sets(cells, cfg, "awq_w4", "near", 0, 8)
    assert s0b["random0"] == s0["random0"]
    assert s0b["random1"] == s0["random1"]
    assert "_cross_fitted" not in s0


def test_single_fit_xfit_is_not_cross_fitted_but_ranks_that_fit():
    cfg = _cfg(n_fits=1, decision={"recover_frac": 0.25})
    cells = []
    ids = ["L0"]
    n = [0.0] * 8
    t = [0.0] * 8
    t[6] = 2.0
    t[7] = 1.5
    cells.append(_cell("native", "awq_w4", "t", 0, _examples(0.01, 0.01), local=[n], local_ids=ids))
    cells.append(_cell("transfer", "awq_w4", "near", 0, _examples(0.02, 0.02), local=[t], local_ids=ids))
    s = select_sets(cells, cfg, "awq_w4", "near", 0, 8)
    assert s["xfit"] == [6, 7]


def test_recovery_metrics_and_concentration():
    cfg = _cfg(n_fits=3, n_boot=40)
    cells = _base_cells(native=0.010, transfer=0.020, nocal=0.040)
    # attach local + hybrids
    ids = ["L0", "L1"]
    n_blocks = 8
    extra = []
    for fit in range(3):
        native_loc = [[0.0] * n_blocks for _ in ids]
        transfer_loc = [[0.0] * n_blocks for _ in ids]
        for row in transfer_loc:
            row[0] = 1.0
            row[1] = 0.8
        # mutate existing native/transfer
        for c in cells:
            if c["kind"] == "native" and c["fit"] == fit:
                c["local"] = native_loc
                c["local_ids"] = ids
            if c["kind"] == "transfer" and c["fit"] == fit:
                c["local"] = transfer_loc
                c["local_ids"] = ids
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.012, 0.012),
                           tag="xfit", blocks=[0, 1]))
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.018, 0.018),
                           tag="first", blocks=[0, 1]))
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.019, 0.019),
                           tag="last", blocks=[6, 7]))
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.0185, 0.0185),
                           tag="uniform", blocks=[0, 7]))
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.019, 0.019),
                           tag="random0", blocks=[3, 5]))
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.0192, 0.0192),
                           tag="random1", blocks=[2, 4]))
        extra.append(_cell("cheap", "awq_w4", None, fit, _examples(0.0103, 0.0103)))
    cells.extend(extra)
    p = _pair(summarize(cells, cfg))
    rec = p["recovery"]
    x = rec["by_tag"]["xfit"]
    # R = (0.020-0.012)/(0.020-0.010) = 0.8
    assert x["R"] == pytest.approx(0.8)
    assert x["improvement"]["estimate"] == pytest.approx(0.008)
    assert x["residual"]["estimate"] == pytest.approx(0.002)
    assert rec["concentration"]["mean"] == pytest.approx(1.0)
    assert p["concentration"]["mean"] == pytest.approx(1.0)
    assert p["n_blocks"] == 8
    assert rec["verdict"] in ("selective_promising", "fixed_policy", "not_localized")
    # cheap residual 0.0003, tau = max(0.001, 0.1*0.01)=0.001; upper should be near 0.0003
    assert rec["cheap"]["residual"]["estimate"] == pytest.approx(0.0003)


def test_n_blocks_from_local_not_hybrid_index():
    cfg = _cfg(n_fits=3, n_boot=40)
    cells = _attach_local(_base_cells(native=0.010, transfer=0.020, nocal=0.040), n_blocks=8)
    extra = []
    for fit in range(3):
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.012, 0.012),
                           tag="xfit", blocks=[0, 1]))
    cells.extend(extra)
    p = _pair(summarize(cells, cfg))
    assert p["n_blocks"] == 8
    assert p["recovery"]["n_blocks"] == 8


def test_concentration_without_recovery_and_no_recovery_without_hybrids():
    cfg = _cfg(n_fits=3, n_boot=40)
    cells = _attach_local(_base_cells(native=0.010, transfer=0.0102), n_blocks=8)
    cells.append(_cell("cheap", "awq_w4", None, 0, _examples(0.0103, 0.0103)))
    p = _pair(summarize(cells, cfg))
    assert p["recovery"] is None
    assert p["concentration"]["mean"] == pytest.approx(1.0)
    assert p["n_blocks"] == 8


def test_r_unreliable_when_penalty_interval_includes_zero():
    cfg = _cfg(n_fits=3, n_boot=40)
    cells = _base_cells(native=0.010, transfer=0.010, nocal=0.040)
    extra = []
    for fit in range(3):
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.010, 0.010),
                           tag="xfit", blocks=[0, 1]))
    cells.extend(extra)
    p = _pair(summarize(cells, cfg))
    assert p["recovery"]["by_tag"]["xfit"]["R_unreliable"] is True


def test_r_unreliable_when_denominator_lower_bound_not_positive():
    cfg = _cfg(n_fits=3, n_boot=40)
    cells = _base_cells(native=0.012, transfer=0.010, nocal=0.040)
    extra = []
    for fit in range(3):
        extra.append(_cell("hybrid", "awq_w4", "near", fit, _examples(0.011, 0.011),
                           tag="xfit", blocks=[0, 1]))
    cells.extend(extra)
    p = _pair(summarize(cells, cfg))
    rec = p["recovery"]["by_tag"]["xfit"]
    assert rec["denominator"]["low"] <= 0
    assert rec["R_unreliable"] is True


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def test_load_cells_and_write_report(tmp_path: Path):
    cfg = _cfg()
    run = tmp_path / "run"
    (run / "cells").mkdir(parents=True)
    (run / "drift").mkdir()
    cells = _base_cells(native=0.010, transfer=0.0102)
    cells.append(_cell("shift", None, "near", None, _examples(0.05, 0.04)))
    cells.append(_cell("native", "awq_w4", "t", 9, None, status="failed",
                       error="Traceback (most recent call last):\n  File x\nRuntimeError: boom",
                       cell="failed-native"))
    # failed cell with no examples
    cells[-1]["examples"] = None
    for i, c in enumerate(cells):
        (run / "cells" / f"{i:03d}.json").write_text(json.dumps(c))
    manifest = {
        "run_id": "synth",
        "config": cfg,
        "fingerprint": "abc",
        "source_hash": "def",
        "env": {},
        "status": "complete",
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "timing.jsonl").write_text(
        json.dumps({"stage": "eval", "method": "awq_w4", "source": "near", "fit": 0, "seconds": 1.5}) + "\n"
        + json.dumps({"stage": "fit", "method": "awq_w4", "source": "near", "fit": 0, "seconds": 0.5}) + "\n"
    )
    (run / "drift" / "w.json").write_text(json.dumps({
        "kind": "weight", "source": "near", "method": None, "fit": None, "baseline": False,
        "data": {"rel_l2": 0.02, "rel_mean": 0.02, "nested": {"max": 0.1}, "skip_list": [1, 2]},
    }))
    (run / "drift" / "stats_near_f0.json").write_text(json.dumps({
        "kind": "stats", "source": "near", "method": None, "fit": 0, "baseline": False,
        "data": {"median_mean_abs": 0.04, "median_max_abs": 0.05},
    }))
    (run / "drift" / "stats_near_f1.json").write_text(json.dumps({
        "kind": "stats", "source": "near", "method": None, "fit": 1, "baseline": False,
        "data": {"median_mean_abs": 0.06, "median_max_abs": 0.07},
    }))
    (run / "drift" / "stats_t_f0.json").write_text(json.dumps({
        "kind": "stats", "source": "t", "method": None, "fit": 0, "baseline": True,
        "data": {"median_mean_abs": 0.02, "median_max_abs": 0.03},
    }))
    (run / "drift" / "state_near_f0.json").write_text(json.dumps({
        "kind": "state", "source": "near", "method": "awq_w4", "fit": 0, "baseline": False,
        "data": {"frac_alpha_changed": 0.2, "regret": 0.01, "mean_abs_alpha_diff": 0.03},
    }))
    (run / "drift" / "state_t_f0.json").write_text(json.dumps({
        "kind": "state", "source": "t", "method": "awq_w4", "fit": 0, "baseline": True,
        "data": {"frac_alpha_changed": 0.4, "regret": 0.02, "mean_abs_alpha_diff": 0.05},
    }))
    loaded = load_cells(run)
    assert len(loaded) == len(cells)
    summary = write_report(run)
    raw = (run / "summary.json").read_text()
    parsed = json.loads(raw)
    assert "NaN" not in raw and "Infinity" not in raw
    json.dumps(parsed, allow_nan=False)
    report = (run / "report.md").read_text()
    assert "simulated quantization" in report.lower()
    assert "synth" in report
    assert "complete" in report
    assert "tiny" in report
    assert "primary" in report
    assert "awq_w4" in report
    assert "## Overview" in report
    assert "penalty %" in report
    assert "RuntimeError: boom" in report
    assert summary["timing"]["total_seconds"] == pytest.approx(2.0)
    weight = next(r for r in summary["drift"] if r["kind"] == "weight")
    assert weight["scalars"]["rel_mean"] == pytest.approx(0.02)
    pair = parsed["pairs"][0]
    assert pair["drift_ratio"]["stats_median_mean_abs"] == pytest.approx(0.05 / 0.02)
    assert pair["drift_ratio"]["frac_alpha_changed"] == pytest.approx(0.2 / 0.4)
    assert pair["drift_ratio"]["regret"] == pytest.approx(0.01 / 0.02)
    assert any(f["cell"] == "failed-native" for f in summary["failed"])
    assert parsed["simulated_quantization"] is True
    assert math.isfinite(parsed["pairs"][0]["tau"])
    # Compact report uses 3 significant digits.
    assert "0.0100" not in report


def _write_smoke_run(run: Path, cfg: dict):
    (run / "cells").mkdir(parents=True)
    cells = _base_cells()
    for i, c in enumerate(cells):
        (run / "cells" / f"{i:03d}.json").write_text(json.dumps(c))
    (run / "manifest.json").write_text(json.dumps({
        "run_id": "smoke", "config": cfg, "status": "complete",
    }))
    data = {
        "payload": {
            "calib": [[{"id": f"c{k}", "domain": "math", "ids": list(range(100)), "n_prompt": 0}]
                      for k in range(cfg["n_fits"])],
            "eval": (
                [{"id": f"e{i}", "domain": "math", "ids": list(range(20)), "n_prompt": 8} for i in range(4)]
                + [{"id": f"o{i}", "domain": "onpolicy_math", "ids": list(range(16)), "n_prompt": 8}
                   for i in range(2)]
            ),
        }
    }
    (run / "data.json").write_text(json.dumps(data))
    rows = [
        {"stage": "load", "seconds": 2.0},
        {"stage": "load", "seconds": 2.0},
        {"stage": "onpolicy", "seconds": 1.0},
        {"stage": "collect_stats", "seconds": 3.0},
        {"stage": "fit", "method": "awq_w4", "seconds": 1.5},
        {"stage": "eval:native", "seconds": 0.4},
        {"stage": "eval:transfer", "seconds": 0.4},
        {"stage": "eval:nocal", "seconds": 0.3},
        {"stage": "eval:selfcheck", "seconds": 0.3},
        {"stage": "eval:corrupt", "seconds": 0.3},
        {"stage": "eval:shift", "seconds": 0.2},
        {"stage": "eval:noise", "seconds": 0.1},
        {"stage": "eval:hybrid", "seconds": 0.5},
        {"stage": "eval:cheap", "seconds": 0.4},
        {"stage": "cheap_fit", "seconds": 0.6},
        {"stage": "weight_drift", "seconds": 0.2},
    ]
    (run / "timing.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_forecast_scales_and_excludes_recovery(tmp_path: Path):
    cfg = _cfg()
    run = tmp_path / "smoke"
    _write_smoke_run(run, cfg)
    same = forecast(run, cfg)
    assert same["excluded_recovery_from_base"] is True
    assert same["gpu_seconds"] > 0
    assert same["cost_usd"] == pytest.approx(same["gpu_seconds"] / 3600.0 * cfg["usd_per_hour"])
    assert "eval:hybrid" not in same["by_stage"]
    assert same["recovery_per_pair"]
    rec = same["recovery_per_pair"][0]
    assert rec["seconds"] > 0

    bigger = dict(cfg)
    bigger["calib_tokens_per_domain"] = cfg["calib_tokens_per_domain"] * 2
    bigger["n_fits"] = cfg["n_fits"]
    scaled = forecast(run, bigger)
    assert scaled["by_stage"]["collect_stats"] == pytest.approx(2.0 * same["by_stage"]["collect_stats"])
    assert scaled["by_stage"]["fit"] == pytest.approx(2.0 * same["by_stage"]["fit"])

    more_eval = dict(cfg)
    more_eval["eval_per_domain"] = cfg["eval_per_domain"] * 2
    ev = forecast(run, more_eval)
    assert ev["by_stage"]["eval:native"] > same["by_stage"]["eval:native"]


def test_cli_forecast_flag(tmp_path: Path, capsys):
    cfg = _cfg()
    run = tmp_path / "smoke"
    _write_smoke_run(run, cfg)
    rc = main([str(run), "--forecast", "tiny"])
    assert rc == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert "gpu_seconds" in parsed
    assert (run / "report.md").is_file()
