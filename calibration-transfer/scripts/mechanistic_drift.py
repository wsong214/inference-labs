"""Stage 0 mechanistic drift analysis on saved AWQ and FP8 calibration caches.

Computes per-layer (block x group) metrics across model transitions:
  - cosine similarity
  - relative L2 distance: ||b - a||_2 / ||a||_2
  - top-1% outlier-channel Jaccard (k = max(1, ceil(0.01 * C)))
    plus top-1% overlap fraction (|A & B| / k, matching calibx.drift._topk_overlap)
  - absolute log ratio (scalar or channel median)

Strictly distinguishes:
  1. awq_salience_mean_abs   -- true AWQ salience vector (GroupStats.mean_abs) from __stats__.pt
  2. awq_applied_scale       -- AWQ applied scale vector (scale = f(mean_abs, alpha)) from __awq_w4__.pt
  3. fp8_act_scale_scalar    -- saved static FP8 scalar act_max (top-1% Jaccard UNDEFINED)
  4. fp8_proxy_max_abs_stats -- explicit proxy: saved per-channel GroupStats.max_abs from __stats__.pt

Missing artifacts (e.g. ProbeRunner omitting __stats__.pt or probe-p1-01 omitting dpo)
are recorded explicitly in the output JSON with reasons and never fabricated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import torch

EPS = 1e-12
GROUPS = ("qkv", "o", "gate_up", "down")

CSV_FIELDS = [
    "run",
    "family",
    "transition",
    "src",
    "tgt",
    "fit",
    "block",
    "layer_type",
    "group",
    "artifact_kind",
    "source_file_src",
    "source_file_tgt",
    "is_proxy",
    "is_scalar",
    "is_constant",
    "n_channels",
    "topk_k",
    "cosine",
    "cosine_note",
    "rel_l2",
    "topk_jaccard",
    "topk_overlap_frac",
    "topk_undefined_reason",
    "abs_log_ratio",
    "alpha_src",
    "alpha_tgt",
    "alpha_changed",
    "src_norm",
    "tgt_norm",
]


def _median(vals: list[float]) -> float | None:
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).median().item())


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).quantile(q).item())


def _is_constant(t: torch.Tensor) -> bool:
    if t.numel() <= 1:
        return False
    return bool((t.max() - t.min()).item() == 0.0)


def compare_tensors(a: torch.Tensor, b: torch.Tensor, *, eps: float = EPS) -> dict[str, Any]:
    """Compute cosine, relative L2, top-1% Jaccard, and abs log ratio from src `a` to tgt `b`."""
    fa = a.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    fb = b.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    if fa.shape != fb.shape:
        raise ValueError(f"shape mismatch: {tuple(fa.shape)} vs {tuple(fb.shape)}")

    n = int(fa.numel())
    src_norm = float(torch.linalg.vector_norm(fa).item())
    tgt_norm = float(torch.linalg.vector_norm(fb).item())
    diff_norm = float(torch.linalg.vector_norm(fb - fa).item())

    rel_l2: float | None = None
    if src_norm > 0.0:
        rel_l2 = diff_norm / src_norm

    cosine: float | None = None
    cosine_note: str | None = None
    if src_norm > 0.0 and tgt_norm > 0.0:
        raw_cos = float(torch.dot(fa, fb).item() / (src_norm * tgt_norm))
        cosine = max(-1.0, min(1.0, raw_cos))

    is_scalar = n == 1
    const_a = _is_constant(fa)
    const_b = _is_constant(fb)
    is_constant = const_a or const_b

    topk_k: int | None = None
    topk_jaccard: float | None = None
    topk_overlap_frac: float | None = None
    topk_undefined_reason: str | None = None

    if is_scalar:
        cosine_note = "trivial_for_scalar"
        topk_undefined_reason = "scalar_act_max_no_channel_axis"
        abs_log_ratio = float(abs(math.log(max(float(fb.item()), eps) / max(float(fa.item()), eps))))
    else:
        ratio = (fb.clamp(min=eps) / fa.clamp(min=eps)).log().abs()
        abs_log_ratio = float(ratio.median().item())
        if const_a and const_b:
            topk_undefined_reason = "constant_vector_both"
            cosine_note = "constant_vector"
        elif const_a or const_b:
            topk_undefined_reason = "constant_vector_one_side"
        else:
            topk_k = max(1, math.ceil(0.01 * n))
            ia = set(torch.topk(fa, topk_k).indices.tolist())
            ib = set(torch.topk(fb, topk_k).indices.tolist())
            inter = len(ia & ib)
            union = len(ia | ib)
            topk_jaccard = inter / union if union else None
            topk_overlap_frac = inter / topk_k

    return {
        "is_scalar": is_scalar,
        "is_constant": is_constant,
        "n_channels": n,
        "topk_k": topk_k,
        "cosine": cosine,
        "cosine_note": cosine_note,
        "rel_l2": rel_l2,
        "topk_jaccard": topk_jaccard,
        "topk_overlap_frac": topk_overlap_frac,
        "topk_undefined_reason": topk_undefined_reason,
        "abs_log_ratio": abs_log_ratio,
        "src_norm": src_norm,
        "tgt_norm": tgt_norm,
    }


def _load_pt(path: Path) -> Any:
    return torch.load(path, map_location="cpu", weights_only=True)


def _layer_types_for_run(run_dir: Path | None, n_blocks: int) -> list[str]:
    if run_dir is not None:
        mp = run_dir / "manifest.json"
        if mp.is_file():
            m = json.loads(mp.read_text(encoding="utf-8"))
            lt = (m.get("env") or {}).get("layer_types")
            if isinstance(lt, list) and len(lt) == n_blocks:
                return [str(x) for x in lt]
    return ["full_attention"] * n_blocks


def _emit_row(
    *,
    run: str,
    family: str,
    src: str,
    tgt: str,
    fit: int,
    block: int,
    layer_type: str,
    group: str,
    artifact_kind: str,
    source_file_src: str,
    source_file_tgt: str,
    is_proxy: bool,
    metrics: dict[str, Any],
    alpha_src: float | None = None,
    alpha_tgt: float | None = None,
) -> dict[str, Any]:
    alpha_changed = None
    if alpha_src is not None and alpha_tgt is not None:
        alpha_changed = bool(alpha_src != alpha_tgt)
    return {
        "run": run,
        "family": family,
        "transition": f"{src}->{tgt}",
        "src": src,
        "tgt": tgt,
        "fit": fit,
        "block": block,
        "layer_type": layer_type,
        "group": group,
        "artifact_kind": artifact_kind,
        "source_file_src": source_file_src,
        "source_file_tgt": source_file_tgt,
        "is_proxy": is_proxy,
        **metrics,
        "alpha_src": alpha_src,
        "alpha_tgt": alpha_tgt,
        "alpha_changed": alpha_changed,
    }


def _collect_run_pairs(
    *,
    run: str,
    family: str,
    cache_dir: Path,
    run_dir: Path | None,
    transitions: list[tuple[str, str]],
    fits: list[int],
    check_awq: bool,
    check_fp8: bool,
    check_stats: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    def _rec_missing(src: str, tgt: str, artifact_kind: str, reason: str, fits_list: list[int]) -> None:
        missing.append({
            "run": run,
            "family": family,
            "transition": f"{src}->{tgt}",
            "artifact_kind": artifact_kind,
            "fits": fits_list,
            "reason": reason,
        })

    for src, tgt in transitions:
        # 1. AWQ applied scale (__awq_w4__)
        if check_awq:
            for f in fits:
                ps = cache_dir / f"{src}__awq_w4__f{f}.pt"
                pt = cache_dir / f"{tgt}__awq_w4__f{f}.pt"
                if not (ps.is_file() and pt.is_file()):
                    _rec_missing(src, tgt, "awq_applied_scale", f"missing file: {ps.name} or {pt.name}", [f])
                    continue
                sa = _load_pt(ps)["blocks"]
                sb = _load_pt(pt)["blocks"]
                ltypes = _layer_types_for_run(run_dir, len(sa))
                for i, (ba, bb) in enumerate(zip(sa, sb)):
                    for g in GROUPS:
                        if g not in ba or g not in bb:
                            continue
                        va, vb = ba[g], bb[g]
                        m = compare_tensors(va["scale"], vb["scale"])
                        a_src = float(va["alpha"].item()) if "alpha" in va else None
                        a_tgt = float(vb["alpha"].item()) if "alpha" in vb else None
                        rows.append(_emit_row(
                            run=run, family=family, src=src, tgt=tgt, fit=f,
                            block=i, layer_type=ltypes[i], group=g,
                            artifact_kind="awq_applied_scale",
                            source_file_src=ps.name, source_file_tgt=pt.name,
                            is_proxy=False, metrics=m, alpha_src=a_src, alpha_tgt=a_tgt,
                        ))

        # 2. FP8 static scalar act_max (__fp8_static__)
        if check_fp8:
            for f in fits:
                ps = cache_dir / f"{src}__fp8_static__f{f}.pt"
                pt = cache_dir / f"{tgt}__fp8_static__f{f}.pt"
                if not (ps.is_file() and pt.is_file()):
                    _rec_missing(src, tgt, "fp8_act_scale_scalar", f"missing file: {ps.name} or {pt.name}", [f])
                    continue
                sa = _load_pt(ps)["blocks"]
                sb = _load_pt(pt)["blocks"]
                ltypes = _layer_types_for_run(run_dir, len(sa))
                for i, (ba, bb) in enumerate(zip(sa, sb)):
                    for g in GROUPS:
                        if g not in ba or g not in bb:
                            continue
                        m = compare_tensors(ba[g]["act_max"], bb[g]["act_max"])
                        rows.append(_emit_row(
                            run=run, family=family, src=src, tgt=tgt, fit=f,
                            block=i, layer_type=ltypes[i], group=g,
                            artifact_kind="fp8_act_scale_scalar",
                            source_file_src=ps.name, source_file_tgt=pt.name,
                            is_proxy=False, metrics=m,
                        ))

        # 3. Saved GroupStats (__stats__): true AWQ salience (mean_abs) + FP8 per-channel max proxy (max_abs)
        if check_stats:
            for f in fits:
                ps = cache_dir / f"{src}__stats__f{f}.pt"
                pt = cache_dir / f"{tgt}__stats__f{f}.pt"
                if not (ps.is_file() and pt.is_file()):
                    _rec_missing(
                        src, tgt, "awq_salience_mean_abs",
                        f"missing __stats__ cache ({ps.name} or {pt.name})", [f],
                    )
                    _rec_missing(
                        src, tgt, "fp8_proxy_max_abs_stats",
                        f"missing __stats__ cache ({ps.name} or {pt.name})", [f],
                    )
                    continue
                sa = _load_pt(ps)
                sb = _load_pt(pt)
                ltypes = _layer_types_for_run(run_dir, len(sa))
                for i, (ba, bb) in enumerate(zip(sa, sb)):
                    for g in GROUPS:
                        if g not in ba or g not in bb:
                            continue
                        m_mean = compare_tensors(ba[g]["mean_abs"], bb[g]["mean_abs"])
                        rows.append(_emit_row(
                            run=run, family=family, src=src, tgt=tgt, fit=f,
                            block=i, layer_type=ltypes[i], group=g,
                            artifact_kind="awq_salience_mean_abs",
                            source_file_src=ps.name, source_file_tgt=pt.name,
                            is_proxy=False, metrics=m_mean,
                        ))
                        m_max = compare_tensors(ba[g]["max_abs"], bb[g]["max_abs"])
                        rows.append(_emit_row(
                            run=run, family=family, src=src, tgt=tgt, fit=f,
                            block=i, layer_type=ltypes[i], group=g,
                            artifact_kind="fp8_proxy_max_abs_stats",
                            source_file_src=ps.name, source_file_tgt=pt.name,
                            is_proxy=True, metrics=m_max,
                        ))

    return rows, missing


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["run"], r["family"], r["transition"], r["artifact_kind"])
        buckets.setdefault(key, []).append(r)

    summaries = []
    for (run, family, transition, artifact_kind), items in sorted(buckets.items()):
        cos_vals = [r["cosine"] for r in items if r["cosine"] is not None]
        l2_vals = [r["rel_l2"] for r in items if r["rel_l2"] is not None]
        jac_vals = [r["topk_jaccard"] for r in items if r["topk_jaccard"] is not None]
        ov_vals = [r["topk_overlap_frac"] for r in items if r["topk_overlap_frac"] is not None]
        log_vals = [r["abs_log_ratio"] for r in items if r["abs_log_ratio"] is not None]
        n_scalar = sum(1 for r in items if r["is_scalar"])
        n_const = sum(1 for r in items if r["is_constant"])
        n_alpha_changed = sum(1 for r in items if r["alpha_changed"] is True)
        n_alpha_total = sum(1 for r in items if r["alpha_changed"] is not None)
        n_alpha_both_zero = sum(
            1 for r in items if r["alpha_src"] == 0.0 and r["alpha_tgt"] == 0.0
        )

        # Group medians for quick inspection.
        per_group: dict[str, dict[str, Any]] = {}
        for g in GROUPS:
            g_items = [r for r in items if r["group"] == g]
            if not g_items:
                continue
            gc = [r["cosine"] for r in g_items if r["cosine"] is not None]
            gl = [r["rel_l2"] for r in g_items if r["rel_l2"] is not None]
            gj = [r["topk_jaccard"] for r in g_items if r["topk_jaccard"] is not None]
            gr = [r["abs_log_ratio"] for r in g_items if r["abs_log_ratio"] is not None]
            per_group[g] = {
                "n": len(g_items),
                "median_cosine": _median(gc),
                "min_cosine": min(gc) if gc else None,
                "median_rel_l2": _median(gl),
                "p90_rel_l2": _quantile(gl, 0.9),
                "max_rel_l2": max(gl) if gl else None,
                "median_topk_jaccard": _median(gj),
                "min_topk_jaccard": min(gj) if gj else None,
                "n_topk_defined": len(gj),
                "median_abs_log_ratio": _median(gr),
            }

        summaries.append({
            "run": run,
            "family": family,
            "transition": transition,
            "artifact_kind": artifact_kind,
            "is_proxy": bool(items[0]["is_proxy"]),
            "n_rows": len(items),
            "n_fits": len({r["fit"] for r in items}),
            "n_blocks": len({r["block"] for r in items}),
            "n_scalar_rows": n_scalar,
            "n_constant_rows": n_const,
            "n_topk_defined": len(jac_vals),
            "cosine_median": _median(cos_vals),
            "cosine_p10": _quantile(cos_vals, 0.1),
            "cosine_min": min(cos_vals) if cos_vals else None,
            "rel_l2_median": _median(l2_vals),
            "rel_l2_p90": _quantile(l2_vals, 0.9),
            "rel_l2_max": max(l2_vals) if l2_vals else None,
            "topk_jaccard_median": _median(jac_vals),
            "topk_jaccard_p10": _quantile(jac_vals, 0.1),
            "topk_jaccard_min": min(jac_vals) if jac_vals else None,
            "topk_overlap_frac_median": _median(ov_vals),
            "abs_log_ratio_median": _median(log_vals),
            "abs_log_ratio_p90": _quantile(log_vals, 0.9),
            "abs_log_ratio_max": max(log_vals) if log_vals else None,
            "frac_alpha_changed": (n_alpha_changed / n_alpha_total) if n_alpha_total else None,
            "n_alpha_both_zero": n_alpha_both_zero if n_alpha_total else None,
            "per_group": per_group,
        })
    return summaries


def build_stage0_report(runs_root: Path, cache_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    specs = [
        {
            "run": "pilot-01",
            "family": "tulu3_8b",
            "cache_dir": cache_root / "pilot-01",
            "run_dir": runs_root / "pilot-01",
            "transitions": [
                ("base", "sft"),
                ("sft", "dpo"),
                ("dpo", "rlvr"),
                ("base", "rlvr"),
                ("sft", "rlvr"),
            ],
            "fits": [0, 1, 2, 3],
            "check_awq": True,
            "check_fp8": True,
            "check_stats": True,
            "extra_missing": [
                {
                    "run": "pilot-01",
                    "family": "tulu3_8b",
                    "transition": "all",
                    "artifact_kind": "awq_applied_scale",
                    "group": "o",
                    "reason": "scale_o_proj=False in pilot-01 awq_w4 config; o_proj is not scaled by AWQ",
                }
            ],
        },
        {
            "run": "probe-p1-01",
            "family": "tulu3_8b",
            "cache_dir": cache_root / "probe-p1-01",
            "run_dir": runs_root / "probe-p1-01",
            "transitions": [
                ("base", "sft"),
                ("sft", "rlvr"),
                ("base", "rlvr"),
            ],
            "fits": [0, 1],
            "check_awq": False,
            "check_fp8": True,
            "check_stats": False,
            "extra_missing": [
                {
                    "run": "probe-p1-01",
                    "family": "tulu3_8b",
                    "transition": "sft->dpo, dpo->rlvr",
                    "artifact_kind": "all",
                    "reason": "probe-p1-01 only evaluates base, sft, rlvr (dpo checkpoint not included in P1)",
                },
                {
                    "run": "probe-p1-01",
                    "family": "tulu3_8b",
                    "transition": "all",
                    "artifact_kind": "awq_applied_scale, awq_salience_mean_abs",
                    "reason": "probe-p1-01 is FP8-static only (no awq_w4 method)",
                },
                {
                    "run": "probe-p1-01",
                    "family": "tulu3_8b",
                    "transition": "all",
                    "artifact_kind": "fp8_proxy_max_abs_stats",
                    "reason": "ProbeRunner does not save __stats__ cache files (only CalibState .pt files)",
                },
            ],
        },
        {
            "run": "probe-p4-01/p4a",
            "family": "olmo3_7b_think",
            "cache_dir": cache_root / "probe-p4-01" / "p4a",
            "run_dir": runs_root / "probe-p4-01" / "p4a",
            "transitions": [("base", "think")],
            "fits": [0, 1],
            "check_awq": True,
            "check_fp8": False,
            "check_stats": False,
            "extra_missing": [
                {
                    "run": "probe-p4-01/p4a",
                    "family": "olmo3_7b_think",
                    "transition": "base->think",
                    "artifact_kind": "awq_salience_mean_abs",
                    "reason": "ProbeRunner does not save __stats__ cache files; only awq_applied_scale (scale, alpha, curve) is saved",
                },
                {
                    "run": "probe-p4-01/p4a",
                    "family": "olmo3_7b_think",
                    "transition": "base->think",
                    "artifact_kind": "awq_applied_scale",
                    "group": "o",
                    "reason": "scale_o_proj=False in p4a awq_w4 config; o_proj is not scaled by AWQ",
                },
            ],
        },
        {
            "run": "probe-p4-01/p4b",
            "family": "olmo3_7b_think",
            "cache_dir": cache_root / "probe-p4-01" / "p4b",
            "run_dir": runs_root / "probe-p4-01" / "p4b",
            "transitions": [("base", "think")],
            "fits": [0, 1],
            "check_awq": False,
            "check_fp8": True,
            "check_stats": False,
            "extra_missing": [
                {
                    "run": "probe-p4-01/p4b",
                    "family": "olmo3_7b_think",
                    "transition": "base->think",
                    "artifact_kind": "fp8_proxy_max_abs_stats",
                    "reason": "ProbeRunner does not save __stats__ cache files; only scalar fp8_static act_max (and all-ones scale) is saved",
                },
            ],
        },
    ]

    for spec in specs:
        r, m = _collect_run_pairs(
            run=spec["run"],
            family=spec["family"],
            cache_dir=spec["cache_dir"],
            run_dir=spec["run_dir"],
            transitions=spec["transitions"],
            fits=spec["fits"],
            check_awq=spec["check_awq"],
            check_fp8=spec["check_fp8"],
            check_stats=spec["check_stats"],
        )
        rows.extend(r)
        missing.extend(m)
        missing.extend(spec["extra_missing"])

    report = {
        "stage": "stage0_mechanistic_drift",
        "metric_definitions": {
            "cosine": "dot(a, b) / (||a||_2 * ||b||_2) in float64; trivial (+1.0) for positive scalars",
            "rel_l2": "||b - a||_2 / ||a||_2 in float64 (source-referenced)",
            "topk_jaccard": "|TopK(a) & TopK(b)| / |TopK(a) | TopK(b)| with k = max(1, ceil(0.01 * C)); undefined (null) for scalar act_max or constant vectors",
            "topk_overlap_frac": "|TopK(a) & TopK(b)| / k (same definition as calibx.drift._topk_overlap)",
            "abs_log_ratio": "|log(max(b, 1e-12) / max(a, 1e-12))| for scalars; median over channels for vectors",
        },
        "artifact_distinctions": {
            "awq_salience_mean_abs": "True per-channel AWQ salience (GroupStats.mean_abs) from __stats__.pt. Only saved by Runner (pilot-01), NOT by ProbeRunner.",
            "awq_applied_scale": "Applied AWQ channel scale s = mean_abs**alpha / sqrt(max*min) from __awq_w4__.pt. Depends on fitted exponent alpha; constant all-ones if alpha == 0. Group 'o' omitted (scale_o_proj=False).",
            "fp8_act_scale_scalar": "Saved static FP8 activation scale (act_max scalar, smooth_alpha=None so scale is all-ones). Top-1% outlier-channel Jaccard is UNDEFINED.",
            "fp8_proxy_max_abs_stats": "EXPLICIT PROXY: saved per-channel activation maximum vector (GroupStats.max_abs) from __stats__.pt. Only saved by Runner (pilot-01), NOT by ProbeRunner.",
        },
        "summary": summarize_rows(rows),
        "missing_data": missing,
        "n_per_layer_rows": len(rows),
    }
    return rows, report


def write_outputs(out_dir: Path, rows: list[dict[str, Any]], report: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "per_layer_drift.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in CSV_FIELDS})

    json_path = out_dir / "mechanistic_drift.json"
    payload = {**report, "per_layer_rows_csv": csv_path.name}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 mechanistic drift on saved AWQ/FP8 caches.")
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument("--cache-root", type=Path, default=Path("runs/phase4-validation-01/mechanistic_drift/cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/phase4-validation-01/mechanistic_drift"))
    args = ap.parse_args()

    rows, report = build_stage0_report(args.runs_root, args.cache_root)
    write_outputs(args.out, rows, report)
    print(f"Wrote {len(rows)} rows to {args.out / 'per_layer_drift.csv'}")
    print(f"Wrote summary ({len(report['summary'])} groups, {len(report['missing_data'])} missing notes) to {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
