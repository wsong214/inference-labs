"""Generate publication-ready calibration-transfer figures from saved artifacts.

Usage (from calibration-transfer/ or anywhere):
    python scripts/generate_figures.py

By default reads exclusively from results/ and writes 300 dpi PNGs to docs/figures/:
    - fig1_kl_invariance.png
    - fig2_mechanistic_drift.png
    - fig3_packed_vllm_validation.png

Optional flags:
    --data-dir PATH           Read figure summaries from PATH instead of results/
    --runs-dir PATH           Compute Figure 1 from raw probe runs under PATH (and read Fig 2/3 from PATH)
    --write-kl-summary PATH   With --runs-dir, write compact provenance-labeled Figure 1 JSON summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "results"
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "figures"
KL_SUMMARY_FILENAME = "kl_probe_summary.json"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_SLATE = "#4D4D4D"
C_GRAY = "#8C8C8C"
C_LIGHT_GRID = "#E2E6EA"

FIG_DPI = 300
BOOTSTRAP_REPS = 4000
BOOTSTRAP_SEED = 0


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _bootstrap_mean_ci(
    values: np.ndarray,
    *,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot bootstrap empty array")
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(reps, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return mean, float(lo), float(hi)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.edgecolor": "#B8C0C8",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.2,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _format_transition(raw: str) -> str:
    return raw.replace("->", "→")


def _format_domain_tag(tag: str | None) -> str:
    if not tag:
        return ""
    mapping = {
        "chat_to_math": "chat→math",
        "math_to_chat": "math→chat",
    }
    return mapping.get(tag, tag.replace("_", " "))


def _short_method(method: str) -> str:
    mapping = {
        "fp8_static": "FP8 static",
        "awq_w4": "AWQ W4",
        "awq_w3": "AWQ W3",
    }
    return mapping.get(method, method)


def _format_count_summary(rows: list[dict[str, Any]], suffix: str = "/tr") -> str:
    counts = sorted({int(r["n_rows"]) for r in rows})
    if not counts:
        return f"n=0{suffix}"
    if len(counts) == 1:
        return f"n={counts[0]}{suffix}"
    return f"n={counts[0]}–{counts[-1]}{suffix}"


def _short_family_from_repo(repo: str) -> str:
    lower = repo.lower()
    if "tulu-3-8b" in lower:
        return "Tülu 3 8B"
    if "olmo-3-7b-think" in lower:
        return "Olmo 3 7B Think"
    return repo.split("/")[-1]


# ---------------------------------------------------------------------------
# Figure 1: Paired excess teacher-forced KL across P1-P4 + corrupt controls
# ---------------------------------------------------------------------------

def _load_probe_run(
    run_dir: Path,
    *,
    stage_label: str,
    run_rel: str,
    source_filter: str = "base",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _read_json(run_dir / "manifest.json")
    cond_dir = run_dir / "conditions"
    meta_paths = sorted(cond_dir.glob("*.meta.json"))
    if not meta_paths:
        raise FileNotFoundError(f"No condition meta JSONs in {cond_dir}")

    target_name = manifest["spec"]["target"]
    target_ckpt = next(
        c for c in manifest["spec"]["checkpoints"] if c["name"] == target_name
    )
    source_ckpt = next(
        c for c in manifest["spec"]["checkpoints"] if c["name"] == source_filter
    )
    target_repo = target_ckpt["repo"]
    family_label = _short_family_from_repo(target_repo)

    run_provenance = {
        "stage": stage_label,
        "run_path": run_rel,
        "manifest_path": f"{run_rel}/manifest.json",
        "spec_hash": manifest.get("spec_hash"),
        "source_hash": manifest.get("source_hash"),
        "data_sha256": manifest.get("data_sha256"),
        "eval_ids_sha256": manifest.get("eval_ids_sha256"),
        "n_eval": manifest.get("n_eval"),
        "n_fits": manifest.get("n_fits"),
        "target_name": target_name,
        "target_repo": target_repo,
        "target_revision": target_ckpt.get("revision"),
        "source_name": source_filter,
        "source_repo": source_ckpt["repo"],
        "source_revision": source_ckpt.get("revision"),
        "gpu": manifest.get("env", {}).get("gpu", "unknown"),
        "dtype": manifest.get("env", {}).get("dtype", "unknown"),
        "simulated_quantization": bool(manifest.get("simulated_quantization", True)),
    }

    by_key: dict[tuple[str, str, str, int, str | None], tuple[dict[str, Any], dict[str, dict[str, Any]]]] = {}
    for mp in meta_paths:
        meta = _read_json(mp)
        if meta.get("status") != "ok":
            raise RuntimeError(f"Condition not ok: {mp} -> {meta.get('status')}")
        if meta["kind"] not in ("native", "transfer", "corrupt"):
            continue
        prompts_path = Path(str(mp).replace(".meta.json", ".prompts.jsonl"))
        rows = {row["id"]: row for row in _read_jsonl(prompts_path)}
        if len(rows) != meta["n_prompts"]:
            raise RuntimeError(
                f"Prompt count mismatch for {mp}: got {len(rows)}, expected {meta['n_prompts']}"
            )
        key = (meta["kind"], meta["method"], meta["source"], int(meta["fit"]), meta["tag"])
        by_key[key] = (meta, rows)

    methods_tags = sorted(
        {(m, tag) for (kind, m, src, _, tag) in by_key if kind == "transfer" and src == source_filter},
        key=lambda x: (x[0], "" if x[1] is None else x[1]),
    )

    records: list[dict[str, Any]] = []
    for method, tag in methods_tags:
        fits = sorted(
            fit
            for (kind, m, src, fit, t) in by_key
            if kind == "transfer" and m == method and src == source_filter and t == tag
        )
        per_fit_diffs: dict[int, np.ndarray] = {}
        per_fit_means: list[tuple[int, float]] = []
        common_ids: list[str] | None = None
        native_f0_mean: float | None = None

        for fit in fits:
            _, tr_rows = by_key[("transfer", method, source_filter, fit, tag)]
            nat_keys = [
                k for k in by_key
                if k[0] == "native" and k[1] == method and k[3] == fit and k[4] == tag
            ]
            if len(nat_keys) != 1:
                raise RuntimeError(f"Expected 1 matching native for {method} f{fit} {tag}, got {nat_keys}")
            _, nat_rows = by_key[nat_keys[0]]
            ids = sorted(set(tr_rows) & set(nat_rows))
            if common_ids is None:
                common_ids = ids
            elif ids != common_ids:
                raise RuntimeError(f"Prompt IDs differ across fits in {run_dir} {method} {tag}")
            diff = np.array([tr_rows[i]["kl"] - nat_rows[i]["kl"] for i in ids], dtype=np.float64)
            per_fit_diffs[fit] = diff
            per_fit_means.append((fit, float(diff.mean())))
            if fit == 0:
                native_f0_mean = float(np.mean([nat_rows[i]["kl"] for i in ids]))

        assert common_ids is not None
        stacked = np.vstack([per_fit_diffs[f] for f in fits])
        prompt_avg_diff = stacked.mean(axis=0)
        tr_mean, tr_lo, tr_hi = _bootstrap_mean_ci(prompt_avg_diff)

        # Control: corrupt (fit 0) minus matching native (fit 0)
        corr_keys = [
            k for k in by_key
            if k[0] == "corrupt" and k[1] == method and k[3] == 0 and k[4] == tag
        ]
        if len(corr_keys) != 1:
            raise RuntimeError(f"Expected 1 corrupt control for {method} {tag}, got {corr_keys}")
        _, corr_rows = by_key[corr_keys[0]]
        nat0_keys = [
            k for k in by_key
            if k[0] == "native" and k[1] == method and k[3] == 0 and k[4] == tag
        ]
        _, nat0_rows = by_key[nat0_keys[0]]
        c_ids = sorted(set(corr_rows) & set(nat0_rows))
        c_diff = np.array([corr_rows[i]["kl"] - nat0_rows[i]["kl"] for i in c_ids], dtype=np.float64)
        c_mean, c_lo, c_hi = _bootstrap_mean_ci(c_diff)
        nat0_mean = float(np.mean([nat0_rows[i]["kl"] for i in c_ids]))

        tag_str = _format_domain_tag(tag)
        label_parts = [f"{stage_label} · {family_label}", _short_method(method)]
        if tag_str:
            label_parts.append(tag_str)
        label = "  |  ".join(label_parts)

        records.append(
            {
                "stage": stage_label,
                "run_path": run_rel,
                "manifest_path": f"{run_rel}/manifest.json",
                "family": family_label,
                "method": method,
                "tag": tag,
                "label": label,
                "n_prompts": len(common_ids),
                "n_fits": len(fits),
                "transfer_fits": fits,
                "corrupt_fit": 0,
                "transfer_mean": tr_mean,
                "transfer_ci": [tr_lo, tr_hi],
                "per_fit_means": [[fit, val] for fit, val in per_fit_means],
                "corrupt_mean": c_mean,
                "corrupt_ci": [c_lo, c_hi],
                "native_f0_mean": nat0_mean if native_f0_mean is None else native_f0_mean,
                "corrupt_over_native": c_mean / max(nat0_mean, 1e-12),
                "gpu": manifest.get("env", {}).get("gpu", "unknown"),
                "dtype": manifest.get("env", {}).get("dtype", "unknown"),
                "simulated": bool(manifest.get("simulated_quantization", True)),
            }
        )
    return run_provenance, records


def build_kl_probe_summary(runs_dir: Path) -> dict[str, Any]:
    probe_specs = [
        ("probe-p1-01", "P1"),
        ("probe-p2-01", "P2"),
        ("probe-p3-01", "P3"),
        ("probe-p4-01/p4a", "P4a"),
        ("probe-p4-01/p4b", "P4b"),
        ("probe-p4-01/p4c", "P4c"),
    ]
    probe_runs: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for run_rel, stage_label in probe_specs:
        prov, recs = _load_probe_run(
            runs_dir / run_rel,
            stage_label=stage_label,
            run_rel=run_rel,
            source_filter="base",
        )
        probe_runs.append(prov)
        rows.extend(recs)

    return {
        "schema": "kl_probe_summary/v1",
        "source_filter": "base",
        "metric": "paired unweighted prompt-mean excess forward KL (nats/token)",
        "definitions": {
            "transfer_excess_kl": "mean over saved transfer fits of (transfer KL - matching native KL) per prompt, then unweighted mean over prompts",
            "corrupt_excess_kl": "(corrupt fit 0 KL - matching native fit 0 KL) per prompt, then unweighted mean over prompts",
        },
        "bootstrap": {
            "method": "percentile bootstrap resampling prompt IDs",
            "reps": BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
            "alpha": 0.05,
            "scope": "prompt variation only, conditional on the saved calibration fits (transfer: two saved fits; corrupt control: fit 0)",
        },
        "provenance": {
            "generated_by": "scripts/generate_figures.py",
            "source_root": "runs",
            "contains_raw_predictions": False,
        },
        "probe_runs": probe_runs,
        "rows": rows,
    }


def make_fig1(
    data_dir: Path,
    out_path: Path,
    *,
    runs_dir: Path | None = None,
    write_kl_summary: Path | None = None,
) -> dict[str, Any]:
    if runs_dir is not None:
        summary = build_kl_probe_summary(runs_dir)
        if write_kl_summary is not None:
            write_kl_summary.parent.mkdir(parents=True, exist_ok=True)
            with write_kl_summary.open("w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
                fh.write("\n")
    else:
        summary_path = data_dir / KL_SUMMARY_FILENAME
        summary = _read_json(summary_path)

    rows: list[dict[str, Any]] = summary["rows"]
    boot_reps = int(summary.get("bootstrap", {}).get("reps", BOOTSTRAP_REPS))
    fit_counts = sorted({int(r["n_fits"]) for r in rows})
    fits_text = f"{fit_counts[0]} saved fits" if len(fit_counts) == 1 else f"{fit_counts[0]}–{fit_counts[-1]} saved fits"

    # Top-to-bottom order matches stage order
    y = np.arange(len(rows))[::-1]
    y_labels = [f"{r['label']}\n(n={r['n_prompts']}, {r['n_fits']} fits)" for r in rows]

    fig, (ax_tr, ax_ct) = plt.subplots(
        1,
        2,
        figsize=(12.2, 5.5),
        sharey=True,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.08},
        constrained_layout=True,
    )

    # Panel A: Paired excess KL (transfer - native)
    ax_tr.axvline(0.0, color=C_SLATE, linewidth=0.9, linestyle="--", zorder=1)
    ax_tr.grid(axis="x", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)

    tr_lo_all = min(min(r["transfer_ci"][0], min(v for _, v in r["per_fit_means"])) for r in rows)
    tr_hi_all = max(max(r["transfer_ci"][1], max(v for _, v in r["per_fit_means"])) for r in rows)
    pad = max(0.002, 0.28 * (tr_hi_all - tr_lo_all))
    ax_tr.set_xlim(tr_lo_all - pad * 0.45, tr_hi_all + pad * 1.15)

    fit_markers = {0: ("o", C_SKY), 1: ("D", C_ORANGE)}
    for yi, r in zip(y, rows):
        is_olmo = "Olmo" in r["family"]
        main_color = C_PURPLE if is_olmo else C_BLUE
        lo, hi = r["transfer_ci"]
        ax_tr.errorbar(
            r["transfer_mean"],
            yi,
            xerr=[[r["transfer_mean"] - lo], [hi - r["transfer_mean"]]],
            fmt="s",
            markersize=5.6,
            color=main_color,
            ecolor=main_color,
            elinewidth=1.8,
            capsize=3.2,
            zorder=4,
        )
        for fit_idx, (fit_id, fmean) in enumerate(r["per_fit_means"]):
            marker, mcolor = fit_markers.get(fit_id, ("^", C_GRAY))
            offset = 0.20 if fit_idx == 0 else -0.20
            ax_tr.scatter(
                fmean,
                yi + offset,
                s=22,
                marker=marker,
                facecolor="white",
                edgecolor=mcolor,
                linewidth=1.2,
                zorder=5,
            )
        ax_tr.text(
            max(hi, *(v for _, v in r["per_fit_means"])) + (tr_hi_all - tr_lo_all) * 0.04,
            yi,
            f"{r['transfer_mean']:+.4f}",
            va="center",
            ha="left",
            fontsize=7.6,
            color=C_SLATE,
        )

    ax_tr.set_yticks(y)
    ax_tr.set_yticklabels(y_labels)
    ax_tr.set_xlabel("Excess forward KL: transfer − native (nats / token)")
    ax_tr.set_title(f"A. Base→Target transfer (mean ± 95% prompt-only CI;\nconditional on {fits_text})")

    # Panel B: Corrupt control (corrupt - matching native, fit 0)
    ax_ct.axvline(0.0, color=C_SLATE, linewidth=0.9, linestyle="--", zorder=1)
    ax_ct.grid(axis="x", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)

    max_corr_hi = max(r["corrupt_ci"][1] for r in rows)
    ax_ct.set_xlim(0.0, max_corr_hi * 1.24)

    for yi, r in zip(y, rows):
        is_olmo_fp8 = ("Olmo" in r["family"]) and (r["method"] == "fp8_static")
        bar_color = C_VERMILION if is_olmo_fp8 else C_GRAY
        alpha = 0.92 if is_olmo_fp8 else 0.72
        lo, hi = r["corrupt_ci"]
        ax_ct.barh(
            yi,
            r["corrupt_mean"],
            height=0.58,
            color=bar_color,
            alpha=alpha,
            edgecolor="none",
            zorder=3,
        )
        ax_ct.errorbar(
            r["corrupt_mean"],
            yi,
            xerr=[[r["corrupt_mean"] - lo], [hi - r["corrupt_mean"]]],
            fmt="none",
            ecolor=C_SLATE,
            elinewidth=1.2,
            capsize=2.8,
            zorder=4,
        )
        if is_olmo_fp8:
            text = f"+{r['corrupt_mean']:.3f} ({r['corrupt_over_native']:.0f}× native)"
            weight = "bold"
            tcolor = C_VERMILION
        else:
            text = f"+{r['corrupt_mean']:.3f}"
            weight = "normal"
            tcolor = C_SLATE
        ax_ct.text(
            hi + max_corr_hi * 0.02,
            yi,
            text,
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight=weight,
            color=tcolor,
        )

    ax_ct.set_xlabel("Excess forward KL: corrupt − native (nats / token)")
    ax_ct.set_title("B. Corrupt control (fit 0, 95% prompt-only CI;\nnote wider x-axis scale)")

    # Legend placed cleanly below title
    legend_handles = [
        Line2D([0], [0], marker="s", color=C_BLUE, markersize=5.5, linewidth=1.6, label="Tülu 3 8B mean ± 95% CI"),
        Line2D([0], [0], marker="s", color=C_PURPLE, markersize=5.5, linewidth=1.6, label="Olmo 3 7B Think mean ± 95% CI"),
        Line2D([0], [0], marker="o", color=C_SKY, markerfacecolor="white", linestyle="None", markersize=5.0, markeredgewidth=1.2, label="fit 0 mean"),
        Line2D([0], [0], marker="D", color=C_ORANGE, markerfacecolor="white", linestyle="None", markersize=4.6, markeredgewidth=1.2, label="fit 1 mean"),
        mpatches.Patch(color=C_VERMILION, alpha=0.92, label="Olmo FP8 corrupt blowup"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=5,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    gpus = sorted({r["gpu"] for r in rows})
    dtypes = sorted({r["dtype"] for r in rows})
    sim_flag = "simulated quantization" if all(r["simulated"] for r in rows) else "mixed quantization"
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.885))
    fig.suptitle(
        "Calibration Transfer Invariance Across Quantization Probes (P1–P4)",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.922,
        f"Prompt-only bootstrap CIs ({boot_reps:,} reps), conditional on {fits_text} (corrupt controls: fit 0)  ·  "
        f"{', '.join(gpus)}, {', '.join(dtypes)}, {sim_flag}",
        ha="center",
        va="bottom",
        fontsize=8.1,
        color=C_SLATE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    result: dict[str, Any] = {"n_rows": len(rows), "path": str(out_path)}
    if write_kl_summary is not None:
        result["kl_summary_path"] = str(write_kl_summary)
    return result


# ---------------------------------------------------------------------------
# Figure 2: Mechanistic drift (AWQ salience + scalar FP8 range drift)
# ---------------------------------------------------------------------------

def make_fig2(data_dir: Path, out_path: Path) -> dict[str, Any]:
    summary_path = data_dir / "phase4-validation-01" / "mechanistic_drift" / "summary.json"
    data = _read_json(summary_path)
    entries: list[dict[str, Any]] = data["summary"]

    # Order transitions from smallest to largest post-training distance
    tulu_order = ["dpo->rlvr", "sft->rlvr", "sft->dpo", "base->sft", "base->rlvr"]

    def _find(run_name: str, family: str, transition: str, kind: str) -> dict[str, Any]:
        matches = [
            e
            for e in entries
            if e["run"] == run_name
            and e["family"] == family
            and e["transition"] == transition
            and e["artifact_kind"] == kind
            and not e.get("is_proxy", False)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected 1 match for {(run_name, family, transition, kind)}, got {len(matches)}"
            )
        return matches[0]

    awq_rows = [_find("pilot-01", "tulu3_8b", tr, "awq_salience_mean_abs") for tr in tulu_order]
    fp8_rows = [_find("pilot-01", "tulu3_8b", tr, "fp8_act_scale_scalar") for tr in tulu_order]
    olmo_fp8 = _find("probe-p4-01/p4b", "olmo3_7b_think", "base->think", "fp8_act_scale_scalar")
    awq_count_label = _format_count_summary(awq_rows, suffix="/tr")

    fig, (ax_cos, ax_jacc, ax_fp8) = plt.subplots(
        1,
        3,
        figsize=(12.8, 4.4),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.15], "wspace": 0.28},
        constrained_layout=True,
    )

    y_awq = np.arange(len(awq_rows))[::-1]
    awq_labels = [_format_transition(r["transition"]) for r in awq_rows]

    # Panel A: Tülu 3 8B AWQ salience cosine similarity (median, p10, min)
    ax_cos.grid(axis="x", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)
    min_cos = min(r["cosine_min"] for r in awq_rows)
    ax_cos.set_xlim(max(0.0, min_cos - 0.025), 1.008)
    ax_cos.set_ylim(-0.55, len(awq_rows) - 0.30)
    for yi, r in zip(y_awq, awq_rows):
        ax_cos.plot(
            [r["cosine_min"], r["cosine_median"]],
            [yi, yi],
            color=C_SKY,
            linewidth=2.0,
            zorder=2,
        )
        ax_cos.scatter(r["cosine_min"], yi, s=26, marker="|", color=C_SLATE, linewidth=1.6, zorder=3)
        ax_cos.scatter(r["cosine_p10"], yi, s=30, marker="v", color=C_ORANGE, zorder=4)
        ax_cos.scatter(r["cosine_median"], yi, s=46, marker="o", color=C_BLUE, zorder=5)
        ax_cos.text(
            r["cosine_median"],
            yi + 0.24,
            f"med {r['cosine_median']:.4f}",
            fontsize=7.2,
            color=C_SLATE,
            ha="right",
            va="bottom",
        )
    ax_cos.set_yticks(y_awq)
    ax_cos.set_yticklabels(awq_labels)
    ax_cos.set_xlabel("Cosine similarity")
    ax_cos.set_title(f"A. Tülu AWQ salience cosine\n(true mean_abs, {awq_count_label})")

    # Panel B: Tülu 3 8B AWQ salience top-1% outlier-channel Jaccard
    ax_jacc.grid(axis="x", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)
    min_jacc = min(r["topk_jaccard_min"] for r in awq_rows)
    ax_jacc.set_xlim(max(0.0, min_jacc - 0.08), 1.13)
    ax_jacc.set_ylim(-0.55, len(awq_rows) - 0.30)
    for yi, r in zip(y_awq, awq_rows):
        ax_jacc.plot(
            [r["topk_jaccard_min"], r["topk_jaccard_median"]],
            [yi, yi],
            color=C_SKY,
            linewidth=2.0,
            zorder=2,
        )
        ax_jacc.scatter(r["topk_jaccard_min"], yi, s=26, marker="|", color=C_SLATE, linewidth=1.6, zorder=3)
        ax_jacc.scatter(r["topk_jaccard_p10"], yi, s=30, marker="v", color=C_ORANGE, zorder=4)
        ax_jacc.scatter(r["topk_jaccard_median"], yi, s=46, marker="o", color=C_BLUE, zorder=5)
        ax_jacc.text(
            r["topk_jaccard_median"] + 0.02,
            yi,
            f"{r['topk_jaccard_median']:.3f}",
            fontsize=7.4,
            color=C_SLATE,
            ha="left",
            va="center",
        )
    ax_jacc.set_yticks(y_awq)
    ax_jacc.set_yticklabels(awq_labels)
    ax_jacc.set_xlabel("Top-1% channel Jaccard")
    ax_jacc.set_title(f"B. Tülu AWQ top-1% Jaccard\n(true mean_abs, {awq_count_label})")

    # Panel C: Scalar FP8 activation-range drift |log(b/a)| for Tülu + Olmo
    fp8_items = [
        (f"Tülu  {_format_transition(r['transition'])} (n={int(r['n_rows'])})", r, C_BLUE, f"n={int(r['n_rows'])}")
        for r in fp8_rows
    ] + [
        (f"Olmo  {_format_transition(olmo_fp8['transition'])} (n={int(olmo_fp8['n_rows'])})", olmo_fp8, C_VERMILION, f"n={int(olmo_fp8['n_rows'])}")
    ]
    y_fp8 = np.arange(len(fp8_items))[::-1]
    max_p90 = max(item[1]["abs_log_ratio_p90"] for item in fp8_items)
    ax_fp8.grid(axis="x", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)
    ax_fp8.set_xlim(0.0, max_p90 * 1.32)

    for yi, (lbl, r, color, _) in zip(y_fp8, fp8_items):
        med = r["abs_log_ratio_median"]
        p90 = r["abs_log_ratio_p90"]
        ax_fp8.barh(yi, med, height=0.52, color=color, alpha=0.84, zorder=3)
        ax_fp8.plot([med, p90], [yi, yi], color=C_SLATE, linewidth=1.4, zorder=4)
        ax_fp8.scatter(p90, yi, s=26, marker="|", color=C_SLATE, linewidth=1.6, zorder=5)
        ax_fp8.text(
            p90 + max_p90 * 0.025,
            yi,
            f"{med:.3f} (p90 {p90:.3f})",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold" if color == C_VERMILION else "normal",
            color=color if color == C_VERMILION else C_SLATE,
        )

    ax_fp8.set_yticks(y_fp8)
    ax_fp8.set_yticklabels([item[0] for item in fp8_items])
    ax_fp8.set_xlabel("|log(b / a)| scalar scale drift")
    ax_fp8.set_title("C. Scalar FP8 range drift\n(median bar, p90 tick; Tülu vs. Olmo)")

    legend_handles = [
        Line2D([0], [0], marker="o", color=C_BLUE, linestyle="None", markersize=6.0, label="median"),
        Line2D([0], [0], marker="v", color=C_ORANGE, linestyle="None", markersize=5.5, label="p10"),
        Line2D([0], [0], marker="|", color=C_SLATE, linestyle="None", markersize=7.0, markeredgewidth=1.5, label="min (A, B) / p90 (C)"),
        mpatches.Patch(color=C_VERMILION, alpha=0.84, label="Olmo 3 7B Think (p4b)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=4,
        columnspacing=1.5,
        handletextpad=0.5,
    )

    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.875))
    fig.suptitle(
        "Mechanistic Drift of Calibration Artifacts Across Checkpoint Transitions",
        fontsize=12.5,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.912,
        "Non-proxy saved artifacts from mechanistic_drift/summary.json  ·  "
        "Top-1% Jaccard is undefined (null) for scalar FP8 activation scales",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color=C_SLATE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return {
        "n_awq_transitions": len(awq_rows),
        "awq_row_counts": sorted({int(r["n_rows"]) for r in awq_rows}),
        "n_fp8_rows": len(fp8_items),
        "fp8_row_counts": [int(item[1]["n_rows"]) for item in fp8_items],
        "path": str(out_path),
    }


# ---------------------------------------------------------------------------
# Figure 3: Packed-export prep time + full-benchmark vLLM validation
# ---------------------------------------------------------------------------

def _stage_label_from_manifest(val_dir: Path, summary_rel: str) -> tuple[int, str]:
    manifest_path = val_dir / Path(summary_rel).parent / "manifest.json"
    m = _read_json(manifest_path)
    stage_num = int(m["stage"])
    fam = _short_family_from_repo(m["target"]["repo"])
    method = str(m["method"]).upper()
    return stage_num, f"Stage {stage_num}\n{fam}\n({method})"


def make_fig3(data_dir: Path, out_path: Path) -> dict[str, Any]:
    val_dir = data_dir / "phase4-validation-01"
    val_summary = _read_json(val_dir / "validation_summary.json")
    final_rows: list[dict[str, Any]] = _read_json(data_dir / "phase4-final-02" / "p1" / "summary.json")

    # Panel A data: prep_seconds for native vs transfer across stages 1-3
    by_stage: dict[int, dict[str, Any]] = {}
    for row in val_summary["conditions"]:
        if row["condition"] not in ("native", "transfer"):
            continue
        stage_num = int(row["stage"])
        if stage_num not in by_stage:
            _, label = _stage_label_from_manifest(val_dir, row["summary"])
            by_stage[stage_num] = {"label": label}
        by_stage[stage_num][row["condition"]] = float(row["prep_seconds"])

    stage_nums = sorted(by_stage)

    # Panel B data: full-benchmark Tülu 3 8B accuracies
    cond_order = ["bf16", "fp8-native", "fp8-transfer", "awq-native", "awq-transfer"]
    cond_labels = {
        "bf16": "BF16",
        "fp8-native": "FP8\nnative",
        "fp8-transfer": "FP8\ntransfer",
        "awq-native": "AWQ\nnative",
        "awq-transfer": "AWQ\ntransfer",
    }
    final_map = {(r["condition"], r["task"]): r for r in final_rows}

    fig, (ax_prep, ax_acc, ax_diff) = plt.subplots(
        1,
        3,
        figsize=(13.6, 4.7),
        gridspec_kw={"width_ratios": [0.95, 1.25, 1.15], "wspace": 0.28},
        constrained_layout=True,
    )

    # Panel A: Prep seconds
    x_s = np.arange(len(stage_nums))
    w = 0.34
    nat_s = [by_stage[s]["native"] for s in stage_nums]
    tr_s = [by_stage[s]["transfer"] for s in stage_nums]
    max_s = max(max(nat_s), max(tr_s))

    ax_prep.grid(axis="y", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)
    b_nat = ax_prep.bar(x_s - w / 2, nat_s, width=w, color=C_SLATE, alpha=0.82, label="Native", zorder=3)
    b_tr = ax_prep.bar(x_s + w / 2, tr_s, width=w, color=C_GREEN, alpha=0.90, label="Transfer", zorder=3)

    for i, (nv, tv) in enumerate(zip(nat_s, tr_s)):
        reduction = 100 * (1 - tv / nv)
        ax_prep.text(i - w / 2, nv + max_s * 0.02, f"{nv:.1f}s", ha="center", va="bottom", fontsize=7.2, color=C_SLATE)
        ax_prep.text(i + w / 2, tv + max_s * 0.02, f"{tv:.1f}s", ha="center", va="bottom", fontsize=7.2, color=C_GREEN, fontweight="bold")
        ax_prep.text(
            i,
            max(nv, tv) + max_s * 0.11,
            f"{reduction:.1f}% less time",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=C_BLUE,
        )

    ax_prep.set_ylim(0, max_s * 1.28)
    ax_prep.set_xticks(x_s)
    ax_prep.set_xticklabels([by_stage[s]["label"] for s in stage_nums], fontsize=7.8)
    ax_prep.set_ylabel("Packed-export prep time (seconds)")
    ax_prep.set_title("A. Export prep time\n(validation_summary.json)")
    ax_prep.legend(loc="upper right")

    # Panel B: Full-benchmark accuracies (GSM8K & strict IFEval) as dot + 95% CI
    x_c = np.arange(len(cond_order))
    dodge = 0.17
    gsm_n = final_map[("bf16", "gsm8k")]["accuracy"]["n"]
    ife_n = final_map[("bf16", "ifeval")]["accuracy"]["n"]

    gsm_vals = [100.0 * final_map[(c, "gsm8k")]["accuracy"]["estimate"] for c in cond_order]
    gsm_lo = [100.0 * (final_map[(c, "gsm8k")]["accuracy"]["estimate"] - final_map[(c, "gsm8k")]["accuracy"]["ci95"][0]) for c in cond_order]
    gsm_hi = [100.0 * (final_map[(c, "gsm8k")]["accuracy"]["ci95"][1] - final_map[(c, "gsm8k")]["accuracy"]["estimate"]) for c in cond_order]

    ife_vals = [100.0 * final_map[(c, "ifeval")]["accuracy"]["estimate"] for c in cond_order]
    ife_lo = [100.0 * (final_map[(c, "ifeval")]["accuracy"]["estimate"] - final_map[(c, "ifeval")]["accuracy"]["ci95"][0]) for c in cond_order]
    ife_hi = [100.0 * (final_map[(c, "ifeval")]["accuracy"]["ci95"][1] - final_map[(c, "ifeval")]["accuracy"]["estimate"]) for c in cond_order]

    ax_acc.grid(axis="y", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)
    ax_acc.errorbar(
        x_c - dodge,
        gsm_vals,
        yerr=[gsm_lo, gsm_hi],
        fmt="o",
        markersize=6.2,
        color=C_BLUE,
        ecolor=C_BLUE,
        elinewidth=1.8,
        capsize=3.2,
        label=f"GSM8K (n={gsm_n})",
        zorder=4,
    )
    ax_acc.errorbar(
        x_c + dodge,
        ife_vals,
        yerr=[ife_lo, ife_hi],
        fmt="D",
        markersize=5.6,
        color=C_ORANGE,
        ecolor=C_ORANGE,
        elinewidth=1.8,
        capsize=3.2,
        label=f"Strict IFEval (n={ife_n})",
        zorder=4,
    )

    for i, (gv, gl, gh, iv, il, ih) in enumerate(zip(gsm_vals, gsm_lo, gsm_hi, ife_vals, ife_lo, ife_hi)):
        ax_acc.text(i - dodge, gv - gl - 0.55, f"{gv:.1f}", ha="center", va="top", fontsize=6.9, color=C_BLUE, fontweight="bold")
        ax_acc.text(i + dodge, iv + ih + 0.55, f"{iv:.1f}", ha="center", va="bottom", fontsize=6.9, color="#B27600", fontweight="bold")

    min_acc_ci = min(min(v - l for v, l in zip(gsm_vals, gsm_lo)), min(v - l for v, l in zip(ife_vals, ife_lo)))
    max_acc_ci = max(max(v + h for v, h in zip(gsm_vals, gsm_hi)), max(v + h for v, h in zip(ife_vals, ife_hi)))
    ax_acc.set_ylim(min_acc_ci - 2.6, max_acc_ci + 4.0)
    ax_acc.set_xlim(-0.55, len(cond_order) - 0.45)
    ax_acc.set_xticks(x_c)
    ax_acc.set_xticklabels([cond_labels[c] for c in cond_order], fontsize=7.9)
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_title("B1. Tülu 3 8B full-benchmark accuracy\n(vLLM packed, dot ± 95% CI)")
    ax_acc.legend(loc="lower left")

    # Panel C: Paired transfer - native accuracy difference (pp, 95% CI)
    diff_specs = [
        ("fp8-transfer", "gsm8k", "FP8 · GSM8K"),
        ("fp8-transfer", "ifeval", "FP8 · IFEval"),
        ("awq-transfer", "gsm8k", "AWQ · GSM8K"),
        ("awq-transfer", "ifeval", "AWQ · IFEval"),
    ]
    y_d = np.arange(len(diff_specs))[::-1]
    ax_diff.axvline(0.0, color=C_SLATE, linewidth=1.0, linestyle="--", zorder=1)
    ax_diff.grid(axis="x", color=C_LIGHT_GRID, linewidth=0.7, zorder=0)

    all_lo = min(100.0 * final_map[(c, t)]["transfer_minus_native"]["ci95"][0] for c, t, _ in diff_specs)
    all_hi = max(100.0 * final_map[(c, t)]["transfer_minus_native"]["ci95"][1] for c, t, _ in diff_specs)
    ax_diff.set_xlim(all_lo - 1.2, all_hi + 4.4)

    for yi, (cond, task, lbl) in zip(y_d, diff_specs):
        d = final_map[(cond, task)]["transfer_minus_native"]
        est = 100.0 * d["estimate"]
        lo = 100.0 * d["ci95"][0]
        hi = 100.0 * d["ci95"][1]
        color = C_BLUE if task == "gsm8k" else C_ORANGE
        ax_diff.errorbar(
            est,
            yi,
            xerr=[[est - lo], [hi - est]],
            fmt="o",
            markersize=6.2,
            color=color,
            ecolor=color,
            elinewidth=2.0,
            capsize=3.6,
            zorder=4,
        )
        ax_diff.text(
            hi + 0.35,
            yi,
            f"{est:+.2f} pp\n[{lo:+.2f}, {hi:+.2f}]",
            va="center",
            ha="left",
            fontsize=7.3,
            color=C_SLATE,
        )

    ax_diff.set_yticks(y_d)
    ax_diff.set_yticklabels(
        [f"{lbl}\n(n={final_map[(c, t)]['transfer_minus_native']['n']})" for c, t, lbl in diff_specs],
        fontsize=8.1,
    )
    ax_diff.set_xlabel("Transfer − native accuracy (percentage points)")
    ax_diff.set_title("B2. Paired transfer − native (95% CI)\n(positive = transfer higher)")

    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.875))
    fig.suptitle(
        "Packed Export Prep Time and Full-Benchmark vLLM Accuracy",
        fontsize=12.5,
        fontweight="bold",
        y=0.972,
    )
    fig.text(
        0.5,
        0.915,
        "BF16 baseline prep time = 0.0 s (omitted from Panel A)  ·  "
        "CIs reflect prompt variation conditional on the single packed export per condition",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=C_SLATE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)
    return {
        "n_stages": len(stage_nums),
        "n_final_rows": len(final_rows),
        "path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing saved figure summaries (default: results/).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional raw runs/ directory; when set, computes Figure 1 from probe JSONLs and reads Fig 2/3 from here.",
    )
    parser.add_argument(
        "--write-kl-summary",
        type=Path,
        default=None,
        help="Optional path to write the compact provenance-labeled Figure 1 JSON summary (requires --runs-dir).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.write_kl_summary is not None and args.runs_dir is None:
        parser.error("--write-kl-summary requires --runs-dir")

    _configure_style()
    runs_dir = args.runs_dir.resolve() if args.runs_dir is not None else None
    data_dir = runs_dir if runs_dir is not None else args.data_dir.resolve()
    write_kl_summary = args.write_kl_summary.resolve() if args.write_kl_summary is not None else None
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    r1 = make_fig1(
        data_dir,
        out_dir / "fig1_kl_invariance.png",
        runs_dir=runs_dir,
        write_kl_summary=write_kl_summary,
    )
    r2 = make_fig2(data_dir, out_dir / "fig2_mechanistic_drift.png")
    r3 = make_fig3(data_dir, out_dir / "fig3_packed_vllm_validation.png")
    print(json.dumps({"fig1": r1, "fig2": r2, "fig3": r3}, indent=2))


if __name__ == "__main__":
    main()
