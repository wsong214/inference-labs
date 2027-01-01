"""Statistics and decision rules for calibration-transfer experiments.

All reported quality numbers come from simulated quantization. Intervals combine
fit-to-fit variation with a stratified prompt bootstrap so a single-fit prompt
interval cannot hide calibration-sample noise.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

VERDICTS = (
    "incomplete",
    "invalid",
    "low_value",
    "reuse_safe",
    "material",
    "inconclusive",
)
FIXED_TAGS = ("first", "last", "uniform")
SELFCHECK_ABS = 1e-6
SELFCHECK_REL_NATIVE = 1e-3
FITS_NEEDED_CAP = 100
LOW_VALUE_KINDS = ("awq", "gptq")
RECOVERY_STAGES = ("eval:hybrid", "eval:cheap", "eval:ranges", "cheap_fit")


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def jsonable(obj):
    """Convert numpy / non-finite values into strict JSON (NaN/Inf -> null)."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return None if not math.isfinite(x) else x
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# Quantiles (stdlib / numpy only)
# ---------------------------------------------------------------------------

def _norm_ppf(p: float) -> float:
    """Acklam's inverse standard-normal CDF."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"norm ppf domain: {p}")
    a = ( -3.969683028665376e+01,  2.209460984245205e+02,
          -2.759285104469687e+02,  1.383577518672690e+02,
          -3.066479806614716e+01,  2.506628277459239e+00 )
    b = ( -5.447609879822406e+01,  1.615858368580409e+02,
          -1.556989798598866e+02,  6.680131188771972e+01,
          -1.328068155288572e+01 )
    c = ( -7.784894002430293e-03, -3.223964580411365e-01,
          -2.400758277161838e+00, -2.549732539343734e+00,
           4.374664141464968e+00,  2.938163982698783e+00 )
    d = (  7.784695709041462e-03,  3.224671290700398e-01,
           2.445134137142996e+00,  3.754408661907416e+00 )
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                 ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)


def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    if df <= 0:
        raise ValueError(df)
    x = df / (df + t * t)
    ib = _betainc_reg(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t >= 0 else 0.5 * ib


def student_t_ppf(p: float, df: float) -> float:
    """Inverse CDF of Student's t. Two-sided critical values use p = (1+conf)/2."""
    if df <= 0:
        raise ValueError(df)
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    if abs(p - 0.5) < 1e-15:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def critical_value(confidence: float, n_fits: int) -> tuple[float, bool]:
    """Return (crit, single_fit). K==1 uses a normal quantile."""
    p = 0.5 * (1.0 + float(confidence))
    if n_fits <= 1:
        return _norm_ppf(p), True
    return student_t_ppf(p, n_fits - 1), False


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def domain_balanced_mean(examples: list[dict], key: str = "kl") -> float | None:
    """Average `key` within each domain, then average domains equally."""
    by = defaultdict(list)
    for ex in examples or []:
        if key not in ex or ex[key] is None:
            continue
        by[ex.get("domain", "")].append(float(ex[key]))
    if not by:
        return None
    return float(np.mean([float(np.mean(vs)) for vs in by.values()]))


def _index_examples(cell: dict | None) -> dict[str, dict]:
    if not cell or not cell.get("examples"):
        return {}
    return {str(ex["id"]): ex for ex in cell["examples"]}


def _paired_ids(*cells: dict | None) -> list[str]:
    maps = [_index_examples(c) for c in cells]
    if not maps or any(not m for m in maps):
        return []
    ids = set(maps[0])
    for m in maps[1:]:
        ids &= set(m)
    return sorted(ids)


def _ok(cell: dict | None) -> bool:
    return bool(cell) and cell.get("status") == "ok" and bool(cell.get("examples"))


def _find(cells: list[dict], kind: str, method=None, source=None, fit=None, tag=None,
          *, ignore_source=False, source_optional=False) -> dict | None:
    """Find a cell. Native/selfcheck/corrupt/nosmooth ignore source (target-side)."""
    hits = []
    for c in cells:
        if c.get("kind") != kind:
            continue
        if method is not None and c.get("method") != method:
            continue
        if not ignore_source:
            if source is not None and not source_optional and c.get("source") != source:
                continue
            if source_optional and source is not None and c.get("source") not in (source, None):
                continue
        if fit is not None and c.get("fit") != fit:
            continue
        if tag is not None and c.get("tag") != tag:
            continue
        hits.append(c)
    if not hits:
        return None
    ok = [h for h in hits if h.get("status") == "ok"]
    return (ok or hits)[-1]


def _method_cfg(cfg: dict, name: str) -> dict:
    for m in cfg.get("methods") or []:
        if isinstance(m, dict) and m.get("name") == name:
            return m
        if m == name:
            return {"name": name, "kind": None, "smooth_alpha": None}
    return {"name": name, "kind": None, "smooth_alpha": None}


def _decision(cfg_or_dec: dict) -> dict:
    if "abs_tol" in cfg_or_dec or "n_boot" in cfg_or_dec:
        d = dict(cfg_or_dec)
    else:
        d = dict(cfg_or_dec.get("decision") or {})
    d.setdefault("abs_tol", 0.001)
    d.setdefault("rel_tol", 0.10)
    d.setdefault("confidence", 0.95)
    d.setdefault("n_boot", 2000)
    d.setdefault("recover_frac", 0.25)
    d.setdefault("min_recovery", 0.5)
    return d


def tau_of(native_mean: float | None, decision: dict) -> float:
    native = 0.0 if native_mean is None else float(native_mean)
    return float(max(decision["abs_tol"], decision["rel_tol"] * native))


def selfcheck_threshold(noise_mean: float | None, native_mean: float | None) -> float:
    noise_term = 0.0 if noise_mean is None else 2.0 * float(noise_mean)
    native_term = 0.0 if native_mean is None else SELFCHECK_REL_NATIVE * abs(float(native_mean))
    return float(max(SELFCHECK_ABS, noise_term, native_term))


# ---------------------------------------------------------------------------
# Paired contrast with fit + prompt uncertainty
# ---------------------------------------------------------------------------

def _domain_groups(domains: list[str]) -> list[np.ndarray]:
    labels = list(dict.fromkeys(domains))
    arr = np.asarray(domains)
    return [np.flatnonzero(arr == lab) for lab in labels]


def _matrix_from_fits(fit_cells_a: list[dict], fit_cells_b: list[dict] | None,
                      metric: str) -> tuple[np.ndarray, list[str], list[str]] | None:
    """Build D[k, e] = a - b (or a if b is None), paired by example id."""
    rows, ids = [], None
    domain_of = {}
    for i, a in enumerate(fit_cells_a):
        b = None if fit_cells_b is None else fit_cells_b[i]
        if not _ok(a) or (fit_cells_b is not None and not _ok(b)):
            return None
        pair = _paired_ids(a, b) if b is not None else sorted(_index_examples(a))
        if not pair:
            return None
        if ids is None:
            ids = pair
        else:
            keep = set(pair)
            ids = [x for x in ids if x in keep]
        ia, ib = _index_examples(a), _index_examples(b) if b is not None else {}
        for eid in pair:
            domain_of[eid] = ia[eid].get("domain", "")
        rows.append((ia, ib))
    if not ids:
        return None
    domains = [domain_of[i] for i in ids]
    D = np.zeros((len(rows), len(ids)), dtype=float)
    for k, (ia, ib) in enumerate(rows):
        for j, eid in enumerate(ids):
            va = float(ia[eid][metric])
            vb = float(ib[eid][metric]) if ib else 0.0
            D[k, j] = va - vb
    return D, ids, domains


def _per_fit_means(D: np.ndarray, domains: list[str]) -> np.ndarray:
    """Domain-balanced mean of each fit row."""
    D = np.asarray(D, dtype=float)
    groups = _domain_groups(domains)
    if not groups:
        return np.full(D.shape[0], np.nan)
    stacked = np.stack([D[:, g].mean(axis=1) for g in groups], axis=1)
    return stacked.mean(axis=1)


def stratified_bootstrap_sd(values: np.ndarray, domains: list[str], n_boot: int, seed: int) -> float:
    values = np.asarray(values, dtype=float)
    groups = _domain_groups(list(domains))
    n_boot = int(n_boot)
    if not groups or any(len(g) == 0 for g in groups) or n_boot <= 1:
        return 0.0
    rng = np.random.default_rng(int(seed))
    acc = np.zeros(n_boot, dtype=float)
    for g in groups:
        n = int(len(g))
        idx = rng.integers(0, n, size=(n_boot, n))
        acc += values[g][idx].mean(axis=1)
    stats = acc / float(len(groups))
    return float(stats.std(ddof=1))


def paired_contrast(fit_cells_a: list[dict], fit_cells_b: list[dict] | None,
                    metric: str, decision: dict, seed: int) -> dict | None:
    built = _matrix_from_fits(fit_cells_a, fit_cells_b, metric)
    if built is None:
        return None
    D, ids, domains = built
    return contrast_from_matrix(D, domains, decision, seed)


def contrast_from_matrix(D: np.ndarray, domains: list[str], decision: dict, seed: int) -> dict:
    D = np.asarray(D, dtype=float)
    K = int(D.shape[0])
    m = _per_fit_means(D, domains)
    estimate = float(np.mean(m))
    col = D.mean(axis=0)
    se_prompt = stratified_bootstrap_sd(col, domains, int(decision["n_boot"]), int(seed))
    single_fit = K == 1
    if K == 1:
        se_fit = None
        se = float(se_prompt)
    else:
        se_fit = float(np.std(m, ddof=1) / math.sqrt(K))
        se = float(math.sqrt(se_fit ** 2 + se_prompt ** 2))
    crit, _ = critical_value(float(decision["confidence"]), K)
    half = crit * se
    return {
        "estimate": estimate,
        "se": se,
        "se_fit": se_fit,
        "se_prompt": se_prompt,
        "low": estimate - half,
        "high": estimate + half,
        "n_fits": K,
        "n_examples": int(D.shape[1]),
        "crit": crit,
        "single_fit": single_fit,
        "per_fit": [float(x) for x in m],
    }


def level_from_fits(fit_cells: list[dict], metric: str, decision: dict, seed: int) -> dict | None:
    return paired_contrast(fit_cells, None, metric, decision, seed)


def _domain_contrasts(fit_a: list[dict], fit_b: list[dict], metric: str,
                      decision: dict, seed: int) -> dict:
    built = _matrix_from_fits(fit_a, fit_b, metric)
    if built is None:
        return {}
    D, ids, domains = built
    out = {}
    for lab in dict.fromkeys(domains):
        idx = [j for j, d in enumerate(domains) if d == lab]
        if not idx:
            continue
        out[lab] = contrast_from_matrix(D[:, idx], [lab] * len(idx), decision, seed)
    return out


# ---------------------------------------------------------------------------
# Cell lookup for a (method, source) pair
# ---------------------------------------------------------------------------

def _fits_for(cells, kind, method, source, n_fits, *, match_source=True):
    found = []
    for k in range(n_fits):
        if match_source:
            c = _find(cells, kind, method=method, source=source, fit=k)
        else:
            c = _find(cells, kind, method=method, fit=k, ignore_source=True)
        found.append(c)
    return found


def _pair_completeness(cells, method, source, n_fits, mcfg) -> tuple[int, bool, list[str]]:
    """Return (n_complete native/transfer pairs, needed_failed, notes)."""
    notes: list[str] = []
    native = _fits_for(cells, "native", method, source, n_fits, match_source=False)
    transfer = _fits_for(cells, "transfer", method, source, n_fits, match_source=True)
    n_complete = 0
    needed_failed = False
    for k in range(n_fits):
        if _ok(native[k]) and _ok(transfer[k]):
            n_complete += 1
        elif native[k] is None or transfer[k] is None:
            notes.append(f"missing native/transfer fit {k}")
            needed_failed = True
        else:
            notes.append(f"native/transfer fit {k} not ok")
            needed_failed = True
        if (native[k] is not None and native[k].get("status") in ("failed", "skipped")) or (
                transfer[k] is not None and transfer[k].get("status") in ("failed", "skipped")):
            needed_failed = True

    extras: list[tuple[str, object, bool]] = [("selfcheck", 0, False), ("corrupt", 0, False)]
    kind = mcfg.get("kind")
    if kind in LOW_VALUE_KINDS:
        extras.append(("nocal", None, True))
    elif kind == "w8a8" and mcfg.get("smooth_alpha") is not None:
        extras.extend(("nosmooth", k, True) for k in range(n_fits))

    for kind_name, fit, required in extras:
        c = _find(cells, kind_name, method=method, fit=fit, ignore_source=True)
        label = kind_name if fit is None else f"{kind_name} fit {fit}"
        if c is None:
            if required:
                notes.append(f"missing {label}")
                needed_failed = True
        elif c.get("status") != "ok":
            notes.append(f"{label} {c.get('status')}")
            needed_failed = True
    if n_complete < n_fits:
        needed_failed = True
    return n_complete, needed_failed, notes


def _native_mean(native_cells: list[dict]) -> float | None:
    vals = [domain_balanced_mean(c["examples"]) for c in native_cells if _ok(c)]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def _paired_delta(a_cell, b_cell) -> float | None:
    if not _ok(a_cell) or not _ok(b_cell):
        return None
    ids = _paired_ids(a_cell, b_cell)
    ia, ib = _index_examples(a_cell), _index_examples(b_cell)
    if ids:
        diffs = [{"id": i, "domain": ia[i]["domain"],
                  "kl": float(ia[i]["kl"]) - float(ib[i]["kl"])} for i in ids]
        return domain_balanced_mean(diffs)
    a = domain_balanced_mean(a_cell["examples"])
    b = domain_balanced_mean(b_cell["examples"])
    if a is None or b is None:
        return None
    return a - b


def _selfcheck_diff(selfcheck, native0) -> float | None:
    d = _paired_delta(selfcheck, native0)
    return None if d is None else abs(d)


def _corrupt_delta(corrupt, native0) -> float | None:
    return _paired_delta(corrupt, native0)


def _n_blocks_from_local(cells, method, source) -> int | None:
    """Block count comes from local error arrays, never from hybrid block ids."""
    for c in cells:
        local = c.get("local")
        if not local:
            continue
        if c.get("method") not in (method, None) and c.get("kind") not in ("native", "transfer"):
            continue
        if c.get("kind") == "transfer" and c.get("source") not in (source, None):
            continue
        if c.get("kind") == "native" and c.get("method") not in (method, None):
            continue
        row = local[0]
        if row is not None:
            return int(len(row))
    for c in cells:
        local = c.get("local")
        if local and local[0] is not None:
            return int(len(local[0]))
    return None


# ---------------------------------------------------------------------------
# Recovery helpers
# ---------------------------------------------------------------------------

def recover_k(n_blocks: int, recover_frac: float) -> int:
    return max(1, int(round(float(recover_frac) * int(n_blocks))))


def _uniform_blocks(n_blocks: int, k: int) -> list[int]:
    n, k = int(n_blocks), min(int(k), int(n_blocks))
    if k <= 0:
        return []
    if k == 1:
        return [n // 2]
    raw = [int(round(x)) for x in np.linspace(0, n - 1, k)]
    used = []
    for i in raw:
        i = min(max(i, 0), n - 1)
        if i not in used:
            used.append(i)
    cand = 0
    while len(used) < k and cand < n:
        if cand not in used:
            used.append(cand)
        cand += 1
    return sorted(used[:k])


def _random_blocks(n_blocks: int, k: int, seed: int, fit: int, j: int) -> list[int]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(fit), int(j)]))
    k = min(int(k), int(n_blocks))
    pick = rng.choice(int(n_blocks), size=k, replace=False)
    return sorted(int(x) for x in pick)


def block_excess(native: dict, transfer: dict) -> np.ndarray | None:
    """Per-block mean over local examples of local[transfer] - local[native]."""
    if not native or not transfer:
        return None
    ln, lt = native.get("local"), transfer.get("local")
    if not ln or not lt:
        return None
    ids_n = [str(x) for x in (native.get("local_ids") or [])]
    ids_t = [str(x) for x in (transfer.get("local_ids") or [])]
    if ids_n and ids_t and len(ids_n) == len(ln) and len(ids_t) == len(lt):
        map_n = {i: np.asarray(ln[j], dtype=float) for j, i in enumerate(ids_n)}
        map_t = {i: np.asarray(lt[j], dtype=float) for j, i in enumerate(ids_t)}
        ids = [i for i in ids_n if i in map_t]
        if not ids:
            return None
        diffs = [map_t[i] - map_n[i] for i in ids]
    else:
        n = min(len(ln), len(lt))
        if n == 0:
            return None
        diffs = [np.asarray(lt[j], dtype=float) - np.asarray(ln[j], dtype=float) for j in range(n)]
    return np.mean(np.stack(diffs, axis=0), axis=0)


def _rank_blocks(excess: np.ndarray, k: int) -> list[int]:
    excess = np.asarray(excess, dtype=float)
    order = np.lexsort((np.arange(len(excess)), -excess))
    return sorted(int(i) for i in order[:k])


def select_sets(cells, cfg_dict, method, source, fit, n_blocks) -> dict:
    cfg = cfg_dict
    dec = _decision(cfg)
    n_blocks = int(n_blocks)
    k = recover_k(n_blocks, dec["recover_frac"])
    n_fits = int(cfg.get("n_fits", 1))
    seed = int(cfg.get("seed", 0))
    n_rand = int(cfg.get("n_random_sets", 0))
    fit = int(fit)

    excess_by_fit = {}
    for f in range(max(n_fits, fit + 1)):
        nat = _find(cells, "native", method=method, fit=f, ignore_source=True)
        tr = _find(cells, "transfer", method=method, source=source, fit=f)
        ex = block_excess(nat, tr) if _ok(nat) and _ok(tr) else None
        if ex is not None:
            excess_by_fit[f] = ex

    others = [excess_by_fit[f] for f in excess_by_fit if f != fit]
    if others:
        score = np.mean(np.stack(others, axis=0), axis=0)
    elif fit in excess_by_fit:
        score = excess_by_fit[fit]
    else:
        score = np.zeros(n_blocks, dtype=float)
    if score.shape[0] != n_blocks:
        tmp = np.zeros(n_blocks, dtype=float)
        tmp[: min(n_blocks, score.shape[0])] = score[: min(n_blocks, score.shape[0])]
        score = tmp

    out = {
        "xfit": _rank_blocks(score, k),
        "first": list(range(k)),
        "last": list(range(n_blocks - k, n_blocks)),
        "uniform": _uniform_blocks(n_blocks, k),
    }
    for j in range(n_rand):
        out[f"random{j}"] = _random_blocks(n_blocks, k, seed, fit, j)
    return {tag: [int(b) for b in blocks] for tag, blocks in out.items()}


def _heldout_concentration(cells, cfg, method, source, n_blocks) -> dict | None:
    n_fits = int(cfg.get("n_fits", 1))
    dec = _decision(cfg)
    k = recover_k(n_blocks, dec["recover_frac"])
    shares = []
    per_fit = []
    any_local = False
    for f in range(n_fits):
        sets = select_sets(cells, cfg, method, source, f, n_blocks)
        top = set(sets["xfit"])
        nat = _find(cells, "native", method=method, fit=f, ignore_source=True)
        tr = _find(cells, "transfer", method=method, source=source, fit=f)
        ex = block_excess(nat, tr) if _ok(nat) and _ok(tr) else None
        if ex is None:
            per_fit.append(None)
            continue
        any_local = True
        pos = np.maximum(ex, 0.0)
        denom = float(pos.sum())
        if denom <= 0:
            share = None
        else:
            share = float(sum(pos[b] for b in top if b < len(pos)) / denom)
        per_fit.append(share)
        if share is not None:
            shares.append(share)
    if not any_local:
        return None
    return {
        "k": k,
        "per_fit": per_fit,
        "mean": None if not shares else float(np.mean(shares)),
        "n_blocks": int(n_blocks),
        "cross_fitted": n_fits > 1,
    }


def _recovery_for_tag(cells, method, source, tag, native, transfer, decision, seed):
    n_fits = len(native)
    hyb = []
    used_n, used_t = [], []
    for k in range(n_fits):
        h = _find(cells, "hybrid", method=method, source=source, fit=k, tag=tag)
        if _ok(h) and _ok(native[k]) and _ok(transfer[k]):
            hyb.append(h)
            used_n.append(native[k])
            used_t.append(transfer[k])
    if not hyb:
        return None
    t_mean = _native_mean(used_t)
    n_mean = _native_mean(used_n)
    h_mean = _native_mean(hyb)
    if t_mean is None or n_mean is None or h_mean is None:
        return None
    denom = t_mean - n_mean
    numer = t_mean - h_mean
    R = None if denom == 0 else numer / denom
    improvement = paired_contrast(used_t, hyb, "kl", decision, seed)
    residual = paired_contrast(hyb, used_n, "kl", decision, seed)
    penalty = paired_contrast(used_t, used_n, "kl", decision, seed)
    unreliable = denom == 0
    if penalty is None or penalty.get("low") is None or float(penalty["low"]) <= 0.0:
        unreliable = True
    return {
        "tag": tag,
        "n_fits": len(hyb),
        "transfer_mean": t_mean,
        "native_mean": n_mean,
        "hybrid_mean": h_mean,
        "R": R,
        "R_unreliable": unreliable,
        "improvement": improvement,
        "residual": residual,
        "denominator": penalty,
    }


def recovery_verdict(by_tag: dict, min_recovery: float) -> str:
    xfit = by_tag.get("xfit")
    random_imps = []
    for tag, rec in by_tag.items():
        if tag.startswith("random") and rec and rec.get("improvement"):
            random_imps.append(rec["improvement"]["estimate"])
    rand_mean = float(np.mean(random_imps)) if random_imps else None

    def meets(rec) -> bool:
        if not rec or rec.get("R") is None or rec.get("improvement") is None:
            return False
        if rec.get("R_unreliable"):
            return False
        return rec["R"] >= min_recovery and rec["improvement"]["low"] > 0

    def imp(rec):
        if not rec or not rec.get("improvement"):
            return None
        return rec["improvement"]["estimate"]

    x_imp = imp(xfit)
    fixed_imps = [imp(by_tag.get(t)) for t in FIXED_TAGS]
    if meets(xfit) and x_imp is not None:
        beats_rand = rand_mean is None or x_imp > rand_mean
        beats_fixed = all(fi is None or x_imp > fi for fi in fixed_imps)
        if beats_rand and beats_fixed:
            return "selective_promising"
    for t in FIXED_TAGS:
        rec = by_tag.get(t)
        f_imp = imp(rec)
        if meets(rec) and f_imp is not None and (x_imp is None or f_imp >= x_imp):
            return "fixed_policy"
    return "not_localized"


def _fits_needed(penalty: dict, tau: float, confidence: float) -> int | None:
    """Smallest K in (current, 100] whose t-interval can clear the decision gap."""
    if not penalty or penalty.get("estimate") is None:
        return None
    est = float(penalty["estimate"])
    se_prompt = float(penalty.get("se_prompt") or 0.0)
    K = int(penalty.get("n_fits") or 1)
    se_fit = penalty.get("se_fit")
    s = 0.0 if se_fit is None else float(se_fit) * math.sqrt(max(K, 1))
    gap = est if est > tau else (tau - est)
    if gap <= 0:
        return None
    start = max(K + 1, 2)
    for k in range(start, FITS_NEEDED_CAP + 1):
        crit, _ = critical_value(confidence, k)
        se_k = math.sqrt((s / math.sqrt(k)) ** 2 + se_prompt ** 2)
        if crit * se_k < gap:
            return k
    return None


def penalty_decision(penalty: dict | None, tau: float) -> str | None:
    if not penalty:
        return None
    est, lo, hi = penalty.get("estimate"), penalty.get("low"), penalty.get("high")
    if hi is not None and float(hi) < tau:
        return "reuse_safe"
    if est is not None and lo is not None and float(est) > tau and float(lo) > 0:
        return "material"
    return "inconclusive"


# ---------------------------------------------------------------------------
# Pair summary
# ---------------------------------------------------------------------------

def summarize_pair(cells: list[dict], cfg: dict, method: str, source: str) -> dict:
    dec = _decision(cfg)
    seed = int(cfg.get("seed", 0))
    n_fits = int(cfg.get("n_fits", 1))
    mcfg = _method_cfg(cfg, method)
    kind = mcfg.get("kind")

    native = _fits_for(cells, "native", method, source, n_fits, match_source=False)
    transfer = _fits_for(cells, "transfer", method, source, n_fits, match_source=True)
    n_complete, needed_failed, notes = _pair_completeness(cells, method, source, n_fits, mcfg)

    paired_n, paired_t = [], []
    for k in range(n_fits):
        if _ok(native[k]) and _ok(transfer[k]):
            paired_n.append(native[k])
            paired_t.append(transfer[k])

    native_level = level_from_fits(paired_n, "kl", dec, seed) if paired_n else None
    transfer_level = level_from_fits(paired_t, "kl", dec, seed) if paired_t else None
    native_mean = _native_mean(paired_n)
    tau = tau_of(native_mean, dec)

    penalty = paired_contrast(paired_t, paired_n, "kl", dec, seed) if paired_n else None
    flip_pen = paired_contrast(paired_t, paired_n, "flip", dec, seed) if paired_n else None
    margin_pen = paired_contrast(paired_t, paired_n, "margin_delta", dec, seed) if paired_n else None
    per_domain = _domain_contrasts(paired_t, paired_n, "kl", dec, seed) if paired_n else {}

    per_fit_penalties = []
    for k in range(n_fits):
        if _ok(native[k]) and _ok(transfer[k]):
            per_fit_penalties.append(_paired_delta(transfer[k], native[k]))
        else:
            per_fit_penalties.append(None)

    native_fit_means = [domain_balanced_mean(c["examples"]) if _ok(c) else None for c in native]
    spread_vals = [v for v in native_fit_means if v is not None]
    fit_spread = float(np.std(spread_vals, ddof=1)) if len(spread_vals) >= 2 else (0.0 if spread_vals else None)

    gain = None
    vs_dynamic = None
    gain_defined = False
    if kind in LOW_VALUE_KINDS:
        nocal = _find(cells, "nocal", method=method, ignore_source=True)
        if _ok(nocal) and paired_n:
            gain = paired_contrast([nocal] * len(paired_n), paired_n, "kl", dec, seed)
            gain_defined = gain is not None
    elif kind == "w8a8" and mcfg.get("smooth_alpha") is not None:
        nos, ok_native = [], []
        for k in range(n_fits):
            c = _find(cells, "nosmooth", method=method, fit=k, ignore_source=True)
            if _ok(c) and _ok(native[k]):
                nos.append(c)
                ok_native.append(native[k])
        if nos:
            gain = paired_contrast(nos, ok_native, "kl", dec, seed)
            gain_defined = gain is not None
    elif kind == "w8a8":
        nocal = _find(cells, "nocal", method=method, ignore_source=True)
        if _ok(nocal) and paired_n:
            vs_dynamic = paired_contrast([nocal] * len(paired_n), paired_n, "kl", dec, seed)

    retained = None
    if gain is not None and penalty is not None and gain["estimate"] is not None and gain["estimate"] > 0:
        retained = 1.0 - penalty["estimate"] / gain["estimate"]

    penalty_rel = None
    if penalty is not None and native_mean not in (None, 0):
        penalty_rel = penalty["estimate"] / native_mean

    native0 = native[0] if native else None
    selfcheck = _find(cells, "selfcheck", method=method, fit=0, ignore_source=True)
    corrupt = _find(cells, "corrupt", method=method, fit=0, ignore_source=True)
    noise = _find(cells, "noise")
    noise_mean = domain_balanced_mean(noise["examples"]) if _ok(noise) else None
    selfcheck_missing = selfcheck is None or not _ok(selfcheck)
    corrupt_missing = corrupt is None or not _ok(corrupt)
    selfcheck_abs = None if selfcheck_missing else _selfcheck_diff(selfcheck, native0)
    corrupt_delta = None if corrupt_missing else _corrupt_delta(corrupt, native0)

    ranges = None
    range_cells_n, range_cells_r = [], []
    for k in range(n_fits):
        rc = _find(cells, "ranges", method=method, source=source, fit=k)
        if _ok(rc) and _ok(native[k]):
            range_cells_r.append(rc)
            range_cells_n.append(native[k])
    if range_cells_r:
        vs_nat = paired_contrast(range_cells_r, range_cells_n, "kl", dec, seed)
        vs_tr = None
        range_cells_t, range_cells_r2 = [], []
        for k in range(n_fits):
            rc = _find(cells, "ranges", method=method, source=source, fit=k)
            if _ok(rc) and _ok(transfer[k]):
                range_cells_r2.append(rc)
                range_cells_t.append(transfer[k])
        if range_cells_t:
            vs_tr = paired_contrast(range_cells_t, range_cells_r2, "kl", dec, seed)
        ranges = {"vs_native": vs_nat, "transfer_minus_ranges": vs_tr}

    n_blocks = _n_blocks_from_local(cells, method, source)
    conc = None
    if n_blocks:
        conc = _heldout_concentration(cells, cfg, method, source, n_blocks)

    tags = set()
    for c in cells:
        if c.get("kind") == "hybrid" and c.get("method") == method and c.get("source") == source:
            if c.get("tag"):
                tags.add(c["tag"])
    recovery = None
    if tags:
        by_tag = {}
        for tag in sorted(tags):
            by_tag[tag] = _recovery_for_tag(cells, method, source, tag, native, transfer, dec, seed)
        cheap_cells_h, cheap_cells_n = [], []
        for k in range(n_fits):
            ch = _find(cells, "cheap", method=method, fit=k, source=source, source_optional=True)
            if _ok(ch) and _ok(native[k]):
                cheap_cells_h.append(ch)
                cheap_cells_n.append(native[k])
        cheap = None
        if cheap_cells_h:
            cheap = {
                "residual": paired_contrast(cheap_cells_h, cheap_cells_n, "kl", dec, seed),
                "mean": _native_mean(cheap_cells_h),
            }
        rec_verdict = recovery_verdict(by_tag, dec["min_recovery"])
        cheap_flag = bool(cheap and cheap.get("residual") and cheap["residual"]["high"] < tau)
        recovery = {
            "by_tag": by_tag,
            "cheap": cheap,
            "verdict": rec_verdict,
            "cheap_refit_sufficient": cheap_flag,
            "concentration": conc,
            "n_blocks": n_blocks,
        }

    pair = {
        "method": method,
        "source": source,
        "kind": kind,
        "n_fits_required": n_fits,
        "n_complete_pairs": n_complete,
        "needed_failed": needed_failed,
        "incomplete_notes": notes,
        "native": native_level,
        "transfer": transfer_level,
        "native_mean": native_mean,
        "tau": tau,
        "penalty": penalty,
        "penalty_rel": penalty_rel,
        "per_fit_penalties": per_fit_penalties,
        "per_domain_penalties": per_domain,
        "flip_penalty": flip_pen,
        "margin_penalty": margin_pen,
        "gain": gain,
        "gain_defined": gain_defined,
        "vs_dynamic": vs_dynamic,
        "retained": retained,
        "fit_spread": fit_spread,
        "native_fit_means": native_fit_means,
        "selfcheck_missing": selfcheck_missing,
        "selfcheck_abs_diff": selfcheck_abs,
        "corrupt_missing": corrupt_missing,
        "corrupt_minus_native": corrupt_delta,
        "noise_mean": noise_mean,
        "ranges": ranges,
        "n_blocks": n_blocks,
        "concentration": conc,
        "recovery": recovery,
        "single_fit": bool(penalty and penalty.get("single_fit")),
        "primary": tuple(cfg.get("primary") or ()) == (method, source),
        "drift_ratio": None,
    }
    complete_pairs = n_complete >= n_fits and not needed_failed
    pair["penalty_verdict"] = penalty_decision(penalty, tau) if complete_pairs else None

    verdict = decide(pair, dec)
    pair["verdict"] = verdict["verdict"]
    pair["reason"] = verdict["reason"]
    pair["detectable"] = bool(penalty and penalty.get("low") is not None and penalty["low"] > 0)
    pair["fits_needed"] = None
    if pair["verdict"] == "inconclusive":
        pair["fits_needed"] = _fits_needed(penalty, tau, dec["confidence"])
    pair["needs_recovery"] = pair["verdict"] == "material"
    return pair


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_cells(run_dir) -> list[dict]:
    run_dir = Path(run_dir)
    cells_dir = run_dir / "cells"
    if not cells_dir.is_dir():
        return []
    out = []
    for path in sorted(cells_dir.glob("*.json")):
        with path.open() as f:
            out.append(json.load(f))
    return out


def decide(cell_summary: dict, decision_dict: dict) -> dict:
    """Apply verdicts in the specified order. Exhaustive and mutually exclusive."""
    dec = _decision(decision_dict)
    n_req = int(cell_summary.get("n_fits_required") or 0)
    n_ok = int(cell_summary.get("n_complete_pairs") or 0)
    if n_ok < n_req or cell_summary.get("needed_failed"):
        return {"verdict": "incomplete",
                "reason": f"complete native/transfer pairs {n_ok}/{n_req} or a needed cell failed"}

    tau = cell_summary.get("tau")
    if tau is None:
        tau = tau_of(cell_summary.get("native_mean"), dec)
    tau = float(tau)

    thresh = selfcheck_threshold(cell_summary.get("noise_mean"), cell_summary.get("native_mean"))
    if cell_summary.get("selfcheck_missing") or cell_summary.get("selfcheck_abs_diff") is None:
        return {"verdict": "invalid", "reason": "selfcheck missing"}
    if float(cell_summary["selfcheck_abs_diff"]) > thresh:
        return {"verdict": "invalid",
                "reason": f"|selfcheck-native0|={cell_summary['selfcheck_abs_diff']} > {thresh}"}

    kind = cell_summary.get("kind")
    gain = cell_summary.get("gain")
    if kind in LOW_VALUE_KINDS and gain is not None and gain.get("estimate") is not None \
            and float(gain["estimate"]) <= tau:
        return {"verdict": "low_value",
                "reason": f"gain {gain['estimate']} <= tau {tau}"}

    if cell_summary.get("corrupt_missing") or cell_summary.get("corrupt_minus_native") is None:
        return {"verdict": "invalid", "reason": "corrupt missing"}
    if float(cell_summary["corrupt_minus_native"]) <= tau:
        return {"verdict": "invalid",
                "reason": f"corrupt-native0={cell_summary['corrupt_minus_native']} <= tau={tau}"}

    penalty = cell_summary.get("penalty") or {}
    pv = penalty_decision(penalty, tau) or "inconclusive"
    est, lo, hi = penalty.get("estimate"), penalty.get("low"), penalty.get("high")
    if pv == "reuse_safe":
        return {"verdict": "reuse_safe", "reason": f"upper(P)={hi} < tau={tau}"}
    if pv == "material":
        return {"verdict": "material",
                "reason": f"estimate(P)={est} > tau={tau} and lower(P)={lo} > 0"}
    detectable = lo is not None and float(lo) > 0
    return {"verdict": "inconclusive",
            "reason": f"interval does not clear reuse or material thresholds; detectable={detectable}"}


def summarize(cells: list[dict], cfg_dict: dict) -> dict:
    cfg = cfg_dict
    methods = [m["name"] if isinstance(m, dict) else m for m in (cfg.get("methods") or [])]
    sources = list(cfg.get("sources") or [])
    for c in cells:
        if c.get("method") and c["method"] not in methods:
            methods.append(c["method"])
        if c.get("source") and c.get("kind") == "transfer" and c["source"] not in sources:
            sources.append(c["source"])
    pairs = []
    for method in methods:
        for source in sources:
            pairs.append(summarize_pair(cells, cfg, method, source))

    shift_cells = [c for c in cells if c.get("kind") == "shift"]
    shifts = []
    for c in shift_cells:
        shifts.append({
            "source": c.get("source"),
            "status": c.get("status"),
            "mean": domain_balanced_mean(c.get("examples") or []) if c.get("status") == "ok" else None,
            "cell": c.get("cell"),
        })
    noise = _find(cells, "noise")
    noise_summary = None
    if noise is not None:
        noise_summary = {
            "status": noise.get("status"),
            "mean": domain_balanced_mean(noise.get("examples") or []) if noise.get("status") == "ok" else None,
        }
    failed = [{"cell": c.get("cell"), "kind": c.get("kind"), "method": c.get("method"),
               "source": c.get("source"), "fit": c.get("fit"), "error": c.get("error")}
              for c in cells if c.get("status") == "failed"]
    skipped = [{"cell": c.get("cell"), "kind": c.get("kind"), "method": c.get("method"),
                "source": c.get("source"), "fit": c.get("fit"), "error": c.get("error")}
               for c in cells if c.get("status") == "skipped"]
    primary = list(cfg.get("primary") or [])
    primary_pair = None
    for p in pairs:
        if primary and p["method"] == primary[0] and p["source"] == primary[1]:
            primary_pair = p
            break
    return jsonable({
        "simulated_quantization": True,
        "label": "simulated quantization",
        "primary": primary,
        "primary_verdict": None if primary_pair is None else primary_pair.get("verdict"),
        "pairs": pairs,
        "shift": shifts,
        "noise": noise_summary,
        "failed": failed,
        "skipped": skipped,
        "n_cells": len(cells),
        "decision": _decision(cfg),
        "seed": cfg.get("seed", 0),
        "n_fits": cfg.get("n_fits"),
        "preset": cfg.get("preset"),
        "target": cfg.get("target"),
    })


def needs_recovery(cells, cfg_dict, method, source) -> bool:
    pair = summarize_pair(cells, cfg_dict, method, source)
    return pair.get("verdict") == "material"


def _load_json(path: Path):
    if not path.is_file():
        return None
    with path.open() as f:
        return json.load(f)


def _load_timing_rows(run_dir: Path) -> list[dict]:
    path = run_dir / "timing.jsonl"
    rows = []
    if path.is_file():
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _load_timing(run_dir: Path) -> dict:
    rows = _load_timing_rows(run_dir)
    total = 0.0
    by_stage = defaultdict(float)
    for row in rows:
        sec = float(row.get("seconds") or 0.0)
        total += sec
        by_stage[str(row.get("stage"))] += sec
    return {"total_seconds": total, "by_stage": dict(by_stage), "n_rows": len(rows)}


def _scalar_fields(data: dict) -> dict:
    out = {}
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, dict):
            nested = _scalar_fields(v)
            if nested:
                out[k] = nested
    return out


def _top_numeric(scalars: dict) -> dict:
    out = {}
    for k, v in (scalars or {}).items():
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            out[k] = float(v)
    return out


def _load_drift(run_dir: Path) -> list[dict]:
    d = run_dir / "drift"
    if not d.is_dir():
        return []
    rows = []
    for path in sorted(d.glob("*.json")):
        obj = _load_json(path) or {}
        rows.append({
            "name": path.stem,
            "kind": obj.get("kind"),
            "source": obj.get("source"),
            "method": obj.get("method"),
            "fit": obj.get("fit"),
            "baseline": obj.get("baseline"),
            "scalars": _scalar_fields(obj.get("data") or {}),
        })
    return rows


def _mean_fields(rows: list[dict]) -> dict:
    acc: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for k, v in _top_numeric(row.get("scalars") or {}).items():
            acc[k].append(v)
    return {k: float(np.mean(vs)) for k, vs in acc.items() if vs}


def _ratio_fields(num: dict, den: dict) -> dict:
    out = {}
    for k, v in num.items():
        d = den.get(k)
        if d is None or d == 0 or not math.isfinite(float(d)):
            out[k] = None
        else:
            out[k] = float(v) / float(d)
    return out


def compare_drift(rows: list[dict]) -> list[dict]:
    """Average top-level numeric drift fields over fits; ratio stats/state to baseline."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row.get("kind"), row.get("method"), row.get("source"), bool(row.get("baseline")))
        groups[key].append(row)

    baselines = {}
    for (kind, method, source, baseline), grp in groups.items():
        if baseline:
            baselines[(kind, method)] = _mean_fields(grp)

    out = []
    for (kind, method, source, baseline), grp in sorted(groups.items(), key=lambda kv: (
            str(kv[0][0]), str(kv[0][1]), str(kv[0][2]), kv[0][3])):
        means = _mean_fields(grp)
        item = {
            "kind": kind,
            "method": method,
            "source": source,
            "baseline": baseline,
            "n": len(grp),
            "mean": means,
        }
        if kind in ("stats", "state") and not baseline:
            base = baselines.get((kind, method))
            item["ratio"] = None if not base else _ratio_fields(means, base)
        out.append(item)
    return out


def _lookup_comparison(comparison: list[dict], kind, method, source, baseline=False) -> dict | None:
    for row in comparison:
        if (row.get("kind") == kind and row.get("method") == method
                and row.get("source") == source and bool(row.get("baseline")) == bool(baseline)):
            return row
    return None


def attach_drift(summary: dict, drift_rows: list[dict], cfg: dict | None = None) -> dict:
    comparison = compare_drift(drift_rows)
    summary["drift"] = drift_rows
    summary["drift_comparison"] = comparison
    methods = {}
    if cfg:
        for m in cfg.get("methods") or []:
            if isinstance(m, dict):
                methods[m.get("name")] = m
    for pair in summary.get("pairs") or []:
        method, source = pair.get("method"), pair.get("source")
        kind = pair.get("kind") or (methods.get(method) or {}).get("kind")
        stats = _lookup_comparison(comparison, "stats", None, source, False)
        state = _lookup_comparison(comparison, "state", method, source, False)
        stats_ratio = None if not stats or not stats.get("ratio") else stats["ratio"].get("median_mean_abs")
        state_ratio = {}
        sratio = (state or {}).get("ratio") or {}
        if kind == "awq":
            state_ratio = {
                "frac_alpha_changed": sratio.get("frac_alpha_changed"),
                "regret": sratio.get("regret"),
            }
        elif kind == "w8a8":
            state_ratio = {
                "median_abs_log_act_max_ratio": sratio.get("median_abs_log_act_max_ratio"),
            }
        elif kind == "gptq":
            state_ratio = {"median_rel_gram": sratio.get("median_rel_gram")}
        pair["drift_ratio"] = {
            "stats_median_mean_abs": stats_ratio,
            **state_ratio,
        }
    return summary


def _fmt(x, digits=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return "—"
    return f"{v:.{digits}g}"


def _fmt_pct_ci(penalty, native_mean):
    if not penalty or native_mean in (None, 0):
        if not penalty:
            return "—"
        return f"{_fmt(penalty.get('estimate'))} [{_fmt(penalty.get('low'))}, {_fmt(penalty.get('high'))}]"
    scale = 100.0 / float(native_mean)
    est = None if penalty.get("estimate") is None else penalty["estimate"] * scale
    lo = None if penalty.get("low") is None else penalty["low"] * scale
    hi = None if penalty.get("high") is None else penalty["high"] * scale
    return f"{_fmt(est)} [{_fmt(lo)}, {_fmt(hi)}]"


def _tb_ends(error) -> tuple[str, str]:
    if not error:
        return "", ""
    lines = [ln.rstrip() for ln in str(error).splitlines() if ln.strip()]
    if not lines:
        return "", ""
    return lines[0], lines[-1]


def _shift_mean(summary, source):
    for s in summary.get("shift") or []:
        if s.get("source") == source:
            return s.get("mean")
    return None


def _weight_rel(summary, source):
    for row in summary.get("drift_comparison") or []:
        if row.get("kind") == "weight" and row.get("source") == source and not row.get("baseline"):
            return (row.get("mean") or {}).get("rel_l2")
    return None


def render_report(summary: dict) -> str:
    lines = []
    run_id = summary.get("run_id") or "?"
    status = summary.get("status") or "?"
    preset = summary.get("preset") or "?"
    target = summary.get("target") or "?"
    primary = summary.get("primary") or []
    lines.append(f"# Calibration transfer `{run_id}`")
    lines.append("")
    lines.append(f"status={status}  preset={preset}  target={target}  "
                 f"primary={primary[0] if primary else '?'}/{primary[1] if len(primary) > 1 else '?'}  "
                 f"verdict={summary.get('primary_verdict')}")
    lines.append("Quality numbers are simulated quantization, not packed-kernel runtime.")
    lines.append("")

    lines.append("## Overview")
    lines.append("")
    lines.append("| method | source | weight drift | shift KL | native KL | penalty % | tau % | retained | verdict |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in summary.get("pairs") or []:
        native = p.get("native_mean")
        tau = p.get("tau")
        tau_pct = None if native in (None, 0) or tau is None else 100.0 * float(tau) / float(native)
        native_kl = None if not p.get("native") else p["native"].get("estimate")
        if native_kl is None:
            native_kl = native
        lines.append(
            f"| {p.get('method')} | {p.get('source')} | {_fmt(_weight_rel(summary, p.get('source')))} | "
            f"{_fmt(_shift_mean(summary, p.get('source')))} | {_fmt(native_kl)} | "
            f"{_fmt_pct_ci(p.get('penalty'), native)} | {_fmt(tau_pct)} | {_fmt(p.get('retained'))} | "
            f"{p.get('verdict')} |"
        )
    lines.append("")
    lines.append("Legend: penalty % and tau % are relative to native KL. "
                 "reuse_safe = upper(P) < tau; material = P > tau and lower(P) > 0; "
                 "low_value = AWQ/GPTQ gain <= tau; invalid = selfcheck or corrupt control failed. "
                 "Retained = 1 - P/gain.")
    lines.append("")

    lines.append("## Per-domain penalties")
    lines.append("")
    lines.append("| method | source | domain | penalty |")
    lines.append("| --- | --- | --- | --- |")
    any_dom = False
    for p in summary.get("pairs") or []:
        for domain, iv in (p.get("per_domain_penalties") or {}).items():
            any_dom = True
            est = None if not iv else iv.get("estimate")
            lo = None if not iv else iv.get("low")
            hi = None if not iv else iv.get("high")
            lines.append(f"| {p.get('method')} | {p.get('source')} | {domain} | "
                         f"{_fmt(est)} [{_fmt(lo)}, {_fmt(hi)}] |")
    if not any_dom:
        lines.append("| — | — | — | — |")
    lines.append("")

    lines.append("## Drift vs resampling")
    lines.append("")
    lines.append("| kind | method | source | field | mean | baseline | ratio |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    comparison = summary.get("drift_comparison") or []
    base_means = {(r.get("kind"), r.get("method")): r.get("mean") or {}
                  for r in comparison if r.get("baseline")}
    any_drift = False
    for row in comparison:
        if row.get("baseline"):
            continue
        means = row.get("mean") or {}
        ratios = row.get("ratio") or {}
        bmean = base_means.get((row.get("kind"), row.get("method"))) or {}
        fields = list(means)
        if row.get("kind") == "weight":
            fields = [f for f in ("rel_l2", "frac_code_changed", "frac_unchanged") if f in means] or fields
        elif row.get("kind") == "stats":
            fields = [f for f in ("median_mean_abs", "median_max_abs", "median_overlap") if f in means] or fields
        elif row.get("kind") == "state":
            prefer = ("frac_alpha_changed", "regret", "median_abs_log_act_max_ratio", "median_rel_gram")
            fields = [f for f in prefer if f in means] or fields
        for field in fields:
            any_drift = True
            lines.append(
                f"| {row.get('kind')} | {row.get('method') or '—'} | {row.get('source')} | {field} | "
                f"{_fmt(means.get(field))} | {_fmt(bmean.get(field))} | {_fmt(ratios.get(field))} |"
            )
    if not any_drift:
        lines.append("| — | — | — | — | — | — | — |")
    lines.append("")

    rec_pairs = [p for p in (summary.get("pairs") or []) if p.get("recovery")]
    if rec_pairs:
        lines.append("## Recovery")
        lines.append("")
        for p in rec_pairs:
            rec = p["recovery"]
            conc = (p.get("concentration") or rec.get("concentration") or {})
            lines.append(f"### {p.get('method')} / {p.get('source')}")
            lines.append("")
            lines.append(f"verdict={rec.get('verdict')}  cheap_refit_sufficient={rec.get('cheap_refit_sufficient')}  "
                         f"concentration={_fmt(conc.get('mean'))}  n_blocks={p.get('n_blocks')}")
            lines.append("")
            lines.append("| tag | R | unreliable | improvement | residual |")
            lines.append("| --- | --- | --- | --- | --- |")
            for tag, info in (rec.get("by_tag") or {}).items():
                if not info:
                    continue
                imp, res = info.get("improvement") or {}, info.get("residual") or {}
                lines.append(
                    f"| {tag} | {_fmt(info.get('R'))} | {info.get('R_unreliable')} | "
                    f"{_fmt(imp.get('estimate'))} [{_fmt(imp.get('low'))}, {_fmt(imp.get('high'))}] | "
                    f"{_fmt(res.get('estimate'))} [{_fmt(res.get('low'))}, {_fmt(res.get('high'))}] |"
                )
            lines.append("")

    conc_only = [p for p in (summary.get("pairs") or [])
                 if p.get("concentration") and not p.get("recovery")]
    if conc_only:
        lines.append("## Concentration")
        lines.append("")
        lines.append("| method | source | n_blocks | concentration |")
        lines.append("| --- | --- | --- | --- |")
        for p in conc_only:
            lines.append(f"| {p.get('method')} | {p.get('source')} | {p.get('n_blocks')} | "
                         f"{_fmt((p.get('concentration') or {}).get('mean'))} |")
        lines.append("")

    timing = summary.get("timing") or {}
    lines.append("## Timing")
    lines.append("")
    lines.append(f"total_seconds={_fmt(timing.get('total_seconds'))}")
    for stage, sec in sorted((timing.get("by_stage") or {}).items()):
        lines.append(f"- {stage}: {_fmt(sec)}")
    lines.append("")

    lines.append("## Failures")
    lines.append("")
    failed = summary.get("failed") or []
    skipped = summary.get("skipped") or []
    if not failed and not skipped:
        lines.append("None.")
    for c in failed:
        first, last = _tb_ends(c.get("error"))
        lines.append(f"- FAILED `{c.get('cell')}`: {first} | {last}")
    for c in skipped:
        first, last = _tb_ends(c.get("error"))
        lines.append(f"- SKIPPED `{c.get('cell')}`: {first} | {last}")
    lines.append("")
    return "\n".join(lines)


def write_report(run_dir) -> dict:
    run_dir = Path(run_dir)
    manifest = _load_json(run_dir / "manifest.json") or {}
    cfg = manifest.get("config") or {}
    cells = load_cells(run_dir)
    summary = summarize(cells, cfg)
    summary["run_id"] = manifest.get("run_id")
    summary["status"] = manifest.get("status")
    summary["fingerprint"] = manifest.get("fingerprint")
    summary["timing"] = _load_timing(run_dir)
    attach_drift(summary, _load_drift(run_dir), cfg)
    summary["simulated_quantization"] = True
    summary = jsonable(summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (run_dir / "report.md").write_text(render_report(summary))
    return summary


# ---------------------------------------------------------------------------
# Cost forecast from a smoke run
# ---------------------------------------------------------------------------

def _cfg_methods(cfg: dict) -> list[dict]:
    out = []
    for m in cfg.get("methods") or []:
        if isinstance(m, dict):
            out.append(m)
        else:
            out.append({"name": m, "kind": None, "smooth_alpha": None})
    return out


def _token_stats(data_doc: dict | None) -> dict:
    payload = {}
    if isinstance(data_doc, dict):
        payload = data_doc.get("payload") or data_doc
    calib = payload.get("calib") or []
    evals = payload.get("eval") or []
    calib_tokens = [sum(len(ex.get("ids") or []) for ex in fit) for fit in calib]
    static, onpol = [], []
    gen = 0
    for ex in evals:
        n = len(ex.get("ids") or [])
        if str(ex.get("domain") or "").startswith("onpolicy"):
            onpol.append(n)
            gen += max(0, n - int(ex.get("n_prompt") or 0))
        else:
            static.append(n)
    return {
        "n_fits": len(calib),
        "calib_tokens_per_fit": float(np.mean(calib_tokens)) if calib_tokens else 0.0,
        "calib_tokens_total": float(sum(calib_tokens)),
        "eval_tokens": float(sum(len(ex.get("ids") or []) for ex in evals)),
        "n_eval": len(evals),
        "static_tokens": float(sum(static)),
        "n_static": len(static),
        "onpolicy_tokens": float(sum(onpol)),
        "n_onpolicy": len(onpol),
        "generated_tokens": float(gen),
    }


def _target_token_stats(smoke_cfg: dict, target_cfg: dict, smoke_tok: dict) -> dict:
    s_calib = float(smoke_cfg.get("calib_tokens_per_domain") or 0.0) or 1.0
    t_calib = float(target_cfg.get("calib_tokens_per_domain") or s_calib)
    calib_scale = t_calib / s_calib
    s_eval_n = max(int(smoke_cfg.get("eval_per_domain") or 0), 1)
    t_eval_n = int(target_cfg.get("eval_per_domain") or s_eval_n)
    s_on_n = max(int(smoke_cfg.get("onpolicy_per_domain") or 0), 1)
    t_on_n = int(target_cfg.get("onpolicy_per_domain") or 0)
    s_max_new = max(int(smoke_cfg.get("onpolicy_max_new") or 0), 1)
    t_max_new = int(target_cfg.get("onpolicy_max_new") or s_max_new)
    static_mean = (smoke_tok["static_tokens"] / smoke_tok["n_static"]) if smoke_tok["n_static"] else 0.0
    on_mean = (smoke_tok["onpolicy_tokens"] / smoke_tok["n_onpolicy"]) if smoke_tok["n_onpolicy"] else 0.0
    gen_mean = (smoke_tok["generated_tokens"] / smoke_tok["n_onpolicy"]) if smoke_tok["n_onpolicy"] else 0.0
    n_static = 2 * t_eval_n
    n_on = 2 * t_on_n
    static_tokens = static_mean * n_static
    on_tokens = on_mean * n_on * (t_max_new / s_max_new if smoke_tok["n_onpolicy"] else 1.0)
    gen_tokens = gen_mean * n_on * (t_max_new / s_max_new if smoke_tok["n_onpolicy"] else 1.0)
    n_fits = int(target_cfg.get("n_fits") or smoke_tok["n_fits"] or 1)
    calib_per_fit = smoke_tok["calib_tokens_per_fit"] * calib_scale
    return {
        "n_fits": n_fits,
        "calib_tokens_per_fit": calib_per_fit,
        "eval_tokens": static_tokens + on_tokens,
        "generated_tokens": gen_tokens,
        "n_sources": len(target_cfg.get("sources") or []),
        "n_methods": len(_cfg_methods(target_cfg)),
        "n_checkpoints": 1 + len(target_cfg.get("sources") or []),
    }


def _stage_seconds(rows: list[dict]) -> dict[str, list[float]]:
    by = defaultdict(list)
    for row in rows:
        by[str(row.get("stage"))].append(float(row.get("seconds") or 0.0))
    return by


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _n_base_eval_cells(cfg: dict) -> dict[str, int]:
    n_fits = int(cfg.get("n_fits") or 1)
    methods = _cfg_methods(cfg)
    sources = list(cfg.get("sources") or [])
    counts = {
        "eval:shift": len(sources),
        "eval:noise": 1,
        "eval:nocal": len(methods),
        "eval:native": n_fits * len(methods),
        "eval:selfcheck": len(methods),
        "eval:corrupt": len(methods),
        "eval:transfer": n_fits * len(methods) * len(sources),
        "eval:nosmooth": 0,
    }
    for m in methods:
        if m.get("kind") == "w8a8" and m.get("smooth_alpha") is not None:
            counts["eval:nosmooth"] += n_fits
    return counts


def _n_recovery_cells_per_pair(cfg: dict, method: dict) -> dict[str, int]:
    n_fits = int(cfg.get("n_fits") or 1)
    n_rand = int(cfg.get("n_random_sets") or 0)
    n_tags = 4 + n_rand  # xfit, first, last, uniform, random*
    out = {
        "eval:hybrid": n_fits * n_tags,
        "eval:cheap": n_fits,
        "cheap_fit": n_fits,
        "eval:ranges": 0,
    }
    if method.get("kind") == "w8a8" and method.get("smooth_alpha") is not None:
        out["eval:ranges"] = n_fits
    return out


def forecast(run_dir, target_cfg_dict) -> dict:
    """Estimate GPU seconds and cost of target_cfg from a smoke run."""
    run_dir = Path(run_dir)
    manifest = _load_json(run_dir / "manifest.json") or {}
    smoke_cfg = dict(manifest.get("config") or {})
    target = dict(target_cfg_dict or {})
    rows = _load_timing_rows(run_dir)
    tok = _token_stats(_load_json(run_dir / "data.json"))
    tgt_tok = _target_token_stats(smoke_cfg, target, tok)
    by = _stage_seconds(rows)

    smoke_fits = int(smoke_cfg.get("n_fits") or tok["n_fits"] or 1)
    smoke_sources = list(smoke_cfg.get("sources") or [])
    smoke_ckpts = 1 + len(smoke_sources)
    smoke_methods = _cfg_methods(smoke_cfg)
    smoke_eval_tokens = tok["eval_tokens"] or 1.0
    eval_scale = (tgt_tok["eval_tokens"] or 0.0) / smoke_eval_tokens

    smoke_calib_total = (tok["calib_tokens_per_fit"] or 0.0) * smoke_fits * smoke_ckpts
    tgt_calib_total = (tgt_tok["calib_tokens_per_fit"] or 0.0) * tgt_tok["n_fits"] * tgt_tok["n_checkpoints"]
    calib_scale = (tgt_calib_total / smoke_calib_total) if smoke_calib_total else 0.0

    by_stage = {}
    collect = sum(by.get("collect_stats") or [])
    by_stage["collect_stats"] = collect * calib_scale

    smoke_fit_by_method = defaultdict(float)
    for row in rows:
        if row.get("stage") == "fit":
            smoke_fit_by_method[row.get("method")] += float(row.get("seconds") or 0.0)
    fit_total = 0.0
    tgt_methods = _cfg_methods(target)
    for m in tgt_methods:
        name = m.get("name")
        observed = smoke_fit_by_method.get(name)
        if observed is None:
            # Fall back to mean fit time of observed methods with the same kind, else overall mean.
            same = [smoke_fit_by_method[sm.get("name")] for sm in smoke_methods
                    if sm.get("kind") == m.get("kind") and sm.get("name") in smoke_fit_by_method]
            if same:
                per = float(np.mean(same)) / max(smoke_fits * smoke_ckpts, 1)
            else:
                all_fit = list(smoke_fit_by_method.values())
                per = (float(np.mean(all_fit)) / max(smoke_fits * smoke_ckpts, 1)) if all_fit else 0.0
            fit_total += per * tgt_tok["n_fits"] * tgt_tok["n_checkpoints"] * (
                (tgt_tok["calib_tokens_per_fit"] / tok["calib_tokens_per_fit"])
                if tok["calib_tokens_per_fit"] else 1.0)
        else:
            fit_total += observed * calib_scale
    by_stage["fit"] = fit_total

    load_mean = _mean(by.get("load") or [])
    n_loads = tgt_tok["n_checkpoints"] + 1  # target load for data, sources, target reload for eval
    by_stage["load"] = load_mean * n_loads

    gen = tok["generated_tokens"] or 0.0
    onpolicy_obs = sum(by.get("onpolicy") or [])
    if gen > 0:
        by_stage["onpolicy"] = onpolicy_obs * ((tgt_tok["generated_tokens"] or 0.0) / gen)
    else:
        by_stage["onpolicy"] = onpolicy_obs

    smoke_eval_counts = _n_base_eval_cells(smoke_cfg)
    tgt_eval_counts = _n_base_eval_cells(target)
    for stage, n_tgt in tgt_eval_counts.items():
        observed = by.get(stage) or []
        n_smoke = smoke_eval_counts.get(stage) or len(observed) or 1
        per_cell = (sum(observed) / n_smoke) if observed else 0.0
        by_stage[stage] = per_cell * eval_scale * n_tgt

    wd = by.get("weight_drift") or []
    by_stage["weight_drift"] = _mean(wd) * tgt_tok["n_sources"]

    base_seconds = float(sum(by_stage.values()))
    usd = float(target.get("usd_per_hour") or smoke_cfg.get("usd_per_hour") or 0.0)
    base_cost = base_seconds / 3600.0 * usd

    rec_unit = {}
    for stage in RECOVERY_STAGES:
        observed = by.get(stage) or []
        rec_unit[stage] = _mean(observed) * (eval_scale if stage != "cheap_fit" else (
            (tgt_tok["calib_tokens_per_fit"] / tok["calib_tokens_per_fit"])
            if tok["calib_tokens_per_fit"] else 1.0))

    recovery = []
    rec_seconds_one = {}
    for method in tgt_methods:
        for source in (target.get("sources") or []):
            counts = _n_recovery_cells_per_pair(target, method)
            sec = 0.0
            detail = {}
            for stage, n in counts.items():
                part = rec_unit.get(stage, 0.0) * n
                detail[stage] = part
                sec += part
            rec_seconds_one[f"{method.get('name')}/{source}"] = sec
            recovery.append({
                "method": method.get("name"),
                "source": source,
                "seconds": sec,
                "cost_usd": sec / 3600.0 * usd,
                "by_stage": detail,
            })

    return jsonable({
        "gpu_seconds": base_seconds,
        "cost_usd": base_cost,
        "usd_per_hour": usd,
        "by_stage": by_stage,
        "recovery_per_pair": recovery,
        "smoke_tokens": tok,
        "target_tokens": tgt_tok,
        "eval_scale": eval_scale,
        "calib_scale": calib_scale,
        "excluded_recovery_from_base": True,
    })


def main(argv=None) -> int:
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="Summarize a calibration-transfer run.")
    ap.add_argument("run_dir")
    ap.add_argument("--forecast", default=None, help="preset name whose cost to estimate from this run")
    args = ap.parse_args(argv)
    write_report(args.run_dir)
    if args.forecast:
        from .config import PRESETS
        if args.forecast not in PRESETS:
            print(f"unknown preset {args.forecast}", file=sys.stderr)
            return 2
        result = forecast(args.run_dir, PRESETS[args.forecast].to_dict())
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
