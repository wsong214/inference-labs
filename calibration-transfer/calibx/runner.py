"""Resumable experiment driver. One model is resident at a time."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import time
import traceback
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch

from . import analysis, data, drift, methods
from .config import PRESETS, ExperimentConfig
from .evaluate import Evaluator, noise_floor, shift_to
from .model import load_model, make_batches
from .stats import collect_block
from .types import CalibState, Dataset, GroupStats


class BudgetExceeded(Exception):
    pass


def source_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def save_tensor_cache(payload, path: Path) -> None:
    # A killed worker must never leave a partial file marked as resumable.
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def cell_id(kind, method=None, source=None, fit=None, tag=None) -> str:
    return "__".join(str(x) for x in (kind, method, source, None if fit is None else f"f{fit}", tag) if x is not None)


def fit_all(model, examples, cfgs, source, fit, batch_tokens, seed):
    """One unquantized pass; fit every method on the same statistics."""
    batches = make_batches(examples, batch_tokens, model.device)
    need = methods.needs(cfgs)
    hs = [model.embed(b) for b in batches]
    blocks = {c.name: [] for c in cfgs}
    spent = {c.name: 0.0 for c in cfgs}
    kept, t_stats = [], 0.0
    for i in range(model.n_blocks):
        t = time.perf_counter()
        st, hs = collect_block(model, i, hs, batches, seed=seed * 100 + fit, **need)
        t_stats += time.perf_counter() - t
        for c in cfgs:
            t = time.perf_counter()
            blocks[c.name].append(methods.fit_block(c, model, i, st))
            spent[c.name] += time.perf_counter() - t
        keep_seq = any(c.observer != "max" for c in cfgs)
        kept.append({g: GroupStats(s.n, s.mean_abs, s.max_abs, s.seq_max if keep_seq else s.max_abs[None])
                     for g, s in st.items()})
    states = {n: CalibState(n, source, fit, b) for n, b in blocks.items()}
    return states, kept, t_stats, spent


class Runner:
    def __init__(self, cfg: ExperimentConfig, out: Path, device="cpu", checkpoint=lambda: None,
                 loader=load_model, tokenizer=None, data_loader=None):
        self.cfg, self.out, self.device = cfg, Path(out), device
        self.commit, self.loader = checkpoint, loader
        self.tokenizer, self.data_loader = tokenizer, data_loader
        self.t0 = time.time()
        self.prior = 0.0

    # ---------- bookkeeping ----------
    def _manifest(self):
        path = self.out / "manifest.json"
        ident = {"fingerprint": self.cfg.fingerprint(), "source_hash": source_hash()}
        if path.exists():
            m = json.loads(path.read_text())
            if any(m[k] != v for k, v in ident.items()):
                raise RuntimeError(f"{self.out} was made with different code or settings; use a new run id")
            self.prior = m.get("elapsed", 0.0)
        else:
            import transformers
            m = {"run_id": self.out.name, "config": self.cfg.to_dict(), **ident, "simulated_quantization": True,
                 "env": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__, "device": self.device, "dtype": self.cfg.dtype,
                         "gpu": torch.cuda.get_device_name() if self.device.startswith("cuda") else None}}
        self.manifest = m
        self._status("running")

    def elapsed(self):
        return self.prior + time.time() - self.t0

    def _status(self, status, **extra):
        self.manifest.update(status=status, elapsed=self.elapsed(), **extra)
        write_json(self.out / "manifest.json", self.manifest)
        self.commit()

    def _check_budget(self):
        # Stop with 5% in reserve so results can be written.
        if self.elapsed() / 3600 * self.cfg.usd_per_hour > 0.95 * self.cfg.budget_usd:
            raise BudgetExceeded

    def _log(self, stage, seconds, method=None, source=None, fit=None):
        with open(self.out / "timing.jsonl", "a") as f:
            f.write(json.dumps({"stage": stage, "method": method, "source": source, "fit": fit,
                                "seconds": seconds}) + "\n")

    @contextmanager
    def timed(self, stage, **kw):
        t = time.perf_counter()
        yield
        self._log(stage, time.perf_counter() - t, **kw)

    def _path(self, cid):
        return self.out / "cells" / f"{cid}.json"

    def done(self, *key):
        p = self._path(cell_id(*key))
        return p.exists() and json.loads(p.read_text())["status"] == "ok"

    def cell(self, kind, fn, method=None, source=None, fit=None, tag=None, blocks=None):
        cid = cell_id(kind, method, source, fit, tag)
        if self.done(kind, method, source, fit, tag):
            return json.loads(self._path(cid).read_text())
        self._check_budget()
        rec = {"cell": cid, "kind": kind, "method": method, "source": source, "fit": fit, "tag": tag,
               "blocks": blocks, "status": "ok", "error": None, "examples": [], "local": None,
               "local_ids": [], "seconds": 0.0}
        t = time.perf_counter()
        try:
            res = fn()
            rec.update(res if isinstance(res, dict) else {"examples": res})
            if any(not (e["kl"] == e["kl"] and abs(e["kl"]) != float("inf")) for e in rec["examples"]):
                raise FloatingPointError("non-finite KL")
        except Exception:
            rec.update(status="failed", error=traceback.format_exc(limit=8), examples=[], local=None)
            print(f"FAILED {cid}\n{rec['error']}", flush=True)
        rec["seconds"] = time.perf_counter() - t
        write_json(self._path(cid), rec)
        self._log(f"eval:{kind}", rec["seconds"], method, source, fit)
        self._status("running")
        print(f"[{self.elapsed():7.0f}s] {cid} {rec['status']}", flush=True)
        return rec

    def drift_file(self, kind, fn, source, method=None, fit=None, baseline=False):
        p = self.out / "drift" / f"{cell_id(kind, method, source, fit, 'baseline' if baseline else None)}.json"
        if not p.exists():
            write_json(p, {"kind": kind, "source": source, "method": method, "fit": fit,
                           "baseline": baseline, "data": fn()})

    # ---------- state storage ----------
    def _spath(self, method, who, fit):
        return self.out / "cache" / f"{who}__{method}__f{fit}.pt"

    def _tpath(self, who, fit):
        return self.out / "cache" / f"{who}__stats__f{fit}.pt"

    def state(self, method, who, fit):
        return CalibState.load(self._spath(method, who, fit))

    def stats(self, who, fit):
        raw = torch.load(self._tpath(who, fit), weights_only=True)
        return [{g: GroupStats(**v) for g, v in b.items()} for b in raw]

    def fitted(self, who):
        return all(self._tpath(who, k).exists() and all(self._spath(m.name, who, k).exists() for m in self.cfg.methods)
                   for k in range(self.cfg.n_fits))

    def fit(self, model, who):
        for k in range(self.cfg.n_fits):
            if self._tpath(who, k).exists() and all(
                self._spath(method.name, who, k).exists() for method in self.cfg.methods
            ):
                continue
            self._check_budget()
            states, st, t_stats, spent = fit_all(model, self.ds.calib[k], self.cfg.methods, who, k,
                                                 self.cfg.batch_tokens, self.cfg.seed)
            self._log("collect_stats", t_stats, source=who, fit=k)
            for n, s in states.items():
                s.save(self._spath(n, who, k))
                self._log("fit", spent[n], n, who, k)
            save_tensor_cache([{g: {"n": v.n, "mean_abs": v.mean_abs, "max_abs": v.max_abs, "seq_max": v.seq_max}
                         for g, v in b.items()} for b in st], self._tpath(who, k))
            self._status("running")

    # ---------- models and data ----------
    @contextmanager
    def model(self, name):
        with self.timed("load", source=name):
            m = self.loader(self.cfg.checkpoint(name), self.cfg.dtype, self.device)
        try:
            yield m
        finally:
            m.layers.clear()
            m.hf = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _is_tiny(self):
        return self.cfg.checkpoint(self.cfg.target).repo == "tiny"

    def _build_data(self, model):
        if self._is_tiny():
            ds, prompts = data.tiny_dataset(self.cfg)
            eos = [0]
        else:
            tok = self.tokenizer
            if tok is None:
                from transformers import AutoTokenizer
                c = self.cfg.checkpoint(self.cfg.target)
                tok = AutoTokenizer.from_pretrained(c.repo, revision=c.revision)
            ds, prompts = data.build_dataset(self.cfg, tok, self.data_loader)
            eos = [tok.eos_token_id]
            eot = tok.convert_tokens_to_ids("<|eot_id|>")
            if isinstance(eot, int) and eot != tok.unk_token_id and eot not in eos:
                eos.append(eot)
        with self.timed("onpolicy"):
            gen = data.freeze_onpolicy(model, prompts, self.cfg, eos)
        return Dataset(ds.calib, ds.eval + gen)

    def _reader(self, name):
        c = self.cfg.checkpoint(name)
        if c.repo == "tiny":
            return drift.model_reader(self.loader(c, self.cfg.dtype, "cpu"))
        return drift.safetensors_reader(c.repo, c.revision)

    # ---------- phases ----------
    def ordered_sources(self):
        p = self.cfg.primary[1]
        return [p] + [s for s in self.cfg.sources if s != p]

    def ordered_methods(self):
        return sorted(self.cfg.methods, key=lambda m: m.name != self.cfg.primary[0])

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self._manifest()
        try:
            self._run()
            failed = [c["cell"] for c in analysis.load_cells(self.out) if c["status"] == "failed"]
            self._status("complete_with_failures" if failed else "complete", failed=failed)
        except BudgetExceeded:
            self._status("stopped_budget")
        except BaseException:
            self._status("failed", error=traceback.format_exc(limit=8))
            raise
        finally:
            analysis.write_report(self.out)
            self.commit()
        return self.manifest["status"]

    def _run(self):
        cfg = self.cfg
        dpath, bpath = self.out / "data.json", self.out / "cache" / "target_ref.pt"
        bpath.parent.mkdir(parents=True, exist_ok=True)
        if not (dpath.exists() and bpath.exists()):
            with self.model(cfg.target) as m:
                if not dpath.exists():
                    data.save_dataset(self._build_data(m), dpath)
                self.ds = data.load_dataset(dpath)
                save_tensor_cache(Evaluator(m, self.ds.eval, cfg.batch_tokens).store_reference_for_shift(), bpath)
                self.fit(m, cfg.target)
        self.ds = data.load_dataset(dpath)

        for src in self.ordered_sources():
            if self.fitted(src) and self.done("shift", None, src):
                continue
            with self.model(src) as m:
                self.fit(m, src)
                self.cell("shift", lambda: shift_to(torch.load(bpath, weights_only=True),
                                                    Evaluator(m, self.ds.eval, cfg.batch_tokens)), source=src)

        with self.model(cfg.target) as m:
            self.fit(m, cfg.target)
            local_ids, seen = [], {}
            for e in self.ds.eval:
                seen[e.domain] = seen.get(e.domain, 0) + 1
                if seen[e.domain] <= cfg.local_eval_per_domain:
                    local_ids.append(e.id)
            ev = Evaluator(m, self.ds.eval, cfg.batch_tokens, local_ids)
            by_id = {e.id: e for e in self.ds.eval}
            self.cell("noise", lambda: noise_floor(m, [by_id[i] for i in local_ids], cfg.batch_tokens))

            # Primary pair first so a budget stop still leaves it complete.
            pairs = [(mc, s) for s in self.ordered_sources() for mc in self.ordered_methods()]
            for mc, src in pairs:
                self._controls(ev, mc)
                for k in range(cfg.n_fits):
                    self.cell("transfer", lambda: ev.evaluate(mc, self.state(mc.name, src, k), local=True),
                              mc.name, src, k)
                    self.drift_file("state", lambda: drift.state_drift(
                        mc, self.state(mc.name, src, k), self.state(mc.name, cfg.target, k)), src, mc.name, k)
                    self.drift_file("stats", lambda: drift.stats_drift(self.stats(src, k), self.stats(cfg.target, k)),
                                    src, fit=k)
            for k in range(cfg.n_fits - 1):
                self.drift_file("stats", lambda: drift.stats_drift(self.stats(cfg.target, k), self.stats(cfg.target, k + 1)),
                                cfg.target, fit=k, baseline=True)
                for mc in cfg.methods:
                    self.drift_file("state", lambda: drift.state_drift(
                        mc, self.state(mc.name, cfg.target, k), self.state(mc.name, cfg.target, k + 1)),
                        cfg.target, mc.name, k, baseline=True)
            # The auxiliary 4-bit drift probe also runs on W8A8-only presets.
            widths = [linear.in_features for linear in m.linears(0).values()]
            group = next((mc.group_size for mc in cfg.methods if mc.kind != "w8a8"),
                         math.gcd(128, *widths))
            for src in self.ordered_sources():
                self._check_budget()
                with self.timed("weight_drift", source=src):
                    self.drift_file("weight", lambda: drift.weight_drift(self._reader(src), m, 4, group), src)

            cd = cfg.to_dict()
            for mc, src in pairs:
                go = cfg.recovery == "always" or (
                    cfg.recovery == "auto" and analysis.needs_recovery(analysis.load_cells(self.out), cd, mc.name, src))
                if go:
                    self._followup(m, ev, mc, src)

    def _controls(self, ev, mc):
        cfg, t = self.cfg, self.cfg.target
        self.cell("nocal", lambda: ev.evaluate(mc, None), mc.name)
        for k in range(cfg.n_fits):
            self.cell("native", lambda: ev.evaluate(mc, self.state(mc.name, t, k), local=True), mc.name, fit=k)
            if mc.kind == "w8a8" and mc.smooth_alpha is not None:
                self.cell("nosmooth", lambda: ev.evaluate(mc, methods.unsmoothed(mc, self.stats(t, k), t, k)),
                          mc.name, fit=k)
        # Route the target's own state through the same save/load path a transfer uses.
        def selfcheck():
            p = self.out / "cache" / "selfcheck.pt"
            self.state(mc.name, t, 0).save(p)
            return ev.evaluate(mc, CalibState.load(p))
        self.cell("selfcheck", selfcheck, mc.name, fit=0)
        self.cell("corrupt", lambda: ev.evaluate(mc, methods.corrupt(mc, self.state(mc.name, t, 0), cfg.seed)),
                  mc.name, fit=0)

    def _followup(self, m, ev, mc, src):
        cfg, cd = self.cfg, self.cfg.to_dict()
        cells = analysis.load_cells(self.out)
        for k in range(cfg.n_fits):
            old, new = self.state(mc.name, src, k), self.state(mc.name, cfg.target, k)
            if mc.kind == "w8a8" and mc.smooth_alpha is not None:
                self.cell("ranges", lambda: ev.evaluate(
                    mc, methods.refresh_ranges(mc, old, self.stats(cfg.target, k), cfg.target)), mc.name, src, k)
            cache = {}
            for tag, blocks in analysis.select_sets(cells, cd, mc.name, src, k, m.n_blocks).items():
                def run(blocks=blocks):
                    key = tuple(blocks)
                    if key not in cache:
                        cache[key] = ev.evaluate(mc, old.hybrid(new, set(blocks)))
                    return cache[key]
                self.cell("hybrid", run, mc.name, src, k, tag, blocks)

            def cheap():
                sub = data.subset(self.ds.calib[k], cfg.cheap_refit_frac)
                with self.timed("cheap_fit", method=mc.name, fit=k):
                    st = fit_all(m, sub, [mc], cfg.target, k, cfg.batch_tokens, cfg.seed)[0][mc.name]
                return ev.evaluate(mc, st)
            self.cell("cheap", cheap, mc.name, fit=k)


def make_config(preset: str, budget: float | None = None) -> ExperimentConfig:
    cfg = PRESETS[preset]
    if budget is not None:
        cfg = replace(cfg, budget_usd=budget)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the calibration transfer experiment.")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--budget", type=float)
    ap.add_argument("--allow-download", action="store_true", help="permit loading real checkpoints locally")
    a = ap.parse_args(argv)
    if a.preset != "tiny" and not a.allow_download:
        ap.error("real checkpoints are 16 GB each; use modal_app.py or pass --allow-download")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    status = Runner(make_config(a.preset, a.budget), a.out, a.device).run()
    print(status)
    if status != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
