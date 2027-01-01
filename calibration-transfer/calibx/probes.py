"""Failure-boundary probe queue (P1-P4) built on the existing calibx harness.

Stages run strictly sequentially:
  p1: static unsmoothed W8A8 FP8, Tulu base/sft -> rlvr, 2 fits, exact 128 ref prompts.
  p2: AWQ W3A16 G128 (scaling only), Tulu base/sft -> rlvr, 2 fits, exact 128 ref prompts.
  p3: AWQ W4A16 G128, Tulu base -> rlvr, math-only vs chat-only calib evaluated on
      opposite unchanged domain slices (1-2 fits).
  p4: OLMo 3 7B Think SFT -> Think, W4 plus one most-harmful matched probe
      (requires explicit pinned commit hashes and OLMo-tokenized dataset).

Only pure-Python helpers run at import time; torch is imported lazily inside
measurement/execution functions so offline checks and Modal CLI stay lightweight.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
import traceback
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

from .config import AWQ, FP8, TULU, Checkpoint, MethodConfig
from .types import GROUPS, Example

STAGES = ("p1", "p2", "p3", "p4", "p4a", "p4b", "p4c")
P4_STAGES = ("p4a", "p4b", "p4c")
REF_DOMAINS = ("math", "chat")
DEFAULT_PILOT_DATA = "runs/pilot-01/data.json"
DEFAULT_OLMO_DATA = "olmo_p4_data.json"
DEFAULT_MODAL_GPU = "L40S"
DEFAULT_MODAL_CPU = 4.0
DEFAULT_MODAL_MEMORY_MIB = 32768
DEFAULT_MODAL_TIMEOUT_S = 3600

AWQ_W3 = MethodConfig("awq_w3", "awq", bits=3, group_size=128, n_grid=20, search_tokens=2048, scale_o_proj=False)
AWQ_W4 = replace(AWQ, name="awq_w4", bits=4, group_size=128, scale_o_proj=False)
FP8_STATIC = replace(FP8, name="fp8_static", smooth_alpha=None, weight_granularity="tensor", observer="max")

OLMO_BASE_REPO = "allenai/Olmo-3-1025-7B"
OLMO_BASE_REV = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
OLMO_SFT_REPO = "allenai/Olmo-3-7B-Think-SFT"
OLMO_SFT_REV = "6ff857587e040d6d523a3d5f3a56e918f5401d66"
OLMO_THINK_REPO = "allenai/Olmo-3-7B-Think"
OLMO_THINK_REV = "d97e442d7cc678210054dbcc9b440894d62c89a4"
COMMIT_SHA_RE_LEN = 40
_EPS = 1e-8
_DENOM_EPS = 1e-12


@dataclass(frozen=True)
class ProbeSpec:
    stage: str
    target: str
    sources: tuple[str, ...]
    checkpoints: tuple[Checkpoint, ...]
    methods: tuple[MethodConfig, ...]
    n_fits: int = 2
    batch_tokens: int = 8192
    dtype: str = "bfloat16"
    seed: int = 0
    eval_domains: tuple[str, ...] = REF_DOMAINS
    cross_domain: bool = False  # P3: math-only->chat, chat-only->math

    def checkpoint(self, name: str) -> Checkpoint:
        return next(c for c in self.checkpoints if c.name == name)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def _is_pinned_sha(rev: str | None) -> bool:
    return isinstance(rev, str) and len(rev) == COMMIT_SHA_RE_LEN and all(c in "0123456789abcdef" for c in rev.lower())


def make_probe_spec(
    stage: str,
    *,
    n_fits: int = 2,
    batch_tokens: int = 8192,
    dtype: str = "bfloat16",
    seed: int = 0,
    olmo_sft_rev: str | None = None,
    olmo_base_rev: str | None = None,
    olmo_think_rev: str | None = None,
    p4_extra_method: str | None = None,
    require_pinned_olmo: bool = True,
) -> ProbeSpec:
    if stage not in STAGES:
        raise ValueError(f"unknown probe stage: {stage!r}; expected one of {STAGES}")
    if stage == "p1":
        if n_fits != 2:
            raise ValueError("P1 requires n_fits=2")
        return ProbeSpec(
            stage="p1",
            target="rlvr",
            sources=("sft", "base"),
            checkpoints=TULU,
            methods=(FP8_STATIC,),
            n_fits=2,
            batch_tokens=batch_tokens,
            dtype=dtype,
            seed=seed,
        )
    if stage == "p2":
        if n_fits != 2:
            raise ValueError("P2 requires n_fits=2")
        return ProbeSpec(
            stage="p2",
            target="rlvr",
            sources=("sft", "base"),
            checkpoints=TULU,
            methods=(AWQ_W3,),
            n_fits=2,
            batch_tokens=batch_tokens,
            dtype=dtype,
            seed=seed,
        )
    if stage == "p3":
        if n_fits not in (1, 2):
            raise ValueError("P3 requires n_fits in (1, 2)")
        return ProbeSpec(
            stage="p3",
            target="rlvr",
            sources=("base",),
            checkpoints=TULU,
            methods=(AWQ_W4,),
            n_fits=n_fits,
            batch_tokens=batch_tokens,
            dtype=dtype,
            seed=seed,
            cross_domain=True,
        )
    # P4: Base -> Think on Olmo 3 7B. p4 is an alias for the mixed W4 stage.
    if stage == "p4":
        stage = "p4a"
    if stage not in P4_STAGES:
        raise ValueError(f"unknown probe stage: {stage!r}")
    base_rev = olmo_base_rev or OLMO_BASE_REV
    think_rev = olmo_think_rev or OLMO_THINK_REV
    if require_pinned_olmo and not (_is_pinned_sha(base_rev) and _is_pinned_sha(think_rev)):
        raise ValueError("P4 requires pinned 40-char commit hashes for Olmo Base and Think")
    if n_fits != 2:
        raise ValueError("P4 requires n_fits=2")
    methods = (FP8_STATIC,) if stage == "p4b" else (AWQ_W4,)
    return ProbeSpec(
        stage=stage,
        target="think",
        sources=("base",),
        checkpoints=(
            Checkpoint("base", OLMO_BASE_REPO, base_rev),
            Checkpoint("think", OLMO_THINK_REPO, think_rev),
        ),
        methods=methods,
        n_fits=2,
        batch_tokens=batch_tokens,
        dtype=dtype,
        seed=seed,
        cross_domain=(stage == "p4c"),
    )


def source_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def eval_ids_sha256(examples: list[Example]) -> str:
    blob = json.dumps([e.id for e in examples], separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="\n", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def probe_cell_id(stage: str, kind: str, method: str | None = None, source: str | None = None,
                  fit: int | None = None, tag: str | None = None) -> str:
    parts = [stage, kind, method, source, None if fit is None else f"f{fit}", tag]
    return "__".join(str(p) for p in parts if p is not None)


def load_reference_dataset(path: str | Path, n_fits: int = 2, eval_domains: tuple[str, ...] = REF_DOMAINS
                           ) -> tuple[list[list[Example]], list[Example], str]:
    """Load dataset JSON with SHA256 verification and select exact reference prompts."""
    from .data import load_dataset

    p = Path(path)
    ds = load_dataset(p)
    sha = file_sha256(p)
    if len(ds.calib) < n_fits:
        raise ValueError(f"{p} has {len(ds.calib)} calib fits, need {n_fits}")
    calib = [list(ds.calib[k]) for k in range(n_fits)]
    ref_eval = [e for e in ds.eval if e.domain in eval_domains]
    if not ref_eval:
        raise ValueError(f"{p} has no eval examples in domains {eval_domains}")
    return calib, ref_eval, sha


def split_domain(examples: list[Example], domain: str) -> list[Example]:
    return [e for e in examples if e.domain == domain]


def opposite_domain(domain: str) -> str:
    if domain == "math":
        return "chat"
    if domain == "chat":
        return "math"
    raise ValueError(f"unsupported cross-domain: {domain!r}")


# ---------- measurement (lazy torch) ----------

def evaluate_probe(
    ev,
    cfg: MethodConfig | None = None,
    state=None,
    quantized: bool = True,
) -> dict:
    """Evaluate one condition using existing Evaluator KL/masks plus all-prompt
    per-block MSE and module activation saturation (exceeded / total).
    """
    import torch

    from . import methods
    from .evaluate import _scored_bounds, _sync

    model = ev.model
    examples = ev.examples
    batches = ev.batches
    _sync(model.device)
    t0 = time.perf_counter()
    apply = cfg is not None

    hs = [model.embed(b) for b in batches]
    clean = [model.embed(b) for b in batches]

    n_ex = len(examples)
    n_blocks = model.n_blocks
    block_rel_mse = [[0.0] * n_blocks for _ in range(n_ex)]
    block_raw_mse = [[0.0] * n_blocks for _ in range(n_ex)]
    block_n_pos = [0] * n_ex
    block_sat: list[dict[str, dict[str, int | float]] | None] = []

    measure_sat = bool(apply and quantized and cfg.kind == "w8a8" and state is not None)

    for i in range(n_blocks):
        patch = methods.build_patch(cfg, model, i, state, quantize=quantized) if apply else None
        ref = [model.run_block(i, h, b) for h, b in zip(clean, batches)]

        sat_acc = {g: {"exceeded": 0, "total": 0} for g in GROUPS} if measure_sat else None
        if measure_sat:
            bstate = state.blocks[i]
            next_hs = []
            for h, b in zip(hs, batches):
                hooks = []
                for g, names in GROUPS.items():
                    s = bstate[g]["scale"].to(model.device).float()
                    amax = bstate[g]["act_max"].to(model.device).float().clamp(min=_EPS)

                    def _hook(m, a, g=g, s=s, amax=amax, valid=b.valid):
                        x = a[0]
                        v = x[valid].float()
                        y = v / s
                        sat_acc[g]["exceeded"] += int((y.abs() > amax).sum().item())
                        sat_acc[g]["total"] += int(y.numel())

                    # Register BEFORE model.patched so we observe pre-clamped inputs.
                    hooks.append(model.layers[i].get_submodule(names[0]).register_forward_pre_hook(_hook))
                try:
                    with model.patched(i, patch):
                        next_hs.append(model.run_block(i, h, b))
                finally:
                    for hk in hooks:
                        hk.remove()
            hs = next_hs
            with model.patched(i, patch):
                for h, r, b in zip(clean, ref, batches):
                    q = model.run_block(i, h, b)
                    for row, ex_i in enumerate(b.index):
                        a, z = _scored_bounds(examples[ex_i])
                        a = max(a, 1) if z > 1 else a  # match Evaluator.evaluate sink skip
                        rr = r[row, a:z].float()
                        qq = q[row, a:z].float()
                        num = (qq - rr).pow(2).sum()
                        den = (rr - h[row, a:z].float()).pow(2).sum().clamp_min(_DENOM_EPS)
                        n_pos = max(0, z - a)
                        block_rel_mse[ex_i][i] = float(num / den)
                        block_raw_mse[ex_i][i] = float(num / max(1, n_pos * rr.shape[-1]))
                        if i == 0:
                            block_n_pos[ex_i] = n_pos
        else:
            with model.patched(i, patch):
                hs = [model.run_block(i, h, b) for h, b in zip(hs, batches)]
                # Single-block MSE on clean inputs for ALL prompts.
                for h, r, b in zip(clean, ref, batches):
                    q = model.run_block(i, h, b)
                    for row, ex_i in enumerate(b.index):
                        a, z = _scored_bounds(examples[ex_i])
                        a = max(a, 1) if z > 1 else a  # match Evaluator.evaluate sink skip
                        rr = r[row, a:z].float()
                        qq = q[row, a:z].float()
                        num = (qq - rr).pow(2).sum()
                        den = (rr - h[row, a:z].float()).pow(2).sum().clamp_min(_DENOM_EPS)
                        n_pos = max(0, z - a)
                        block_rel_mse[ex_i][i] = float(num / den)
                        block_raw_mse[ex_i][i] = float(num / max(1, n_pos * rr.shape[-1]))
                        if i == 0:
                            block_n_pos[ex_i] = n_pos

        if sat_acc is not None:
            formatted = {}
            for g, counts in sat_acc.items():
                tot = int(counts["total"])
                exc = int(counts["exceeded"])
                formatted[g] = {"exceeded": exc, "total": tot, "rate": (exc / tot) if tot else 0.0}
            block_sat.append(formatted)
        else:
            block_sat.append(None)

        clean = ref
        del patch

    test_hidden = ev._gather_scored(batches, hs)
    del hs, clean
    rows = ev._metrics_against_reference(test_hidden)
    _sync(model.device)
    seconds = time.perf_counter() - t0

    layer_types = model.layer_types() if hasattr(model, "layer_types") else ["full_attention"] * n_blocks
    blocks = []
    for i in range(n_blocks):
        rel_vals = [block_rel_mse[j][i] for j in range(n_ex)]
        raw_vals = [block_raw_mse[j][i] for j in range(n_ex)]
        sat = block_sat[i]
        sat_tot = None
        if sat is not None:
            exc_sum = sum(int(v["exceeded"]) for v in sat.values())
            tot_sum = sum(int(v["total"]) for v in sat.values())
            sat_tot = {"exceeded": exc_sum, "total": tot_sum, "rate": (exc_sum / tot_sum) if tot_sum else 0.0}
        blocks.append({
            "block": i,
            "layer_type": layer_types[i] if i < len(layer_types) else "full_attention",
            "mse_mean": float(sum(raw_vals) / max(1, len(raw_vals))),
            "mse_rel_mean": float(sum(rel_vals) / max(1, len(rel_vals))),
            "n_prompts": n_ex,
            "n_scored_tokens": int(sum(block_n_pos)),
            "act_saturation": sat,
            "act_saturation_total": sat_tot,
        })

    for j, row in enumerate(rows):
        row["block_mse"] = block_raw_mse[j]
        row["block_rel_mse"] = block_rel_mse[j]

    return {"examples": rows, "blocks": blocks, "seconds": float(seconds)}


# ---------- runner ----------

class ProbeRunner:
    def __init__(
        self,
        spec: ProbeSpec,
        out: Path,
        data_path: Path,
        device: str = "cpu",
        checkpoint: Callable[[], None] = lambda: None,
        loader=None,
        fresh: bool = False,
    ):
        from .model import load_model

        self.spec = spec
        self.out = Path(out)
        self.data_path = Path(data_path)
        self.device = device
        self.commit = checkpoint
        self.loader = load_model if loader is None else loader
        self.fresh = bool(fresh)
        self.t0 = time.time()
        self.prior = 0.0

    def _elapsed(self) -> float:
        return self.prior + (time.time() - self.t0)

    def _manifest_path(self) -> Path:
        return self.out / "manifest.json"

    def _cond_dir(self) -> Path:
        return self.out / "conditions"

    def _cond_meta_path(self, cid: str) -> Path:
        return self._cond_dir() / f"{cid}.meta.json"

    def _cond_prompts_path(self, cid: str) -> Path:
        return self._cond_dir() / f"{cid}.prompts.jsonl"

    def _cond_blocks_path(self, cid: str) -> Path:
        return self._cond_dir() / f"{cid}.blocks.jsonl"

    def _spath(self, method: str, who: str, fit: int, tag: str | None = None) -> Path:
        name = f"{who}__{method}__f{fit}" + (f"__{tag}" if tag else "") + ".pt"
        return self.out / "cache" / name

    def _init_manifest(self, data_sha: str, eval_examples: list[Example]) -> None:
        import torch
        import transformers

        mpath = self._manifest_path()
        ident = {
            "stage": self.spec.stage,
            "spec_hash": self.spec.fingerprint(),
            "source_hash": source_hash(),
            "data_sha256": data_sha,
            "eval_ids_sha256": eval_ids_sha256(eval_examples),
        }
        if mpath.exists():
            if self.fresh:
                raise RuntimeError(f"{self.out} already exists; use a fresh run id")
            m = json.loads(mpath.read_text(encoding="utf-8"))
            mismatches = [k for k, v in ident.items() if m.get(k) != v]
            if mismatches:
                raise RuntimeError(
                    f"{self.out} provenance mismatch on {mismatches}; refusing to resume"
                )
            self.prior = float(m.get("elapsed") or 0.0)
            self.manifest = m
        else:
            self.manifest = {
                "run_id": self.out.name,
                "spec": self.spec.to_dict(),
                **ident,
                "data_path": str(self.data_path.name),
                "n_eval": len(eval_examples),
                "n_fits": self.spec.n_fits,
                "simulated_quantization": True,
                "completed": [],
                "failed": [],
                "env": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "device": self.device,
                    "dtype": self.spec.dtype,
                    "gpu": torch.cuda.get_device_name() if self.device.startswith("cuda") else None,
                    "architecture": None,
                    "layer_types": None,
                },
            }
        self._save_manifest("running")

    def record_architecture(self, model) -> None:
        env = dict(self.manifest.get("env") or {})
        env["architecture"] = type(model.hf).__name__
        env["layer_types"] = model.layer_types() if hasattr(model, "layer_types") else None
        self.manifest["env"] = env
        self._save_manifest(self.manifest.get("status") or "running")

    def _save_manifest(self, status: str, **extra) -> None:
        self.manifest.update(status=status, elapsed=self._elapsed(), **extra)
        write_json_atomic(self._manifest_path(), self.manifest)
        self.commit()

    def _done(self, cid: str) -> bool:
        p = self._cond_meta_path(cid)
        return p.exists() and json.loads(p.read_text(encoding="utf-8")).get("status") == "ok"

    def _rebuild_combined_jsonl(self) -> None:
        prompt_rows: list[dict] = []
        block_rows: list[dict] = []
        for cid in sorted(self.manifest["completed"]):
            prompt_rows.extend(read_jsonl(self._cond_prompts_path(cid)))
            block_rows.extend(read_jsonl(self._cond_blocks_path(cid)))
        write_jsonl_atomic(self.out / "prompts.jsonl", prompt_rows)
        write_jsonl_atomic(self.out / "blocks.jsonl", block_rows)

    def _run_condition(
        self,
        kind: str,
        fn: Callable[[], dict],
        *,
        method: str | None = None,
        source: str | None = None,
        fit: int | None = None,
        tag: str | None = None,
        calib_domain: str | None = None,
        eval_domain: str | None = None,
    ) -> dict:
        cid = probe_cell_id(self.spec.stage, kind, method, source, fit, tag)
        if self._done(cid):
            return json.loads(self._cond_meta_path(cid).read_text(encoding="utf-8"))
        t = time.perf_counter()
        meta = {
            "condition": cid,
            "stage": self.spec.stage,
            "kind": kind,
            "method": method,
            "source": source,
            "target": self.spec.target,
            "fit": fit,
            "tag": tag,
            "calib_domain": calib_domain,
            "eval_domain": eval_domain,
            "status": "ok",
            "error": None,
            "seconds": 0.0,
            "n_prompts": 0,
            "n_blocks": 0,
        }
        prompt_rows: list[dict] = []
        block_rows: list[dict] = []
        try:
            res = fn()
            examples = res["examples"]
            blocks = res.get("blocks") or []
            if any(not (e["kl"] == e["kl"] and abs(e["kl"]) != float("inf")) for e in examples):
                raise FloatingPointError("non-finite KL")
            base = {
                "stage": self.spec.stage,
                "condition": cid,
                "kind": kind,
                "method": method,
                "source": source,
                "target": self.spec.target,
                "fit": fit,
                "tag": tag,
                "calib_domain": calib_domain,
                "eval_domain": eval_domain,
            }
            for e in examples:
                prompt_rows.append({**base, **e})
            for b in blocks:
                block_rows.append({**base, **b})
            meta["n_prompts"] = len(prompt_rows)
            meta["n_blocks"] = len(block_rows)
            write_jsonl_atomic(self._cond_prompts_path(cid), prompt_rows)
            write_jsonl_atomic(self._cond_blocks_path(cid), block_rows)
            if cid not in self.manifest["completed"]:
                self.manifest["completed"].append(cid)
            if cid in self.manifest["failed"]:
                self.manifest["failed"].remove(cid)
        except Exception:
            meta["status"] = "failed"
            meta["error"] = traceback.format_exc(limit=8)
            if cid not in self.manifest["failed"]:
                self.manifest["failed"].append(cid)
            print(f"FAILED {cid}\n{meta['error']}", flush=True)
        meta["seconds"] = time.perf_counter() - t
        write_json_atomic(self._cond_meta_path(cid), meta)
        self._rebuild_combined_jsonl()
        self._save_manifest("running")
        print(f"[{self._elapsed():7.1f}s] {cid} {meta['status']} prompts={meta['n_prompts']} blocks={meta['n_blocks']}",
              flush=True)
        return meta

    @contextmanager
    def _model(self, name: str):
        import torch

        m = self.loader(self.spec.checkpoint(name), self.spec.dtype, self.device)
        try:
            yield m
        finally:
            m.layers.clear()
            m.hf = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _fit_if_needed(self, model, who: str, fit_idx: int, examples: list[Example], tag: str | None = None) -> None:
        from .runner import fit_all

        if all(self._spath(mc.name, who, fit_idx, tag).exists() for mc in self.spec.methods):
            return
        states, _kept, _t_stats, _spent = fit_all(
            model, examples, self.spec.methods, who, fit_idx, self.spec.batch_tokens, self.spec.seed
        )
        for name, state in states.items():
            state.save(self._spath(name, who, fit_idx, tag))
        self.commit()

    def _load_state(self, method: str, who: str, fit_idx: int, tag: str | None = None):
        from .types import CalibState

        return CalibState.load(self._spath(method, who, fit_idx, tag))

    def run(self) -> str:
        self.out.mkdir(parents=True, exist_ok=True)
        calib, ref_eval, data_sha = load_reference_dataset(
            self.data_path, n_fits=self.spec.n_fits, eval_domains=self.spec.eval_domains
        )
        self._init_manifest(data_sha, ref_eval)
        try:
            if self.spec.cross_domain:
                self._run_p3(calib, ref_eval)
            else:
                self._run_standard(calib, ref_eval)
            status = "complete_with_failures" if self.manifest["failed"] else "complete"
            self._save_manifest(status)
        except BaseException:
            self._save_manifest("failed", error=traceback.format_exc(limit=8))
            raise
        return self.manifest["status"]

    def _run_standard(self, calib: list[list[Example]], ref_eval: list[Example]) -> None:
        import torch

        from . import methods
        from .evaluate import Evaluator, shift_to
        from .runner import save_tensor_cache

        spec = self.spec
        bpath = self.out / "cache" / "target_ref.pt"
        bpath.parent.mkdir(parents=True, exist_ok=True)

        # 1. Fit target + store shift reference.
        if not bpath.exists() or not all(
            self._spath(mc.name, spec.target, k).exists() for mc in spec.methods for k in range(spec.n_fits)
        ):
            with self._model(spec.target) as m:
                self.record_architecture(m)
                if not bpath.exists():
                    save_tensor_cache(Evaluator(m, ref_eval, spec.batch_tokens).store_reference_for_shift(), bpath)
                    self.commit()
                for k in range(spec.n_fits):
                    self._fit_if_needed(m, spec.target, k, calib[k])

        # 2. Fit each source + compute shift KL(target || source).
        for src in spec.sources:
            shift_cid = probe_cell_id(spec.stage, "shift", None, src, None, None)
            if self._done(shift_cid) and all(
                self._spath(mc.name, src, k).exists() for mc in spec.methods for k in range(spec.n_fits)
            ):
                continue
            with self._model(src) as m:
                for k in range(spec.n_fits):
                    self._fit_if_needed(m, src, k, calib[k])
                self._run_condition(
                    "shift",
                    lambda: {"examples": shift_to(torch.load(bpath, weights_only=True),
                                                  Evaluator(m, ref_eval, spec.batch_tokens)),
                             "blocks": []},
                    source=src,
                )

        # 3. Evaluate on target model.
        with self._model(spec.target) as m:
            ev = Evaluator(m, ref_eval, spec.batch_tokens)
            for mc in spec.methods:
                self._run_condition("nocal", lambda mc=mc: evaluate_probe(ev, mc, None), method=mc.name)
                for k in range(spec.n_fits):
                    self._run_condition(
                        "native",
                        lambda mc=mc, k=k: evaluate_probe(ev, mc, self._load_state(mc.name, spec.target, k)),
                        method=mc.name,
                        source=spec.target,
                        fit=k,
                    )
                self._run_condition(
                    "selfcheck",
                    lambda mc=mc: self._selfcheck(ev, mc, spec.target, 0),
                    method=mc.name,
                    source=spec.target,
                    fit=0,
                )
                self._run_condition(
                    "corrupt",
                    lambda mc=mc: evaluate_probe(
                        ev, mc, methods.corrupt(mc, self._load_state(mc.name, spec.target, 0), spec.seed)
                    ),
                    method=mc.name,
                    source=spec.target,
                    fit=0,
                )
                for src in spec.sources:
                    for k in range(spec.n_fits):
                        self._run_condition(
                            "transfer",
                            lambda mc=mc, src=src, k=k: evaluate_probe(ev, mc, self._load_state(mc.name, src, k)),
                            method=mc.name,
                            source=src,
                            fit=k,
                        )

    def _run_p3(self, calib: list[list[Example]], ref_eval: list[Example]) -> None:
        from . import methods
        from .evaluate import Evaluator

        spec = self.spec
        pairs = [("math", "chat"), ("chat", "math")]

        # 1. Fit target on domain-only slices.
        if not all(
            self._spath(mc.name, spec.target, k, f"{cd}_only").exists()
            for mc in spec.methods
            for k in range(spec.n_fits)
            for cd, _ed in pairs
        ):
            with self._model(spec.target) as m:
                self.record_architecture(m)
                for k in range(spec.n_fits):
                    for cd, _ed in pairs:
                        sub = split_domain(calib[k], cd)
                        if not sub:
                            raise ValueError(f"fit {k} has no {cd} examples")
                        self._fit_if_needed(m, spec.target, k, sub, tag=f"{cd}_only")

        # 2. Fit source(s) on domain-only slices.
        for src in spec.sources:
            if all(
                self._spath(mc.name, src, k, f"{cd}_only").exists()
                for mc in spec.methods
                for k in range(spec.n_fits)
                for cd, _ed in pairs
            ):
                continue
            with self._model(src) as m:
                for k in range(spec.n_fits):
                    for cd, _ed in pairs:
                        sub = split_domain(calib[k], cd)
                        self._fit_if_needed(m, src, k, sub, tag=f"{cd}_only")

        # 3. Evaluate each domain-only calib on the opposite unchanged eval slice.
        with self._model(spec.target) as m:
            eval_by_dom = {d: Evaluator(m, split_domain(ref_eval, d), spec.batch_tokens) for d in REF_DOMAINS}
            for mc in spec.methods:
                for cd, ed in pairs:
                    tag = f"{cd}_to_{ed}"
                    ev = eval_by_dom[ed]
                    self._run_condition(
                        "nocal",
                        lambda ev=ev, mc=mc: evaluate_probe(ev, mc, None),
                        method=mc.name,
                        tag=tag,
                        calib_domain=cd,
                        eval_domain=ed,
                    )
                    for k in range(spec.n_fits):
                        st_tag = f"{cd}_only"
                        self._run_condition(
                            "native",
                            lambda ev=ev, mc=mc, k=k, st_tag=st_tag: evaluate_probe(
                                ev, mc, self._load_state(mc.name, spec.target, k, st_tag)
                            ),
                            method=mc.name,
                            source=spec.target,
                            fit=k,
                            tag=tag,
                            calib_domain=cd,
                            eval_domain=ed,
                        )
                    self._run_condition(
                        "selfcheck",
                        lambda ev=ev, mc=mc, cd=cd: self._selfcheck(ev, mc, spec.target, 0, f"{cd}_only"),
                        method=mc.name,
                        source=spec.target,
                        fit=0,
                        tag=tag,
                        calib_domain=cd,
                        eval_domain=ed,
                    )
                    self._run_condition(
                        "corrupt",
                        lambda ev=ev, mc=mc, cd=cd: evaluate_probe(
                            ev, mc, methods.corrupt(mc, self._load_state(mc.name, spec.target, 0, f"{cd}_only"), spec.seed)
                        ),
                        method=mc.name,
                        source=spec.target,
                        fit=0,
                        tag=tag,
                        calib_domain=cd,
                        eval_domain=ed,
                    )
                    for src in spec.sources:
                        for k in range(spec.n_fits):
                            st_tag = f"{cd}_only"
                            self._run_condition(
                                "transfer",
                                lambda ev=ev, mc=mc, src=src, k=k, st_tag=st_tag: evaluate_probe(
                                    ev, mc, self._load_state(mc.name, src, k, st_tag)
                                ),
                                method=mc.name,
                                source=src,
                                fit=k,
                                tag=tag,
                                calib_domain=cd,
                                eval_domain=ed,
                            )

    def _selfcheck(self, ev, mc: MethodConfig, who: str, fit_idx: int, tag: str | None = None) -> dict:
        from .types import CalibState

        p = self.out / "cache" / f"selfcheck__{mc.name}__{fit_idx}.pt"
        self._load_state(mc.name, who, fit_idx, tag).save(p)
        return evaluate_probe(ev, mc, CalibState.load(p))


def main(argv=None) -> None:
    import torch

    ap = argparse.ArgumentParser(description="Run a failure-boundary probe stage (p1-p4).")
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-fits", type=int, default=2)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--olmo-sft-rev", default=None)
    ap.add_argument("--olmo-base-rev", default=None)
    ap.add_argument("--olmo-think-rev", default=None)
    ap.add_argument("--p4-extra-method", choices=["fp8_static", "awq_w3"], default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--allow-download", action="store_true")
    a = ap.parse_args(argv)
    if not a.allow_download:
        ap.error("real checkpoints are 16 GB each; use modal_probes.py or pass --allow-download")
    spec = make_probe_spec(
        a.stage,
        n_fits=a.n_fits,
        batch_tokens=a.batch_tokens,
        dtype=a.dtype,
        seed=a.seed,
        olmo_sft_rev=a.olmo_sft_rev,
        olmo_base_rev=a.olmo_base_rev,
        olmo_think_rev=a.olmo_think_rev,
        p4_extra_method=a.p4_extra_method,
    )
    data_path = a.data
    if data_path is None:
        data_path = Path(DEFAULT_OLMO_DATA if spec.stage in ("p4a", "p4b", "p4c") else DEFAULT_PILOT_DATA)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    status = ProbeRunner(spec, a.out, data_path, device=a.device, fresh=a.fresh).run()
    print(status)
    if status != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
