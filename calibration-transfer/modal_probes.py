"""Ephemeral Modal launcher for the failure-boundary probe queue (P1-P4).

Examples:
    modal run modal_probes.py --stage p1 --run-id probe-p1-01
    modal run modal_probes.py --stage p2 --run-id probe-p2-01
    modal run modal_probes.py --stage p3 --run-id probe-p3-01 --n-fits 2
    modal run modal_probes.py --stage p1 --run-id probe-p1-01 --dry-run
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

from calibx.launch import (
    USD_PER_HOUR,
    parse_requirements,
    validate_run_id,
    volume_download_targets,
    worst_case_usd,
)
from calibx.probes import (
    DEFAULT_MODAL_CPU,
    DEFAULT_MODAL_GPU,
    DEFAULT_MODAL_MEMORY_MIB,
    DEFAULT_MODAL_TIMEOUT_S,
    DEFAULT_OLMO_DATA,
    DEFAULT_PILOT_DATA,
    P4_STAGES,
    STAGES,
    file_sha256,
    make_probe_spec,
)

ROOT = Path(__file__).resolve().parent
APP_NAME = "calibx-failure-probes"
HF_CACHE_VOL = "calibx-hf-cache"
RESULTS_VOL = "calibx-results"
HF_SECRET = "huggingface-secret"
HF_HOME = "/cache/huggingface"
RESULTS_MOUNT = "/results"
GPU = DEFAULT_MODAL_GPU
CPU = DEFAULT_MODAL_CPU
MEMORY_MIB = DEFAULT_MODAL_MEMORY_MIB
TIMEOUT_S = DEFAULT_MODAL_TIMEOUT_S
SCALEDOWN_WINDOW = 2
REMOTE_DATA_PATH = "/root/pilot_data.json"
LOCAL_DATA_PATH = ROOT / DEFAULT_PILOT_DATA
REMOTE_OLMO_DATA_PATH = "/root/olmo_p4_data.json"
LOCAL_OLMO_DATA_PATH = ROOT / DEFAULT_OLMO_DATA

PACKAGES = parse_requirements(ROOT / "requirements-gpu.txt") if modal.is_local() else []

app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name(HF_CACHE_VOL, create_if_missing=True, version=2)
results_vol = modal.Volume.from_name(RESULTS_VOL, create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*PACKAGES)
    .env({"HF_HOME": HF_HOME, "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/root"})
    .add_local_dir(
        ROOT / "calibx",
        remote_path="/root/calibx",
        ignore=["**/__pycache__", "**/*.pyc", "**/*.pyo"],
    )
)
if modal.is_local() and LOCAL_DATA_PATH.is_file():
    image = image.add_local_file(LOCAL_DATA_PATH, remote_path=REMOTE_DATA_PATH)
if modal.is_local() and LOCAL_OLMO_DATA_PATH.is_file():
    image = image.add_local_file(LOCAL_OLMO_DATA_PATH, remote_path=REMOTE_OLMO_DATA_PATH)


def _expose_hf_token() -> None:
    """Copy a secret token into HF_TOKEN. Never print secret values."""
    if os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])
        print("HF_TOKEN is set", flush=True)
        return
    for key in (
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "HF_API_TOKEN",
        "HUGGING_FACE_TOKEN",
    ):
        value = os.environ.get(key)
        if value:
            os.environ["HF_TOKEN"] = value
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", value)
            print(f"Mapped {key} to HF_TOKEN", flush=True)
            return
    print("No Hugging Face token found in the environment", flush=True)


def _remote_run_exists(run_id: str) -> bool:
    try:
        entries = results_vol.listdir(f"/{run_id}")
        return bool(entries)
    except Exception:
        return False


def _download_results(run_id: str, local_dir: Path) -> list[Path]:
    local_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        entries = results_vol.listdir(f"/{run_id}", recursive=True)
    except Exception as exc:
        print(f"Could not list results for {run_id}: {exc}", flush=True)
        return written
    for volume_path, rel in volume_download_targets(entries, run_id):
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"".join(results_vol.read_file(volume_path)))
        written.append(dest)
        print("wrote", dest, flush=True)
    return written


@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY_MIB,
    retries=0,
    timeout=TIMEOUT_S,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=1,
    volumes={RESULTS_MOUNT: results_vol, HF_HOME: hf_vol},
    secrets=[modal.Secret.from_name(HF_SECRET)],
)
def run_probe_stage(
    stage: str,
    run_id: str,
    n_fits: int = 2,
    batch_tokens: int = 8192,
    dtype: str = "bfloat16",
    seed: int = 0,
    olmo_sft_rev: str | None = None,
    olmo_base_rev: str | None = None,
    olmo_think_rev: str | None = None,
    p4_extra_method: str | None = None,
    fresh: bool = True,
    data_path: str = REMOTE_DATA_PATH,
) -> str:
    from calibx.probes import ProbeRunner, make_probe_spec

    _expose_hf_token()
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    spec = make_probe_spec(
        stage,
        n_fits=n_fits,
        batch_tokens=batch_tokens,
        dtype=dtype,
        seed=seed,
        olmo_sft_rev=olmo_sft_rev,
        olmo_base_rev=olmo_base_rev,
        olmo_think_rev=olmo_think_rev,
        p4_extra_method=p4_extra_method,
    )
    out = Path(RESULTS_MOUNT) / run_id
    try:
        status = ProbeRunner(
            spec,
            out,
            Path(data_path),
            device="cuda",
            checkpoint=results_vol.commit,
            fresh=fresh,
        ).run()
    finally:
        results_vol.commit()
        hf_vol.commit()
    return status


@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY_MIB,
    retries=0,
    timeout=TIMEOUT_S,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=1,
    volumes={RESULTS_MOUNT: results_vol, HF_HOME: hf_vol},
    secrets=[modal.Secret.from_name(HF_SECRET)],
)
def run_p4_queue(
    run_id: str,
    n_fits: int = 2,
    batch_tokens: int = 8192,
    dtype: str = "bfloat16",
    seed: int = 0,
    olmo_base_rev: str | None = None,
    olmo_think_rev: str | None = None,
    fresh: bool = True,
    include_p4c: bool = True,
    data_path: str = REMOTE_OLMO_DATA_PATH,
) -> str:
    from calibx.launch import USD_PER_HOUR
    from calibx.probes import ProbeRunner, make_probe_spec, write_json_atomic

    _expose_hf_token()
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    root = Path(RESULTS_MOUNT) / run_id
    statuses = {}
    t0 = __import__("time").time()
    try:
        for stage in P4_STAGES:
            if stage == "p4c" and not include_p4c:
                statuses[stage] = "skipped_budget"
                continue
            spec = make_probe_spec(
                stage,
                n_fits=n_fits,
                batch_tokens=batch_tokens,
                dtype=dtype,
                seed=seed,
                olmo_base_rev=olmo_base_rev,
                olmo_think_rev=olmo_think_rev,
            )
            statuses[stage] = ProbeRunner(
                spec,
                root / stage,
                Path(data_path),
                device="cuda",
                checkpoint=results_vol.commit,
                fresh=fresh,
            ).run()
            results_vol.commit()
            if stage == "p4b" and include_p4c:
                elapsed_h = (__import__("time").time() - t0) / 3600
                # Two finished stages; project a third of similar length.
                projected = elapsed_h * 1.5 * USD_PER_HOUR
                if projected > 5.0:
                    include_p4c = False
                    print(f"skipping p4c: projected P4 cost ${projected:.2f} exceeds $5", flush=True)
        write_json_atomic(root / "manifest.json", {
            "run_id": run_id,
            "stage": "p4",
            "statuses": statuses,
            "elapsed": __import__("time").time() - t0,
            "status": "complete" if all(v == "complete" for k, v in statuses.items() if k != "p4c" or include_p4c or v == "skipped_budget") else "complete_with_failures",
        })
    finally:
        results_vol.commit()
        hf_vol.commit()
    if any(v not in ("complete", "skipped_budget") for v in statuses.values()):
        return "complete_with_failures"
    return "complete"


@app.local_entrypoint()
def main(
    run_id: str,
    stage: str = "p1",
    n_fits: int = 2,
    batch_tokens: int = 8192,
    dtype: str = "bfloat16",
    seed: int = 0,
    olmo_sft_rev: str | None = None,
    olmo_base_rev: str | None = None,
    olmo_think_rev: str | None = None,
    p4_extra_method: str | None = None,
    resume: bool = False,
    dry_run: bool = False,
    include_p4c: bool = True,
) -> None:
    run_id = validate_run_id(run_id)
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    p4 = stage in ("p4", "p4a", "p4b", "p4c")
    data_path = LOCAL_OLMO_DATA_PATH if p4 else LOCAL_DATA_PATH
    remote_data = REMOTE_OLMO_DATA_PATH if p4 else REMOTE_DATA_PATH
    if not data_path.is_file():
        raise FileNotFoundError(f"missing local dataset: {data_path}")
    spec = make_probe_spec(
        "p4a" if stage == "p4" else stage,
        n_fits=n_fits,
        batch_tokens=batch_tokens,
        dtype=dtype,
        seed=seed,
        olmo_sft_rev=olmo_sft_rev,
        olmo_base_rev=olmo_base_rev,
        olmo_think_rev=olmo_think_rev,
        p4_extra_method=p4_extra_method,
    )
    local_dir = ROOT / "runs" / run_id
    marker = local_dir / ("p4a" if stage == "p4" else "") / "manifest.json" if stage == "p4" else local_dir / "manifest.json"
    if not resume and marker.exists():
        raise RuntimeError(f"local {local_dir} already exists; pass a fresh --run-id or --resume")
    if not resume and not dry_run and _remote_run_exists(run_id):
        raise RuntimeError(f"remote /{run_id} already exists; pass a fresh --run-id or --resume")

    data_sha = file_sha256(data_path)[:16]
    print(
        f"run_id={run_id} stage={stage} n_fits={n_fits} resume={resume} "
        f"spec_hash={spec.fingerprint()} data_sha256={data_sha}"
    )
    print(
        f"gpu={GPU} cpu={CPU} memory_mib={MEMORY_MIB} timeout_s={TIMEOUT_S} "
        f"retries=0 max_containers=1 scaledown_window={SCALEDOWN_WINDOW}"
    )
    print(f"worst-case cost: ${worst_case_usd(TIMEOUT_S):.4f} (at ${USD_PER_HOUR}/hr)")
    print("methods:", json.dumps([m.name for m in spec.methods]))
    if p4:
        print("checkpoints:", json.dumps({c.name: {"repo": c.repo, "revision": c.revision} for c in spec.checkpoints}))
    if dry_run:
        print("dry-run: not launching")
        return

    status = None
    error = None
    try:
        if stage == "p4":
            status = run_p4_queue.remote(
                run_id=run_id,
                n_fits=n_fits,
                batch_tokens=batch_tokens,
                dtype=dtype,
                seed=seed,
                olmo_base_rev=olmo_base_rev,
                olmo_think_rev=olmo_think_rev,
                fresh=not resume,
                include_p4c=include_p4c,
                data_path=remote_data,
            )
        else:
            status = run_probe_stage.remote(
                stage=stage,
                run_id=run_id,
                n_fits=n_fits,
                batch_tokens=batch_tokens,
                dtype=dtype,
                seed=seed,
                olmo_sft_rev=olmo_sft_rev,
                olmo_base_rev=olmo_base_rev,
                olmo_think_rev=olmo_think_rev,
                p4_extra_method=p4_extra_method,
                fresh=not resume,
                data_path=remote_data,
            )
    except BaseException as exc:
        error = exc
        print(f"remote run failed: {exc}", flush=True)
    try:
        written = _download_results(run_id, local_dir)
    except Exception as download_error:
        if error is not None:
            raise error from download_error
        raise
    print(f"downloaded {len(written)} files to {local_dir}")
    if error is not None:
        raise error
    print(f"status={status}")
    if status != "complete":
        raise SystemExit(1)
