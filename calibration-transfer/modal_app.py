"""Ephemeral Modal launcher for the calibration-transfer experiment.

    modal run modal_app.py --run-id <id> [--preset smoke|pilot] [--budget 15]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

from calibx.launch import (
    USD_PER_HOUR,
    elapsed_from_manifest,
    elapsed_from_run_dir,
    parse_requirements,
    timeout_seconds,
    validate_launch_args,
    validate_pilot_gate,
    volume_download_targets,
    worst_case_usd,
)

ROOT = Path(__file__).resolve().parent
APP_NAME = "calibx-calibration-transfer"
HF_CACHE_VOL = "calibx-hf-cache"
RESULTS_VOL = "calibx-results"
HF_SECRET = "huggingface-secret"
HF_HOME = "/cache/huggingface"
RESULTS_MOUNT = "/results"
GPU = "L40S"
CPU = 4
MEMORY_MIB = 32768
SCALEDOWN_WINDOW = 2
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


def _volume_elapsed(run_id: str) -> float | None:
    try:
        payload = b"".join(results_vol.read_file(f"/{run_id}/manifest.json"))
        return elapsed_from_manifest(json.loads(payload.decode()))
    except Exception:
        return None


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
    timeout=24 * 60 * 60,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=1,
    volumes={RESULTS_MOUNT: results_vol, HF_HOME: hf_vol},
    secrets=[modal.Secret.from_name(HF_SECRET)],
)
def run_experiment(preset: str, budget: float, run_id: str) -> str:
    from pathlib import Path

    from calibx.runner import Runner, make_config

    _expose_hf_token()
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    out = Path(RESULTS_MOUNT) / run_id
    try:
        status = Runner(
            make_config(preset, budget),
            out,
            device="cuda",
            checkpoint=results_vol.commit,
        ).run()
    finally:
        results_vol.commit()
        hf_vol.commit()
    return status


def _print_plan(plan: dict, timeout_s: int, elapsed: float, forecast: dict | None) -> None:
    cost = worst_case_usd(timeout_s)
    print(f"run_id={plan['run_id']} preset={plan['preset']} budget_usd={plan['budget_usd']:.4f}")
    print(f"gpu={GPU} cpu={CPU} memory_mib={MEMORY_MIB} retries=0 scaledown_window={SCALEDOWN_WINDOW}")
    print(f"elapsed_s={elapsed:.1f} timeout_s={timeout_s} usd_per_hour={USD_PER_HOUR}")
    print(f"worst-case cost: ${cost:.4f}")
    if forecast is not None:
        print("forecast:", json.dumps(forecast, sort_keys=True))


@app.local_entrypoint()
def main(
    run_id: str,
    preset: str = "smoke",
    budget: float | None = None,
    smoke_run: str | None = None,
    dry_run: bool = False,
) -> None:
    plan = validate_launch_args(run_id, preset, budget, smoke_run)
    runs_root = ROOT / "runs"
    forecast = validate_pilot_gate(
        plan["preset"],
        runs_root,
        plan["smoke_run"],
        plan["budget_usd"],
        plan["cfg_dict"],
    )
    local_elapsed = elapsed_from_run_dir(runs_root / plan["run_id"])
    elapsed = local_elapsed
    if not dry_run:
        remote_elapsed = _volume_elapsed(plan["run_id"])
        if remote_elapsed is not None:
            elapsed = max(elapsed, remote_elapsed)
    timeout_s = timeout_seconds(plan["budget_usd"], elapsed)
    _print_plan(plan, timeout_s, elapsed, forecast)
    if dry_run:
        print("dry-run: not launching")
        return

    status = None
    error = None
    try:
        status = run_experiment.with_options(timeout=timeout_s).remote(
            plan["preset"], plan["budget_usd"], plan["run_id"]
        )
    except BaseException as exc:
        error = exc
        print(f"remote run failed: {exc}", flush=True)
    try:
        written = _download_results(plan["run_id"], runs_root / plan["run_id"])
    except Exception as download_error:
        if error is not None:
            raise error from download_error
        raise
    print(f"downloaded {len(written)} files to {runs_root / plan['run_id']}")
    if error is not None:
        raise error
    print(f"status={status}")
    if status != "complete":
        raise SystemExit(1)
