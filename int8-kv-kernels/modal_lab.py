"""Run Lab 2 on one Modal L40S. Does not keep a warm container."""

from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
APP_NAME = "int8-kv-kernels"
VOLUME_NAME = "int8-kv-kernels"
HF_SECRET_NAME = "huggingface-secret"
LOCAL_IGNORE = [
    ".venv",
    "**/.venv",
    "__pycache__",
    "**/__pycache__",
    "results",
    "results/**",
    "**/results",
    "**/results/**",
]

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential", "ninja-build")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.51.3",
        "triton",
        "numpy",
        "ninja",
        "huggingface_hub",
    )
    .env({
        "HF_HOME": "/cache/huggingface",
        "PYTHONUNBUFFERED": "1",
        "TORCH_CUDA_ARCH_LIST": "8.9",
    })
    .add_local_dir(ROOT, remote_path="/lab/int8-kv-kernels", ignore=LOCAL_IGNORE)
    .add_local_dir(REPO / "kv-cache", remote_path="/lab/kv-cache", ignore=LOCAL_IGNORE)
    .add_local_dir(REPO / "quantization", remote_path="/lab/quantization", ignore=LOCAL_IGNORE)
    .add_local_dir(REPO / "speculative-decoding", remote_path="/lab/speculative-decoding", ignore=LOCAL_IGNORE)
)


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=3 * 60 * 60,
    scaledown_window=60,
    volumes={"/data": volume, "/cache": modal.Volume.from_name("int8-kv-kernels-cache", create_if_missing=True)},
    secrets=[modal.Secret.from_name(HF_SECRET_NAME)],
)
def run_lab(run_id: str, skip_e2e: bool = False, skip_cross_profile: bool = False) -> dict:
    import json
    import subprocess
    import sys
    from pathlib import Path

    out = Path("/data") / run_id
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", "/lab/int8-kv-kernels/run_lab.py",
        "--out", str(out),
    ]
    if skip_e2e:
        cmd.append("--skip-e2e")
    if skip_cross_profile:
        cmd.append("--skip-cross-profile")
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONPATH"] = "/lab/int8-kv-kernels/src:/lab/kv-cache:/lab/speculative-decoding:/lab/quantization/src"
    completed = subprocess.run(cmd, check=False, env=env)
    volume.commit()
    report_path = out / "report.json"
    payload = {
        "returncode": completed.returncode,
        "run_id": run_id,
        "report_exists": report_path.exists(),
    }
    if report_path.exists():
        payload["report"] = json.loads(report_path.read_text())
    if completed.returncode != 0:
        raise RuntimeError(f"Lab 2 run failed with code {completed.returncode}")
    return payload


@app.local_entrypoint()
def main(run_id: str = "l40s", skip_e2e: bool = False, skip_cross_profile: bool = False):
    result = run_lab.remote(run_id, skip_e2e, skip_cross_profile)
    destination = ROOT / "results" / f"modal-{run_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(__import__("json").dumps(result, indent=2, default=str) + "\n")
    print(f"Wrote {destination}")
    print("Container stops when this function returns. Do not leave a warm replica.")
