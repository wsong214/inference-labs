"""Run Lab 1 on Modal: cache weights, vLLM+SGLang on L40S, quantization gpu-small on T4."""

from __future__ import annotations

import io
import os
from pathlib import Path
import zipfile

import modal

from pins import (
    AWQ_MODEL,
    AWQ_REVISION,
    BF16_MODEL,
    BF16_REVISION,
    CPU_CACHE_USD_PER_HOUR,
    FP8_MODEL,
    FP8_REVISION,
    L4_CPU,
    L4_MEMORY_MIB,
    SERVING_GPU,
    SGLANG_IMAGE,
    T4_CPU,
    T4_MEMORY_MIB,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
QUANT_ROOT = REPO / "quantization"

app = modal.App("lab1-serving")
weights = modal.Volume.from_name("lab1-serving-weights", create_if_missing=True)
results_vol = modal.Volume.from_name("lab1-serving-results", create_if_missing=True)
vllm_cache = modal.Volume.from_name("lab1-serving-vllm-cache", create_if_missing=True)
quant_results = modal.Volume.from_name("quantization-lab-results", create_if_missing=True)
quant_hf = modal.Volume.from_name("quantization-lab-hf-cache", create_if_missing=True)

HF_HOME = "/weights"
RESULTS = "/results"

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential")
    .env({"CUDA_HOME": "/usr/local/cuda", "HF_HOME": HF_HOME, "HF_HUB_CACHE": f"{HF_HOME}/hub"})
    .pip_install("vllm==0.11.2", "nvidia-ml-py==13.580.82", "httpx==0.28.1", "openai==2.8.1", "fastapi==0.121.3")
    .add_local_python_source(
        "pins", "client", "workloads", "metrics", "quality", "server", "run_lab", "analyze"
    )
    .add_local_dir(str(ROOT / "eval"), remote_path="/root/eval")
)

sglang_image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": HF_HOME, "HF_HUB_CACHE": f"{HF_HOME}/hub"})
    .pip_install("httpx==0.28.1", "nvidia-ml-py==13.580.82")
    .add_local_python_source(
        "pins", "client", "workloads", "metrics", "quality", "server", "run_lab", "analyze"
    )
    .add_local_dir(str(ROOT / "eval"), remote_path="/root/eval")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.26", "hf_transfer")
    .env({"HF_HOME": HF_HOME, "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("pins")
)

quant_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch")
    .pip_install_from_requirements(str(QUANT_ROOT / "requirements.txt"))
    .pip_install("bitsandbytes>=0.43")
    .run_commands(
        "pip install autoawq || echo 'autoawq install failed; packed AWQ may fall back to GPTQ'",
        "pip install gptqmodel || pip install optimum auto-gptq || echo 'GPTQ install failed; packed row may be not_measured'",
    )
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_HUB_CACHE": "/root/.cache/huggingface/hub"})
    .add_local_dir(
        str(QUANT_ROOT),
        remote_path="/root/quantization-lab",
        ignore=[".git", ".venv", "**/__pycache__", "**/.pytest_cache", "results/modal-t4"],
    )
    .add_local_python_source("pins")
)


def _hf_secrets():
    try:
        return [modal.Secret.from_name("huggingface-secret")]
    except Exception:
        return []


def _zip_dir(path: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in path.rglob("*"):
            if file.is_file():
                archive.write(file, file.relative_to(path))
    return buffer.getvalue()


@app.function(
    image=cpu_image,
    cpu=2,
    memory=8192,
    timeout=2 * 60 * 60,
    volumes={HF_HOME: weights},
    secrets=_hf_secrets(),
)
def cache_weights() -> dict:
    from huggingface_hub import snapshot_download
    from time import perf_counter

    started = perf_counter()
    downloaded = []
    for repo, revision in (
        (BF16_MODEL, BF16_REVISION),
        (FP8_MODEL, FP8_REVISION),
        (AWQ_MODEL, AWQ_REVISION),
    ):
        snapshot_download(repo_id=repo, revision=revision)
        downloaded.append({"repo": repo, "revision": revision})
    weights.commit()
    elapsed_h = (perf_counter() - started) / 3600
    return {
        "downloaded": downloaded,
        "elapsed_h": elapsed_h,
        "estimated_usd": elapsed_h * CPU_CACHE_USD_PER_HOUR,
    }


@app.function(
    image=vllm_image,
    gpu=SERVING_GPU,
    cpu=L4_CPU,
    memory=L4_MEMORY_MIB,
    timeout=12 * 60 * 60,
    volumes={HF_HOME: weights, RESULTS: results_vol, "/root/.cache/vllm": vllm_cache},
    secrets=_hf_secrets(),
)
def run_vllm_lab() -> bytes:
    import subprocess
    import sys
    from pathlib import Path

    out = Path("/tmp/lab1-vllm")
    env = {
        **os.environ,
        "HF_HOME": HF_HOME,
        "HF_HUB_CACHE": f"{HF_HOME}/hub",
        "LAB1_EVAL_DIR": "/root/eval",
        "PYTHONPATH": "/root",
    }
    command = [sys.executable, "-u", "-m", "run_lab", "--out", str(out), "--skip-sglang"]
    print("Running vLLM Lab 1 phases", flush=True)
    completed = subprocess.run(command, env=env)
    dest = Path(RESULTS) / "vllm"
    dest.mkdir(parents=True, exist_ok=True)
    if out.exists():
        subprocess.run(["cp", "-a", f"{out}/.", str(dest)], check=False)
    results_vol.commit()
    vllm_cache.commit()
    weights.commit()
    if completed.returncode:
        raise RuntimeError(f"vLLM Lab 1 exited {completed.returncode}")
    return _zip_dir(out)


@app.function(
    image=sglang_image,
    gpu=SERVING_GPU,
    cpu=L4_CPU,
    memory=L4_MEMORY_MIB,
    timeout=2 * 60 * 60,
    volumes={HF_HOME: weights, RESULTS: results_vol},
    secrets=_hf_secrets(),
)
def run_sglang_slice() -> bytes:
    import subprocess
    import sys
    from pathlib import Path

    # Reuse the same driver, SGLang-only path: run_lab always starts with vLLM.
    # The SGLang slice is invoked through a tiny helper so the client stays shared.
    out = Path("/tmp/lab1-sglang")
    helper = r"""
import asyncio, json
from pathlib import Path
from time import perf_counter
import pynvml as nvml
from client import GPU
from run_lab import run_sglang, write_csv

out = Path("/tmp/lab1-sglang")
out.mkdir(parents=True, exist_ok=False)
(out / "traces").mkdir()
(out / "logs").mkdir()
nvml.nvmlInit()
gpu = GPU(nvml, "0")
rows, servers = [], []
class Args:
    out = out
    startup_timeout = 900
started = perf_counter()
asyncio.run(run_sglang(rows, servers, Args, gpu, True))
write_csv(out / "results.csv", rows)
(out / "run.json").write_text(json.dumps({"elapsed_h": (perf_counter()-started)/3600, "servers": servers}, default=str, indent=2))
nvml.nvmlShutdown()
"""
    env = {**os.environ, "HF_HOME": HF_HOME, "HF_HUB_CACHE": f"{HF_HOME}/hub"}
    completed = subprocess.run([sys.executable, "-u", "-c", helper], env=env)
    dest = Path(RESULTS) / "sglang"
    dest.mkdir(parents=True, exist_ok=True)
    if out.exists():
        subprocess.run(["cp", "-a", f"{out}/.", str(dest)], check=False)
    results_vol.commit()
    if completed.returncode:
        raise RuntimeError(f"SGLang slice exited {completed.returncode}")
    return _zip_dir(out)


@app.function(
    image=quant_image,
    gpu="T4",
    cpu=T4_CPU,
    memory=T4_MEMORY_MIB,
    timeout=6 * 60 * 60,
    volumes={"/vol": quant_results, "/root/.cache/huggingface": quant_hf},
    secrets=_hf_secrets(),
)
def run_quant_gpu_small() -> str:
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root/quantization-lab/src")
    from quantlab.experiment import run_lab

    csv_path = run_lab(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        device_name="cuda",
        preset_name="gpu-small",
        out_dir=Path("/vol"),
        resume=True,
        on_checkpoint=lambda: (quant_results.commit(), quant_hf.commit()),
    )
    plot = Path("/root/quantization-lab/scripts/plot_pareto.py")
    import subprocess

    subprocess.check_call(
        [sys.executable, str(plot), "--csv", str(csv_path), "--out", "/vol/pareto.png"]
    )
    quant_results.commit()
    quant_hf.commit()
    return Path(csv_path).read_text()


def _download_quant(local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        entries = quant_results.listdir("/", recursive=True)
    except Exception as exc:
        print("Could not list quantization volume:", exc)
        return
    for entry in entries:
        path = getattr(entry, "path", str(entry))
        type_name = str(getattr(entry, "type", "")).lower()
        if "dir" in type_name:
            continue
        relative = path.lstrip("/")
        if not relative or relative.endswith("/"):
            continue
        dest = local_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"".join(quant_results.read_file(path)))
        print("wrote", dest)


@app.local_entrypoint()
def main(output: str = "lab1-results.zip", skip_quant: bool = False, skip_sglang: bool = False):
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    print("Caching pinned weights on the Modal Volume")
    cache_info = cache_weights.remote()
    print(cache_info)
    quant_handle = None
    if not skip_quant:
        print("Starting quantization gpu-small on T4")
        quant_handle = run_quant_gpu_small.spawn()
    print("Running vLLM Lab 1 on L40S")
    vllm_zip = run_vllm_lab.remote()
    sglang_zip = b""
    if not skip_sglang:
        print("Running SGLang slice on L40S")
        sglang_zip = run_sglang_slice.remote()
    quant_csv = None
    if quant_handle is not None:
        try:
            quant_csv = quant_handle.get()
        except Exception as exc:
            print("Quantization job did not finish:", exc)
        _download_quant(ROOT / "results" / "quantization-t4")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("cache.json", __import__("json").dumps(cache_info, indent=2))
        with zipfile.ZipFile(io.BytesIO(vllm_zip)) as src:
            for name in src.namelist():
                archive.writestr(f"vllm/{name}", src.read(name))
        if sglang_zip:
            with zipfile.ZipFile(io.BytesIO(sglang_zip)) as src:
                for name in src.namelist():
                    archive.writestr(f"sglang/{name}", src.read(name))
        if quant_csv:
            archive.writestr("quantization/results.csv", quant_csv)
    destination.write_bytes(buffer.getvalue())
    print("wrote", destination)
    print("Stop leftover apps with: modal app stop lab1-serving --yes")
