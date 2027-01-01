"""Run Lab 4 on one Modal L40S. Starts vLLM, evaluates, then stops the server.

    modal run modal_lab.py --phase smoke
    modal run modal_lab.py --phase all
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/root/agent-eval"
HF_MOUNT = "/root/.cache/huggingface"
RESULTS_MOUNT = "/results"

app = modal.App("agent-eval-lab4")
hf_vol = modal.Volume.from_name("agent-eval-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("agent-eval-results", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "util-linux")
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "HF_HOME": HF_MOUNT,
            "HF_HUB_CACHE": f"{HF_MOUNT}/hub",
            "PYTHONUNBUFFERED": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    .pip_install("vllm==0.11.2", "openai==2.8.1", "huggingface_hub>=0.26.0")
    .add_local_dir(
        str(ROOT),
        remote_path=REMOTE_ROOT,
        ignore=[".git", ".venv", ".venv-modal", "**/__pycache__", "**/.pytest_cache", "runs"],
    )
)


def modal_auth_blocker() -> str | None:
    token_id = os.environ.get("MODAL_TOKEN_ID")
    token_secret = os.environ.get("MODAL_TOKEN_SECRET")
    config = Path.home() / ".modal.toml"
    if token_id and token_secret:
        return None
    if config.exists():
        return None
    return (
        "Modal auth is missing. Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET, "
        f"or create {config} with `modal token set`. GPU numbers are not measured."
    )


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=6 * 60 * 60,
    scaledown_window=2,
    volumes={HF_MOUNT: hf_vol, RESULTS_MOUNT: results_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_phase(phase: str, concurrency: int, extra_token_budget: int = 0) -> dict:
    import json
    import sys
    import time
    from pathlib import Path

    sys.path.insert(0, REMOTE_ROOT)
    from eval.config import (
        FALLBACK_CONCURRENCY,
        MAX_MODEL_LEN,
        MODEL_ID,
        MODEL_REVISION,
        PLANNING_CONCURRENCY,
        VLLM_FLAGS,
    )
    from eval.run import extra_budget_from_pilot

    if phase == "main" and extra_token_budget <= 0:
        raise ValueError(
            "phase main requires extra_token_budget from the pilot; "
            "run --phase pilot first or pass --extra-token-budget"
        )

    out = Path(RESULTS_MOUNT) / phase
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "vllm.log"
    server = None
    started = time.time()
    try:
        server, concurrency, kv_log, cold_start_s = _boot_vllm(
            concurrency, log_path, started
        )
        (out / "startup.json").write_text(
            json.dumps(
                {
                    "model": MODEL_ID,
                    "revision": MODEL_REVISION,
                    "flags": list(VLLM_FLAGS),
                    "concurrency": concurrency,
                    "max_model_len": MAX_MODEL_LEN,
                    "kv_log": kv_log,
                    "cold_start_s": cold_start_s,
                    "planning_concurrency": PLANNING_CONCURRENCY,
                    "fallback_concurrency": FALLBACK_CONCURRENCY,
                },
                indent=2,
            )
            + "\n"
        )
        budget = extra_token_budget
        if phase == "all":
            for name in ("smoke", "pilot"):
                _run_commands(_phase_commands(name, concurrency, out, 0))
            summary = json.loads((out / "pilot" / "summary.json").read_text())
            budget = extra_budget_from_pilot(summary)
            (out / "pilot" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            for name in ("main", "injection"):
                _run_commands(_phase_commands(name, concurrency, out, budget))
        else:
            _run_commands(_phase_commands(phase, concurrency, out, budget))
        results_vol.commit()
        hf_vol.commit()
        payload = {
            "ok": True,
            "phase": phase,
            "out": str(out),
            "kv_log": kv_log,
            "concurrency": concurrency,
            "extra_token_budget": budget,
        }
        (out / "phase.json").write_text(json.dumps(payload, indent=2) + "\n")
        results_vol.commit()
        return payload
    finally:
        _stop_server(server)
        # No web endpoint is published. The container exits with this function.


def _boot_vllm(concurrency: int, log_path: Path, started: float):
    import time

    from eval.config import FALLBACK_CONCURRENCY, PLANNING_CONCURRENCY

    server = _start_vllm(concurrency, log_path)
    _wait_healthy(server, log_path, timeout_s=900)
    kv_log = _extract_kv_log(log_path)
    max_conc = kv_log.get("max_concurrency")
    if max_conc is None:
        _stop_server(server)
        raise RuntimeError("vLLM boot log is missing Maximum concurrency")
    if concurrency >= PLANNING_CONCURRENCY and max_conc < PLANNING_CONCURRENCY:
        _stop_server(server)
        concurrency = FALLBACK_CONCURRENCY
        log_path.write_text("")
        server = _start_vllm(concurrency, log_path)
        _wait_healthy(server, log_path, timeout_s=900)
        kv_log = _extract_kv_log(log_path)
        kv_log["fell_back_to"] = concurrency
        max_conc = kv_log.get("max_concurrency")
        if max_conc is None or max_conc < FALLBACK_CONCURRENCY:
            _stop_server(server)
            raise RuntimeError(
                f"Maximum concurrency {max_conc} is below fallback {FALLBACK_CONCURRENCY}"
            )
    return server, concurrency, kv_log, time.time() - started


def _start_vllm(concurrency: int, log_path: Path):
    import subprocess
    import sys

    from eval.config import MODEL_ID, MODEL_REVISION

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_ID,
        "--revision",
        MODEL_REVISION,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--quantization",
        "awq",
        "--dtype",
        "float16",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "qwen3",
        "--enable-prefix-caching",
        "--max-num-seqs",
        str(concurrency),
        "--disable-log-requests",
    ]
    log_handle = log_path.open("w")
    server = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
    server._lab4_log_handle = log_handle
    return server


def _stop_server(server) -> None:
    import signal

    if server is None:
        return
    if server.poll() is None:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=30)
        except Exception:
            server.kill()
            server.wait(timeout=10)
    handle = getattr(server, "_lab4_log_handle", None)
    if handle is not None:
        handle.close()


def _run_commands(commands: list[list[str]]) -> None:
    import subprocess

    for command in commands:
        completed = subprocess.run(command, cwd=REMOTE_ROOT, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"eval command failed: {command}")


def _phase_commands(
    phase: str, concurrency: int, out: Path, extra_token_budget: int = 0
) -> list[list[str]]:
    import sys

    base = [
        sys.executable,
        "-m",
        "eval.run",
        "--base-url",
        "http://127.0.0.1:8000/v1",
        "--concurrency",
        str(concurrency),
    ]
    if extra_token_budget:
        base.extend(["--extra-token-budget", str(extra_token_budget)])
    if phase == "smoke":
        return [base + ["--policy", "react", "--limit", "4", "--out", str(out / "smoke")]]
    if phase == "pilot":
        return [
            base
            + [
                "--policies",
                "react",
                "verifier_retry",
                "--pilot",
                "--out",
                str(out / "pilot"),
            ]
        ]
    if phase == "main":
        if extra_token_budget <= 0:
            raise ValueError("phase main requires extra_token_budget from the pilot")
        return [
            base
            + [
                "--policies",
                "closed_book",
                "stuffed",
                "react",
                "react_extra",
                "verifier_retry",
                "--out",
                str(out / "main"),
            ]
        ]
    if phase == "injection":
        return [
            base
            + [
                "--policies",
                "react",
                "verifier_retry",
                "--injection",
                "--out",
                str(out / "injection"),
            ]
        ]
    raise ValueError(f"unknown phase {phase}")


def _wait_healthy(server, log_path: Path, timeout_s: int) -> None:
    import time
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited early; see {log_path}")
        handle = getattr(server, "_lab4_log_handle", None)
        if handle is not None:
            handle.flush()
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as response:
                if response.status == 200:
                    if handle is not None:
                        handle.flush()
                    return
        except Exception:
            time.sleep(2)
    raise TimeoutError("vLLM did not become healthy")


def _extract_kv_log(log_path: Path) -> dict:
    import re

    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    lines = [
        line
        for line in text.splitlines()
        if "KV cache" in line or "Maximum concurrency" in line or "GPU KV" in line
    ]
    max_concurrency = None
    for line in lines:
        match = re.search(r"Maximum concurrency.*?:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if match:
            max_concurrency = float(match.group(1))
    return {"lines": lines[-20:], "max_concurrency": max_concurrency}


@app.local_entrypoint()
def main(
    phase: str = "smoke",
    concurrency: int = 8,
    extra_token_budget: int = 0,
    output: str = "runs/modal",
):
    blocker = modal_auth_blocker()
    if blocker:
        raise SystemExit(blocker)
    if phase == "main" and extra_token_budget <= 0:
        raise SystemExit(
            "phase main requires --extra-token-budget measured on the pilot"
        )
    result = run_phase.remote(phase, concurrency, extra_token_budget)
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "last_phase.json").write_text(__import__("json").dumps(result, indent=2) + "\n")
    print(result)
