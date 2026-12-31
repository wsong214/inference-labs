"""Start and stop vLLM or SGLang, then read back cache flags and KV capacity."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
import signal
import socket
import subprocess
from time import perf_counter, sleep

import httpx

from pins import (
    ENFORCE_EAGER,
    GPU_MEMORY_UTILIZATION,
    MAX_NUM_BATCHED_TOKENS,
    MAX_NUM_SEQS,
    MAX_MODEL_LEN,
    PRECISIONS,
    SGLANG_MEM_FRACTION,
    TENSOR_PARALLEL,
)


KV_SIZE = re.compile(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", re.IGNORECASE)
MAX_CONCURRENCY = re.compile(
    r"Maximum concurrency for\s*([0-9,]+)\s*tokens(?: per request)?:\s*([0-9.]+)x?",
    re.IGNORECASE,
)
SGLANG_TOKENS = re.compile(r"#tokens:\s*([0-9]+)|max_total_num_tokens[=: ]+([0-9]+)", re.IGNORECASE)


class ServerStartupError(RuntimeError):
    pass


def parse_kv_log(text: str) -> dict:
    kv_tokens = None
    match = KV_SIZE.search(text)
    if match:
        kv_tokens = int(match.group(1).replace(",", ""))
    concurrency = {}
    for length, value in MAX_CONCURRENCY.findall(text):
        concurrency[int(length.replace(",", ""))] = float(value)
    sglang_tokens = None
    sglang = SGLANG_TOKENS.search(text)
    if sglang:
        sglang_tokens = int(sglang.group(1) or sglang.group(2))
    tokens = kv_tokens or sglang_tokens
    # vLLM 0.11.2 on L40S logged KV size and max-model-len concurrency, but
    # omitted the 256-token line that L4 printed. Derive it from KV capacity.
    concurrency_256 = concurrency.get(256)
    if concurrency_256 is None and tokens:
        concurrency_256 = tokens / 256
    return {
        "kv_cache_tokens": tokens,
        "max_concurrency": concurrency,
        "max_concurrency_256": concurrency_256,
        "max_concurrency_8192": concurrency.get(8192) or concurrency.get(MAX_MODEL_LEN),
    }


def require_startup_kv(kv: dict) -> None:
    if kv.get("kv_cache_tokens") is None:
        raise ServerStartupError("startup log did not print GPU KV cache size")
    if not kv.get("max_concurrency"):
        raise ServerStartupError("startup log did not print Maximum concurrency for N tokens")
    if kv.get("max_concurrency_256") is None:
        raise ServerStartupError("startup log did not print Maximum concurrency for 256 tokens")


def fp8_backend_status(log_text: str) -> dict:
    lowered = log_text.lower()
    marlin = "marlin" in lowered and ("fp8" in lowered or "weight-only" in lowered or "w8a16" in lowered)
    # vLLM 0.11.2 on L40S logs the compressed-tensors scheme and does not
    # always print the W8A8 kernel class name. Treat that scheme as the FP8
    # path unless the log also shows a Marlin weight-only fallback.
    w8a8 = any(
        token in lowered
        for token in (
            "compressedtensorsw8a8fp8",
            "w8a8",
            "fp8 cutlass",
            "cutlass fp8",
            "fp8_gemm",
            "quantization=compressed-tensors",
            "quantization': 'compressed-tensors'",
        )
    )
    failed = marlin and not w8a8
    if marlin and "compressed-tensors" in lowered and "w8a8" not in lowered and "cutlass" not in lowered:
        failed = True
        w8a8 = False
    return {
        "w8a8": w8a8,
        "marlin_fallback": failed,
        "ok": w8a8 and not failed,
        "note": "Marlin weight-only fallback" if failed else ("W8A8 path logged" if w8a8 else "FP8 backend not confirmed"),
    }


def vllm_command(executable, port, precision: str, prefix_caching: bool) -> list[str]:
    spec = PRECISIONS[precision]
    cmd = [
        executable,
        "serve",
        spec["model"],
        "--revision",
        spec["revision"],
        "--tokenizer-revision",
        spec["revision"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--dtype",
        spec["dtype"],
        "--tensor-parallel-size",
        str(TENSOR_PARALLEL),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--max-num-batched-tokens",
        str(MAX_NUM_BATCHED_TOKENS),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--generation-config",
        "vllm",
        "--stream-interval",
        "1",
        "--disable-log-requests",
    ]
    cmd.append("--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching")
    if spec["quantization"]:
        cmd.extend(["--quantization", spec["quantization"]])
    if ENFORCE_EAGER:
        cmd.append("--enforce-eager")
    return cmd


def sglang_command(port, model: str, revision: str, prefix_caching: bool) -> list[str]:
    cmd = [
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        "--revision",
        revision,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--context-length",
        str(MAX_MODEL_LEN),
        "--mem-fraction-static",
        str(SGLANG_MEM_FRACTION),
        "--tp",
        str(TENSOR_PARALLEL),
        "--dtype",
        "bfloat16",
    ]
    if not prefix_caching:
        cmd.append("--disable-radix-cache")
    return cmd


def free_port() -> int:
    # SGLang derives a gRPC port as HTTP port + 10000, so the HTTP port must
    # stay at or below 55535. macOS often assigns ephemeral ports above that.
    for _ in range(64):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port <= 55535:
            return port
    for port in range(55535, 20000, -1):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("could not find a free HTTP port that leaves room for SGLang gRPC")


@contextmanager
def serve_process(cmd, env, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with log_path.open("w") as log:
        print(json.dumps(cmd), file=log, flush=True)
        proc = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            yield proc, started
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)


def wait_healthy(port: int, proc, log_path, timeout: float) -> float:
    deadline = perf_counter() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while perf_counter() < deadline:
        if proc.poll() is not None:
            raise ServerStartupError(f"server exited with code {proc.returncode}; see {log_path}")
        try:
            response = httpx.get(url, timeout=1.0)
            if response.is_success:
                return perf_counter()
        except httpx.RequestError:
            pass
        sleep(0.5)
    raise ServerStartupError(f"server did not become healthy within {timeout}s; see {log_path}")


def read_vllm_settings(port: int, expect_prefix: bool) -> dict:
    response = httpx.get(
        f"http://127.0.0.1:{port}/server_info",
        params={"config_format": "json"},
        timeout=10,
    )
    response.raise_for_status()
    config = response.json()["vllm_config"]
    cache = config["cache_config"]
    scheduler = config["scheduler_config"]
    if bool(cache["enable_prefix_caching"]) is not expect_prefix:
        raise RuntimeError(
            f"prefix caching readback was {cache['enable_prefix_caching']}, expected {expect_prefix}"
        )
    if scheduler["max_num_seqs"] != MAX_NUM_SEQS:
        raise RuntimeError(f"max_num_seqs={scheduler['max_num_seqs']}, expected {MAX_NUM_SEQS}")
    if scheduler["max_num_batched_tokens"] != MAX_NUM_BATCHED_TOKENS:
        raise RuntimeError("max_num_batched_tokens readback mismatch")
    return {
        "enable_prefix_caching": bool(cache["enable_prefix_caching"]),
        "enable_chunked_prefill": scheduler.get("enable_chunked_prefill"),
        "max_num_seqs": scheduler["max_num_seqs"],
        "max_num_batched_tokens": scheduler["max_num_batched_tokens"],
        "gpu_memory_utilization": cache.get("gpu_memory_utilization"),
        "cache_dtype": cache.get("cache_dtype") or cache.get("dtype"),
        "raw": config,
    }


def engine_env(gpu=None) -> dict:
    env = {**os.environ, "VLLM_SERVER_DEV_MODE": "1", "MPLBACKEND": "Agg"}
    if gpu is not None:
        env.update(gpu.vllm_env())
    return env
