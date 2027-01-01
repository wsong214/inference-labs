"""torch.profiler helpers and the Modal Nsight probe."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule


def device_properties() -> dict:
    if not torch.cuda.is_available():
        return {"cuda": False}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "name": props.name,
        "major": props.major,
        "minor": props.minor,
        "multi_processor_count": props.multi_processor_count,
        "total_memory_bytes": props.total_memory,
        "l2_cache_size": getattr(props, "L2_cache_size", None),
    }


def _run(cmd: list[str], timeout: int = 60, env=None, cwd=None) -> dict:
    try:
        completed = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=timeout,
            env=env, cwd=cwd,
        )
        return {
            "cmd": cmd,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
            "ok": completed.returncode == 0,
        }
    except Exception as exc:
        return {"cmd": cmd, "ok": False, "error": str(exc)}


def nsight_probe(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "ncu_version": _run(["ncu", "--version"]),
        "nsys_version": _run(["nsys", "--version"]),
        "ncu_which": shutil.which("ncu"),
        "nsys_which": shutil.which("nsys"),
    }
    x = torch.randn(1024, 1024, device="cuda")
    torch.cuda.synchronize()
    python = shutil.which("python") or shutil.which("python3") or "python"
    result["ncu_launch"] = _run(
        ["ncu", "--target-processes", "all", "-o", str(out_dir / "probe"), python, "-c",
         "import torch; x=torch.randn(256,256,device='cuda'); y=x@x; torch.cuda.synchronize()"],
        timeout=90,
    )
    result["nsys_profile"] = _run(
        ["nsys", "profile", "-o", str(out_dir / "probe-nsys"), "--force-overwrite", "true",
         python, "-c",
         "import torch; x=torch.randn(256,256,device='cuda'); y=x@x; torch.cuda.synchronize()"],
        timeout=90,
    )
    return result


def ncu_kernel_b(out_dir: Path, pythonpath: str) -> dict:
    """One Kernel B ncu report at S=8160. Call only after the Nsight probe succeeds."""
    import os
    import sys

    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath
    script = (
        "import torch\n"
        "from int8kv.quantize import quantize_labcache\n"
        "from int8kv.shapes import QWEN_05B\n"
        "from int8kv.triton_kernels import decode_attention_int8\n"
        "shape = QWEN_05B\n"
        "seq = 8160\n"
        "torch.manual_seed(8160)\n"
        "query = torch.randn(shape['hq'], shape['dim'], device='cuda', dtype=torch.float16)\n"
        "key = torch.randn(shape['hkv'], seq, shape['dim'], device='cuda', dtype=torch.float16)\n"
        "value = torch.randn(shape['hkv'], seq, shape['dim'], device='cuda', dtype=torch.float16)\n"
        "k_q, k_s = quantize_labcache(key)\n"
        "v_q, v_s = quantize_labcache(value)\n"
        "decode_attention_int8(query, k_q, k_s, v_q, v_s, shape['gqa_group'])\n"
        "torch.cuda.synchronize()\n"
    )
    report = out_dir / "kernel-b-s8160"
    result = _run(
        ["ncu", "--target-processes", "all", "-o", str(report), sys.executable, "-c", script],
        timeout=600,
        env=env,
    )
    result["seq"] = 8160
    result["report"] = str(report) + ".ncu-rep"
    result["attempted"] = True
    return result


def profile_steps(fn, out_path: Path, wait=1, warmup=1, active=3) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        schedule=schedule(wait=wait, warmup=warmup, active=active),
    ) as prof:
        steps = wait + warmup + active
        for _ in range(steps):
            fn()
            prof.step()
    torch.cuda.synchronize()
    trace_path = out_path.with_suffix(".json")
    prof.export_chrome_trace(str(trace_path))
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=40)
    summary_path = out_path.with_suffix(".txt")
    summary_path.write_text(table)
    events = []
    for item in prof.key_averages():
        events.append({
            "key": item.key,
            "cuda_time_total_us": getattr(item, "cuda_time_total", 0),
            "cpu_time_total_us": item.cpu_time_total,
            "count": item.count,
        })
    json_path = out_path.with_suffix(".events.json")
    json_path.write_text(json.dumps(events, indent=2) + "\n")
    return {
        "trace": str(trace_path),
        "table": str(summary_path),
        "events": str(json_path),
        "top": events[:15],
    }
