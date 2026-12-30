"""Process-isolated Python tool.

The proposal allowed an in-process interpreter. That is not isolation: a snippet
can walk frames, import os, or open sockets. This tool runs a fresh interpreter
in a user+network namespace when the kernel allows it, with CPU, memory, file,
and wall-clock limits, a private temp directory, and an AST allowlist.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from eval.config import (
    PYTHON_CPU_SECONDS,
    PYTHON_MEMORY_BYTES,
    PYTHON_OUTPUT_BYTES,
    PYTHON_WALL_SECONDS,
)

WORKER = Path(__file__).resolve().parent / "python_worker.py"


def isolation_capabilities() -> dict[str, bool]:
    return {
        "unshare_user_net": _unshare_works(),
        "rlimits": True,
        "subprocess": True,
    }


def run_python(code: str, timeout: float | None = None) -> dict:
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "error": "python tool requires a non-empty code string"}
    if len(code) > 8000:
        return {"ok": False, "error": "python tool code exceeds 8000 characters"}

    wall = PYTHON_WALL_SECONDS if timeout is None else timeout
    workdir = tempfile.mkdtemp(prefix="agent-eval-py-")
    try:
        return _run_isolated(code, workdir, wall)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _run_isolated(code: str, workdir: str, wall: float) -> dict:
    payload = json.dumps({"code": code, "workdir": workdir})
    command = _command()
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    try:
        completed = subprocess.run(
            command,
            input=payload,
            text=True,
            capture_output=True,
            timeout=wall,
            cwd=workdir,
            env=env,
            preexec_fn=_limit_child,
            start_new_session=True,
        )
    except subprocess.TimeoutExpired as error:
        _kill_group(error)
        return {"ok": False, "error": "timeout", "isolated": True}
    except Exception as error:
        return {"ok": False, "error": f"sandbox failed: {error}", "isolated": True}

    stdout = (completed.stdout or "")[:PYTHON_OUTPUT_BYTES]
    if completed.returncode != 0 and not stdout.strip():
        err = (completed.stderr or "sandbox process failed")[:2000]
        if completed.returncode in (-signal.SIGKILL, -signal.SIGXCPU, 137, 152):
            return {"ok": False, "error": "timeout or resource limit", "isolated": True}
        return {"ok": False, "error": err, "isolated": True}
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return {
            "ok": False,
            "error": "sandbox returned non-JSON",
            "stdout": stdout[:1000],
            "isolated": True,
        }
    result["isolated"] = True
    result["isolation"] = "unshare-user-net" if command[0] == "unshare" else "subprocess-rlimit"
    return result


def _command() -> list[str]:
    python = [sys.executable, "-I", "-B", str(WORKER)]
    if _unshare_works():
        return ["unshare", "--user", "--net", "--map-root-user", *python]
    return python


def _unshare_works() -> bool:
    try:
        completed = subprocess.run(
            ["unshare", "--user", "--net", "--map-root-user", "true"],
            capture_output=True,
            timeout=2,
            check=False,
        )
        return completed.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def _limit_child() -> None:
    cpu = PYTHON_CPU_SECONDS
    mem = PYTHON_MEMORY_BYTES
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _kill_group(error: subprocess.TimeoutExpired) -> None:
    pid = getattr(error, "pid", None)
    if pid:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
