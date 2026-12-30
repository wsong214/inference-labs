"""Run model-written Python in a constrained subprocess.

Candidates never execute in the parent. The child gets a private mount
namespace, no network, a writable work directory only, and CPU/memory caps.
If that isolation cannot be set up, the check fails closed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MEMORY_BYTES = 1024 * 1024 * 1024
FILE_SIZE_BYTES = 1_000_000
NOFILE = 32
NPROC = 32


class SandboxUnavailable(RuntimeError):
    """Raised when the host cannot provide the required isolation."""


def isolation_available() -> bool:
    if os.name != "posix":
        return False
    if shutil.which("unshare") is None:
        return False
    probe = subprocess.run(
        [
            "unshare",
            "--user",
            "--map-root-user",
            "--mount",
            "--net",
            "--pid",
            "--fork",
            "--kill-child",
            "true",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0


def _bind_sources() -> list[Path]:
    sources: list[Path] = []
    for raw in ("/usr", "/lib", "/lib64", "/bin", sys.base_prefix, sys.prefix):
        path = Path(raw)
        if path.exists() and path not in sources:
            sources.append(path)
    executable = Path(sys.executable)
    resolved = executable.resolve()
    for path in (executable, resolved):
        if not path.exists():
            continue
        if any(path == source or source in path.parents for source in sources):
            continue
        sources.append(path)
    return sources


def _enter_and_exec(newroot: Path, work: Path, candidate: Path, cpu_seconds: int) -> None:
    import resource

    def run(command: str) -> None:
        rc = os.system(command)
        if rc != 0:
            raise SandboxUnavailable(f"sandbox helper failed: {command} -> {rc}")

    def bind(src: Path, dst: Path, readonly: bool) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.touch()
        run(f"mount --bind '{src}' '{dst}'")
        if readonly:
            run(f"mount -o remount,ro,bind '{dst}'")

    run("mount --make-rprivate /")
    (newroot / "tmp").mkdir(exist_ok=True)
    run(f"mount -t tmpfs -o size=16m,nosuid,nodev tmpfs '{newroot / 'tmp'}'")
    for src in _bind_sources():
        bind(src, newroot / str(src).lstrip("/"), readonly=True)
    (newroot / "work").mkdir(exist_ok=True)
    bind(work, newroot / "work", readonly=False)
    (newroot / "dev").mkdir(exist_ok=True)
    for name in ("null", "zero", "urandom"):
        dst = newroot / "dev" / name
        dst.touch()
        run(f"mount --bind '/dev/{name}' '{dst}'")

    os.chroot(newroot)
    os.chdir("/work")
    cpu = max(1, int(cpu_seconds))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE_BYTES, FILE_SIZE_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (NOFILE, NOFILE))
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (NPROC, NPROC))
    except (ValueError, OSError, resource.error):
        pass
    python = sys.executable
    os.execv(python, [python, "-I", str(candidate)])


def run_constrained_python(
    program: str,
    timeout_s: float = 2.0,
) -> tuple[bool, str]:
    """Execute `program` in the sandbox. Return (ok, detail)."""
    if not isolation_available():
        return False, "sandbox unavailable"
    cpu_seconds = max(1, int(timeout_s) + 1)
    with tempfile.TemporaryDirectory(prefix="quant-sandbox-") as tmp:
        tmp_path = Path(tmp)
        work = tmp_path / "work"
        newroot = tmp_path / "root"
        work.mkdir()
        newroot.mkdir()
        candidate = work / "candidate.py"
        candidate.write_text(program, encoding="utf-8")
        env = os.environ.copy()
        env["QUANT_SANDBOX_ROOT"] = str(newroot)
        env["QUANT_SANDBOX_WORK"] = str(work)
        env["QUANT_SANDBOX_CANDIDATE"] = "/work/candidate.py"
        env["QUANT_SANDBOX_CPU"] = str(cpu_seconds)
        command = [
            "unshare",
            "--user",
            "--map-root-user",
            "--mount",
            "--net",
            "--pid",
            "--fork",
            "--kill-child",
            sys.executable,
            str(Path(__file__).resolve()),
            "--enter",
        ]
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
                env=env,
                cwd=str(work),
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except OSError as exc:
            return False, f"sandbox unavailable: {exc}"
    if proc.returncode == 0:
        return True, "ok"
    err = (proc.stderr or proc.stdout or "failed").strip().splitlines()
    detail = err[-1] if err else "failed"
    if "sandbox helper failed" in detail or "SandboxUnavailable" in (proc.stderr or ""):
        return False, "sandbox unavailable"
    return False, detail


def _enter_from_env() -> None:
    newroot = Path(os.environ["QUANT_SANDBOX_ROOT"])
    work = Path(os.environ["QUANT_SANDBOX_WORK"])
    candidate = Path(os.environ["QUANT_SANDBOX_CANDIDATE"])
    cpu_seconds = int(os.environ["QUANT_SANDBOX_CPU"])
    _enter_and_exec(newroot, work, candidate, cpu_seconds)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--enter":
        _enter_from_env()
    raise SystemExit("sandbox.py is not a standalone runner")
