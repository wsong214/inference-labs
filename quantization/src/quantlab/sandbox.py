"""Run model-written Python in a constrained subprocess.

Candidates never execute in the parent. The child always gets a temp work
directory, CPU/memory/file limits, and no network. When the host allows user
namespaces, the child also gets a private mount root. GitHub-hosted runners
often block those namespaces, so a seccomp fallback still denies sockets.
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

# Denied socket syscalls. Numbers are Linux ABI-specific.
_SOCKET_SYSCALLS = {
    "x86_64": (
        41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 288, 299, 307,
    ),
    "amd64": (
        41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 288, 299, 307,
    ),
    "aarch64": (
        198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212,
        242, 243, 269,
    ),
    "arm64": (
        198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212,
        242, 243, 269,
    ),
}
_AUDIT_ARCH = {
    "x86_64": 0xC000003E,
    "amd64": 0xC000003E,
    "aarch64": 0xC00000B7,
    "arm64": 0xC00000B7,
}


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


def _apply_rlimits(cpu_seconds: int) -> None:
    import resource

    cpu = max(1, int(cpu_seconds))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE_BYTES, FILE_SIZE_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (NOFILE, NOFILE))
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (NPROC, NPROC))
    except (ValueError, OSError, resource.error):
        pass


def _deny_network_syscalls() -> None:
    """Install a seccomp filter that returns EPERM for socket syscalls."""
    import ctypes
    import platform

    machine = platform.machine().lower()
    denied = _SOCKET_SYSCALLS.get(machine)
    arch = _AUDIT_ARCH.get(machine)
    if denied is None or arch is None:
        raise SandboxUnavailable(f"no socket seccomp map for {machine}")

    class SockFilter(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_ushort),
            ("jt", ctypes.c_ubyte),
            ("jf", ctypes.c_ubyte),
            ("k", ctypes.c_uint),
        ]

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(SockFilter))]

    # BPF: load arch, load nr, deny listed syscalls, allow the rest.
    bpf_ld_w_abs = 0x20
    bpf_jmp_jeq_k = 0x15
    bpf_ret_k = 0x06
    seccomp_ret_allow = 0x7FFF0000
    seccomp_ret_errno = 0x00050000
    eperm = 1
    filters = [
        SockFilter(bpf_ld_w_abs, 0, 0, 4),
        SockFilter(bpf_jmp_jeq_k, 1, 0, arch),
        SockFilter(bpf_ret_k, 0, 0, 0x80000000),  # SECCOMP_RET_KILL
        SockFilter(bpf_ld_w_abs, 0, 0, 0),
    ]
    for index, number in enumerate(denied):
        remaining = len(denied) - index - 1
        filters.append(SockFilter(bpf_jmp_jeq_k, 0, 1, number))
        filters.append(SockFilter(bpf_ret_k, 0, 0, seccomp_ret_errno | eperm))
        if remaining == 0:
            break
    filters.append(SockFilter(bpf_ret_k, 0, 0, seccomp_ret_allow))

    array = (SockFilter * len(filters))(*filters)
    prog = SockFprog(len(filters), array)
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_no_new_privs = 38
    pr_set_seccomp = 22
    seccomp_mode_filter = 2
    if libc.prctl(pr_set_no_new_privs, 1, 0, 0, 0) != 0:
        raise SandboxUnavailable("PR_SET_NO_NEW_PRIVS failed")
    if libc.prctl(pr_set_seccomp, seccomp_mode_filter, ctypes.byref(prog)) != 0:
        raise SandboxUnavailable("seccomp filter failed")


def _restrict_open(work: Path) -> None:
    """Allow writes only under the work directory. Runtime reads stay open."""
    import builtins
    import io

    work = work.resolve()
    runtime_roots = []
    for raw in ("/usr", "/lib", "/lib64", "/bin", sys.base_prefix, sys.prefix, sys.exec_prefix):
        path = Path(raw)
        if path.exists():
            runtime_roots.append(path.resolve())

    def allowed(path: Path, writing: bool) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return False
        if resolved == work or work in resolved.parents:
            return True
        if writing:
            return False
        return any(resolved == root or root in resolved.parents for root in runtime_roots)

    real_open = builtins.open
    real_io_open = io.open
    real_os_open = os.open

    def check(file, mode="r") -> None:
        if isinstance(file, int):
            return
        writing = any(flag in str(mode) for flag in ("w", "a", "x", "+"))
        if not allowed(Path(file), writing):
            raise PermissionError(f"sandbox blocked path: {file}")

    def guarded_open(file, mode="r", *args, **kwargs):
        check(file, mode)
        return real_open(file, mode, *args, **kwargs)

    def guarded_io_open(file, mode="r", *args, **kwargs):
        check(file, mode)
        return real_io_open(file, mode, *args, **kwargs)

    def guarded_os_open(path, flags, *args, **kwargs):
        writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        if not allowed(Path(path), writing):
            raise PermissionError(f"sandbox blocked path: {path}")
        return real_os_open(path, flags, *args, **kwargs)

    builtins.open = guarded_open
    io.open = guarded_io_open
    os.open = guarded_os_open


def _enter_and_exec(newroot: Path, work: Path, candidate: Path, cpu_seconds: int) -> None:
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
    _apply_rlimits(cpu_seconds)
    python = sys.executable
    os.execv(python, [python, "-I", str(candidate)])


def _run_portable(work: Path, candidate: Path, cpu_seconds: int) -> None:
    os.chdir(work)
    _apply_rlimits(cpu_seconds)
    _deny_network_syscalls()
    _restrict_open(work)
    source = candidate.read_text(encoding="utf-8")
    exec(compile(source, str(candidate), "exec"), {"__name__": "__main__", "__file__": str(candidate)})


def _command_result(command: list[str], timeout_s: float, cwd: Path, env: dict[str, str]) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
            cwd=str(cwd),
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


def run_constrained_python(
    program: str,
    timeout_s: float = 2.0,
) -> tuple[bool, str]:
    """Execute `program` in the sandbox. Return (ok, detail)."""
    cpu_seconds = max(1, int(timeout_s) + 1)
    with tempfile.TemporaryDirectory(prefix="quant-sandbox-") as tmp:
        tmp_path = Path(tmp)
        work = tmp_path / "work"
        newroot = tmp_path / "root"
        work.mkdir()
        newroot.mkdir()
        candidate = work / "candidate.py"
        candidate.write_text(program, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin"),
            "HOME": str(work),
            "TMPDIR": str(work),
            "PYTHONNOUSERSITE": "1",
            "QUANT_SANDBOX_ROOT": str(newroot),
            "QUANT_SANDBOX_WORK": str(work),
            "QUANT_SANDBOX_CANDIDATE": str(candidate),
            "QUANT_SANDBOX_CPU": str(cpu_seconds),
        }
        helper = str(Path(__file__).resolve())
        if isolation_available():
            env["QUANT_SANDBOX_CANDIDATE"] = "/work/candidate.py"
            namespaced = _command_result(
                [
                    "unshare",
                    "--user",
                    "--map-root-user",
                    "--mount",
                    "--net",
                    "--pid",
                    "--fork",
                    "--kill-child",
                    sys.executable,
                    helper,
                    "--enter",
                ],
                timeout_s,
                work,
                env,
            )
            if namespaced[0] or namespaced[1] != "sandbox unavailable":
                return namespaced
        env["QUANT_SANDBOX_CANDIDATE"] = str(candidate)
        return _command_result(
            [sys.executable, "-I", helper, "--portable"],
            timeout_s,
            work,
            env,
        )


def _enter_from_env() -> None:
    newroot = Path(os.environ["QUANT_SANDBOX_ROOT"])
    work = Path(os.environ["QUANT_SANDBOX_WORK"])
    candidate = Path(os.environ["QUANT_SANDBOX_CANDIDATE"])
    cpu_seconds = int(os.environ["QUANT_SANDBOX_CPU"])
    _enter_and_exec(newroot, work, candidate, cpu_seconds)


def _portable_from_env() -> None:
    work = Path(os.environ["QUANT_SANDBOX_WORK"])
    candidate = Path(os.environ["QUANT_SANDBOX_CANDIDATE"])
    cpu_seconds = int(os.environ["QUANT_SANDBOX_CPU"])
    _run_portable(work, candidate, cpu_seconds)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--enter":
        _enter_from_env()
    elif len(sys.argv) == 2 and sys.argv[1] == "--portable":
        _portable_from_env()
        raise SystemExit(0)
    raise SystemExit("sandbox.py is not a standalone runner")
