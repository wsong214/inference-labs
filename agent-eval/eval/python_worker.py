#!/usr/bin/env python3
"""Restricted Python worker. Invoked only by the sandbox parent."""

from __future__ import annotations

import ast
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout

ALLOWED_MODULES = {
    "math",
    "statistics",
    "json",
    "collections",
    "itertools",
    "functools",
    "decimal",
    "fractions",
    "datetime",
    "re",
    "heapq",
    "bisect",
    "typing",
}

FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.Await,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.Lambda,
)

FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "classmethod",
    "staticmethod",
    "property",
    "super",
    "type",
    "format",
}

FORBIDDEN_ATTRS = {
    "format",
    "format_map",
    "attrgetter",
    "methodcaller",
    "getitem",
}


class Guard(ast.NodeVisitor):
    def visit_Import(self, node: ast.Import) -> None:
        raise ValueError("imports are provided by the sandbox; do not import")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        raise ValueError("imports are provided by the sandbox; do not import")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
            raise ValueError("private or reflective attributes are blocked")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
            raise ValueError(f"name {node.id!r} is blocked")

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
            raise ValueError(f"call to {node.func.id!r} is blocked")
        if isinstance(node.func, ast.Attribute) and (
            node.func.attr.startswith("_") or node.func.attr in FORBIDDEN_ATTRS
        ):
            raise ValueError("reflective calls are blocked")
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        # f-strings can walk attributes through the format machinery.
        raise ValueError("f-strings are blocked")

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        raise ValueError("formatted values are blocked")

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, FORBIDDEN_NODES) and not isinstance(
            node, (ast.Import, ast.ImportFrom)
        ):
            raise ValueError(f"{type(node).__name__} is blocked")
        super().generic_visit(node)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"module {name!r} is not allowed")
    return __import__(name, globals, locals, fromlist, level)


def apply_limits(cpu_seconds: int, memory_bytes: int) -> dict:
    """Set required rlimits. Fail closed except for the documented macOS AS gap."""
    import resource

    notes = []
    required = [
        (resource.RLIMIT_CPU, cpu_seconds, cpu_seconds + 1, "CPU"),
        (resource.RLIMIT_FSIZE, 1024 * 1024, 1024 * 1024, "FSIZE"),
        (resource.RLIMIT_NOFILE, 32, 32, "NOFILE"),
        (resource.RLIMIT_CORE, 0, 0, "CORE"),
    ]
    if hasattr(resource, "RLIMIT_NPROC"):
        required.append((resource.RLIMIT_NPROC, 32, 32, "NPROC"))
    for which, soft, hard, name in required:
        _set_required(resource, which, soft, hard, name)

    if hasattr(resource, "RLIMIT_AS"):
        try:
            _set_required(
                resource,
                resource.RLIMIT_AS,
                memory_bytes,
                memory_bytes,
                "AS",
            )
        except (ValueError, OSError, resource.error) as error:
            if sys.platform == "darwin":
                notes.append(f"macOS RLIMIT_AS unavailable: {error}")
            else:
                raise
    return {"rlimit_notes": notes}


def _set_required(resource, which: int, soft: int, hard: int, name: str) -> None:
    current_soft, current_hard = resource.getrlimit(which)
    if current_hard != resource.RLIM_INFINITY:
        hard = min(hard, current_hard)
        soft = min(soft, hard)
    resource.setrlimit(which, (soft, hard))
    got_soft, got_hard = resource.getrlimit(which)
    if got_soft > soft or (got_hard != resource.RLIM_INFINITY and got_hard > hard):
        raise RuntimeError(f"required rlimit {name} was not applied")


def main() -> int:
    payload = json.loads(sys.stdin.read())
    source = payload["code"]
    workdir = payload["workdir"]
    cpu_seconds = int(payload.get("cpu_seconds") or 2)
    memory_bytes = int(payload.get("memory_bytes") or (1024 * 1024 * 1024))
    os.chdir(workdir)
    os.environ.clear()
    os.environ["PYTHONSAFEPATH"] = "1"

    try:
        limit_info = apply_limits(cpu_seconds, memory_bytes)
    except Exception as error:
        json.dump(
            {
                "ok": False,
                "error": f"required rlimit failed: {error}",
                "stdout": "",
            },
            sys.stdout,
        )
        return 0

    try:
        tree = ast.parse(source, mode="exec")
        Guard().visit(tree)
        compiled = compile(tree, "<python_tool>", "exec")
    except Exception as error:
        json.dump({"ok": False, "error": f"rejected: {error}", "stdout": ""}, sys.stdout)
        return 0

    safe_builtins = {
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "sorted": sorted,
        "reversed": reversed,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "round": round,
        "pow": pow,
        "divmod": divmod,
        "any": any,
        "all": all,
        "isinstance": isinstance,
        "print": print,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "ZeroDivisionError": ZeroDivisionError,
        "True": True,
        "False": False,
        "None": None,
        "__import__": _safe_import,
    }
    modules = {name: __import__(name) for name in sorted(ALLOWED_MODULES)}
    env = {"__builtins__": safe_builtins, **modules, "RESULT": None}

    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exec(compiled, env, env)  # noqa: S102  # restricted worker
        result = env.get("RESULT", None)
        out = stdout.getvalue()
        err = stderr.getvalue()
        payload_out = {
            "ok": True,
            "result": result if _jsonable(result) else repr(result),
            "stdout": out[-8000:],
            "stderr": err[-2000:],
        }
        if limit_info["rlimit_notes"]:
            payload_out["rlimit_notes"] = limit_info["rlimit_notes"]
        json.dump(payload_out, sys.stdout)
    except Exception as error:
        json.dump(
            {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
                "stdout": stdout.getvalue()[-8000:],
                "stderr": traceback.format_exc()[-2000:],
            },
            sys.stdout,
        )
    return 0


def _jsonable(value) -> bool:
    try:
        json.dumps(value)
        return True
    except TypeError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
