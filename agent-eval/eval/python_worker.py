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
    "operator",
    "heapq",
    "bisect",
    "string",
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
}


class Guard(ast.NodeVisitor):
    def visit_Import(self, node: ast.Import) -> None:
        raise ValueError("imports are provided by the sandbox; do not import")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        raise ValueError("imports are provided by the sandbox; do not import")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise ValueError("private attributes are blocked")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
            raise ValueError(f"name {node.id!r} is blocked")

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
            raise ValueError(f"call to {node.func.id!r} is blocked")
        self.generic_visit(node)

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


def main() -> int:
    payload = json.loads(sys.stdin.read())
    source = payload["code"]
    workdir = payload["workdir"]
    os.chdir(workdir)
    os.environ.clear()
    os.environ["PYTHONSAFEPATH"] = "1"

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
        json.dump(
            {
                "ok": True,
                "result": result if _jsonable(result) else repr(result),
                "stdout": out[-8000:],
                "stderr": err[-2000:],
            },
            sys.stdout,
        )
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
