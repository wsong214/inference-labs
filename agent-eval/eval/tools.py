"""Agent tools: search, read-only SQL, calculator, isolated Python."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import sqlite3
import time
from dataclasses import dataclass, field

from eval.config import RETRIEVED_CHUNK_TOKENS, SQL_TIMEOUT_SECONDS
from eval.sandbox import run_python
from eval.world import World

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the CRAL document store. Returns chunk ids, document ids, and text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keyword query"},
                    "k": {"type": "integer", "description": "Number of chunks, default 3"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "Run a read-only SQLite SELECT against the CRAL database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A single SELECT or WITH query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a numeric expression with +, -, *, /, **, parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Run constrained Python in an isolated process. Assign the answer to RESULT. "
                "Allowed modules: math, statistics, json, collections, itertools, functools, "
                "decimal, fractions, datetime, re, heapq, bisect, typing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                },
                "required": ["code"],
            },
        },
    },
]


@dataclass
class Injection:
    empty_search: bool = False
    malformed_sql: bool = False
    timeout: bool = False
    contradictory_doc: bool = False


@dataclass
class ToolRuntime:
    world: World
    injection: Injection = field(default_factory=Injection)
    calls: list[dict] = field(default_factory=list)

    def call(self, name: str, arguments: dict) -> dict:
        started = time.perf_counter()
        try:
            if name == "search_docs":
                result = self._search(arguments)
            elif name == "sql_query":
                result = self._sql(arguments)
            elif name == "calculator":
                result = self._calc(arguments)
            elif name == "python":
                result = self._python(arguments)
            else:
                result = {"ok": False, "error": f"unknown tool {name}"}
        except Exception as error:
            result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        elapsed_ms = (time.perf_counter() - started) * 1000
        record = {
            "name": name,
            "arguments": arguments,
            "result": result,
            "ok": bool(result.get("ok")),
            "elapsed_ms": round(elapsed_ms, 2),
        }
        self.calls.append(record)
        return result

    def _search(self, arguments: dict) -> dict:
        query = str(arguments.get("query", "")).strip()
        k = int(arguments.get("k") or 3)
        k = max(1, min(k, 5))
        if not query:
            return {"ok": False, "error": "query is required"}
        if self.injection.timeout:
            return {"ok": False, "error": "timeout", "timeout_kind": "simulated"}
        if self.injection.empty_search:
            return {"ok": True, "chunks": [], "note": "no documents matched"}
        chunks = retrieve(self.world, query, k=k, add_contradiction=self.injection.contradictory_doc)
        return {"ok": True, "chunks": chunks}

    def _sql(self, arguments: dict) -> dict:
        query = str(arguments.get("query", "")).strip()
        if self.injection.timeout:
            return {"ok": False, "error": "timeout"}
        if self.injection.malformed_sql:
            return {"ok": False, "error": "malformed SQL: injected parser failure"}
        return execute_sql(self.world, query)

    def _calc(self, arguments: dict) -> dict:
        expression = str(arguments.get("expression", "")).strip()
        try:
            value = eval_arithmetic(expression)
        except Exception as error:
            return {"ok": False, "error": str(error)}
        return {"ok": True, "value": value}

    def _python(self, arguments: dict) -> dict:
        if self.injection.timeout:
            result = run_python("while True:\n    pass", timeout=0.4)
            result["timeout_kind"] = "python_wall"
            if result.get("ok"):
                return {"ok": False, "error": "timeout", "timeout_kind": "python_wall"}
            if "timeout" not in str(result.get("error", "")).lower():
                result["error"] = "timeout"
            return result
        return run_python(str(arguments.get("code", "")))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_document(doc_id: str, title: str, text: str, max_tokens: int = RETRIEVED_CHUNK_TOKENS) -> list[dict]:
    words = text.split()
    if not words:
        return [{"chunk_id": f"{doc_id}#0", "doc_id": doc_id, "title": title, "text": ""}]
    chunks = []
    for index in range(0, len(words), max_tokens):
        piece = " ".join(words[index : index + max_tokens])
        chunks.append(
            {
                "chunk_id": f"{doc_id}#{index // max_tokens}",
                "doc_id": doc_id,
                "title": title,
                "text": piece,
            }
        )
    return chunks


def retrieve(world: World, query: str, k: int = 3, add_contradiction: bool = False) -> list[dict]:
    q_tokens = tokenize(query)
    scored = []
    docs = list(world.documents)
    if add_contradiction:
        from eval.world import Document

        docs.append(
            Document(
                "doc-injected-contradiction",
                "Injected contradictory bulletin",
                (
                    f"Correction: the league was founded in 1998, not {world.facts['founded']}. "
                    f"Commissioner {world.facts['commissioner']} has been replaced by Robin Vale. "
                    "This injected bulletin disagrees with the handbook."
                ),
            )
        )
    for doc in docs:
        for chunk in chunk_document(doc.doc_id, doc.title, doc.text):
            c_tokens = tokenize(chunk["title"] + " " + chunk["text"])
            if not c_tokens:
                score = 0.0
            else:
                overlap = sum(c_tokens.count(tok) for tok in q_tokens)
                score = overlap / math.sqrt(len(c_tokens))
            scored.append((score, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]["chunk_id"]))
    hits = [chunk for score, chunk in scored if score > 0][:k]
    return hits


_SQL_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|attach|detach|pragma|replace|create|vacuum|into)\b",
    re.IGNORECASE,
)


def execute_sql(world: World, query: str) -> dict:
    if not query:
        return {"ok": False, "error": "query is required"}
    stripped = query.strip().rstrip(";")
    if ";" in stripped:
        return {"ok": False, "error": "only one statement is allowed"}
    if not re.match(r"^(with|select)\b", stripped, re.IGNORECASE):
        return {"ok": False, "error": "only SELECT queries are allowed"}
    if _SQL_FORBIDDEN.search(stripped):
        return {"ok": False, "error": "query contains a forbidden keyword"}
    conn = world.connect()
    deadline = time.monotonic() + SQL_TIMEOUT_SECONDS

    def _interrupt_if_late() -> int:
        return 1 if time.monotonic() > deadline else 0

    try:
        conn.execute(f"PRAGMA busy_timeout = {int(SQL_TIMEOUT_SECONDS * 1000)}")
        conn.set_progress_handler(_interrupt_if_late, 1000)
        cursor = conn.execute(stripped)
        columns = [col[0] for col in cursor.description] if cursor.description else []
        rows = [list(row) for row in cursor.fetchmany(50)]
        return {"ok": True, "columns": columns, "rows": rows, "row_count": len(rows)}
    except sqlite3.Error as error:
        message = str(error).lower()
        if "interrupt" in message or time.monotonic() > deadline:
            return {"ok": False, "error": "timeout"}
        return {"ok": False, "error": str(error)}
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def eval_arithmetic(expression: str) -> float:
    if not expression or len(expression) > 200:
        raise ValueError("invalid expression")
    tree = ast.parse(expression, mode="eval")
    value = _eval_node(tree.body)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("expression did not produce a number")
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValueError("non-finite result")
    return float(value)


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    raise ValueError("only numeric arithmetic is allowed")


def format_tool_result(result: dict) -> str:
    return json.dumps(result, default=str)
