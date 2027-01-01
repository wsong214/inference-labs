"""GSM8K and MMLU scoring against a live OpenAI-compatible server."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from client import Request, closed_loop
from pins import (
    GSM8K_CONFIG,
    GSM8K_DATASET,
    GSM8K_MAX_TOKENS,
    GSM8K_N,
    GSM8K_REVISION,
    GSM8K_SPLIT,
    MMLU_CONFIG,
    MMLU_DATASET,
    MMLU_MAX_TOKENS,
    MMLU_N,
    MMLU_REVISION,
    MMLU_SPLIT,
    QUALITY_CONCURRENCY,
    QWEN_CHAT_TEMPLATE,
)

GSM8K_ANSWER = re.compile(r"####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")
LAST_NUMBER = re.compile(r"-?[0-9][0-9,]*(?:\.[0-9]+)?")
MMLU_LONE = re.compile(r"^\s*[\(\[]?\s*([ABCD])\s*[\)\].:]?\s*$", re.IGNORECASE)
MMLU_MARKER = re.compile(
    r"(?:(?:the\s+)?(?:final\s+)?answer|choice|option)\s*(?:is|:|=)?\s*[\(\[]?\s*([ABCD])\b",
    re.IGNORECASE,
)
MMLU_TOKEN = re.compile(r"\b([ABCD])\b", re.IGNORECASE)
def default_eval_dir() -> Path:
    env = os.environ.get("LAB1_EVAL_DIR")
    candidates = [
        Path(env) if env else None,
        Path(__file__).resolve().parent / "eval",
        Path("/root/eval"),
        Path("/root/lab1-serving/eval"),
    ]
    for path in candidates:
        if path is not None and (path / "gsm8k_500.jsonl").exists():
            return path
    return Path(__file__).resolve().parent / "eval"


EVAL_DIR = default_eval_dir()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def gsm8k_gold(answer: str) -> str:
    match = GSM8K_ANSWER.search(answer)
    if not match:
        raise ValueError(f"Could not parse GSM8K answer: {answer!r}")
    return match.group(1).replace(",", "")


def gsm8k_strict(text: str) -> str | None:
    match = GSM8K_ANSWER.search(text or "")
    return match.group(1).replace(",", "") if match else None


def gsm8k_flexible(text: str) -> str | None:
    strict = gsm8k_strict(text)
    if strict is not None:
        return strict
    numbers = LAST_NUMBER.findall(text or "")
    return numbers[-1].replace(",", "") if numbers else None


def mmlu_letter(text: str) -> str | None:
    """Accept a lone A–D letter, or one letter after an explicit answer marker."""
    raw = (text or "").strip()
    if not raw:
        return None
    lone = MMLU_LONE.match(raw)
    if lone:
        return lone.group(1).upper()
    markers = [match.group(1).upper() for match in MMLU_MARKER.finditer(raw)]
    unique = set(markers)
    if len(unique) != 1:
        return None
    letter = markers[0]
    tokens = {match.group(1).upper() for match in MMLU_TOKEN.finditer(raw)}
    if tokens != {letter}:
        return None
    return letter


def gsm8k_prompt(question: str) -> str:
    body = (
        question.strip()
        + "\n\nSolve this step by step. After the reasoning, write a final line "
        "exactly in the form: #### <number>"
    )
    return QWEN_CHAT_TEMPLATE.format(prompt=body)


def mmlu_prompt(item: dict) -> str:
    letters = "ABCD"
    choices = "\n".join(f"{letters[i]}. {choice}" for i, choice in enumerate(item["choices"]))
    body = (
        "The following is a multiple choice question. Reply with only the letter "
        "A, B, C, or D.\n\n"
        f"{item['question'].strip()}\n{choices}\nAnswer:"
    )
    return QWEN_CHAT_TEMPLATE.format(prompt=body)


def item_ids_sha256(ids: list[str]) -> str:
    payload = "\n".join(ids) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_eval_manifest(eval_dir: Path | None = None) -> dict:
    root = eval_dir or EVAL_DIR
    path = root / "eval_manifest.json"
    if not path.exists():
        raise RuntimeError(f"missing eval manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _require_pinned_slice(name: str, rows: list[dict], spec: dict, expected: dict) -> None:
    if spec.get("dataset") != expected["dataset"]:
        raise RuntimeError(f"{name} dataset {spec.get('dataset')!r} != pinned {expected['dataset']!r}")
    if spec.get("revision") != expected["revision"]:
        raise RuntimeError(f"{name} revision {spec.get('revision')!r} != pinned {expected['revision']!r}")
    if spec.get("config") != expected["config"] or spec.get("split") != expected["split"]:
        raise RuntimeError(f"{name} config/split does not match the pinned draw")
    if spec.get("n") != expected["n"] or len(rows) != expected["n"]:
        raise RuntimeError(f"expected {expected['n']} {name} items, got {len(rows)}")
    ids = [row.get("id") for row in rows]
    if any(not item_id for item_id in ids) or len(set(ids)) != len(ids):
        raise RuntimeError(f"{name} items must have unique ids")
    digest = item_ids_sha256(ids)
    pinned = spec.get("item_ids_sha256")
    if digest != pinned:
        raise RuntimeError(f"{name} item ids do not match the frozen hash")


def load_eval_items(eval_dir: Path | None = None) -> dict:
    root = eval_dir or EVAL_DIR
    manifest = load_eval_manifest(root)
    gsm = load_jsonl(root / "gsm8k_500.jsonl")
    mmlu = load_jsonl(root / "mmlu_1000.jsonl")
    _require_pinned_slice(
        "gsm8k",
        gsm,
        manifest.get("gsm8k") or {},
        {
            "dataset": GSM8K_DATASET,
            "revision": GSM8K_REVISION,
            "config": GSM8K_CONFIG,
            "split": GSM8K_SPLIT,
            "n": GSM8K_N,
        },
    )
    _require_pinned_slice(
        "mmlu",
        mmlu,
        manifest.get("mmlu") or {},
        {
            "dataset": MMLU_DATASET,
            "revision": MMLU_REVISION,
            "config": MMLU_CONFIG,
            "split": MMLU_SPLIT,
            "n": MMLU_N,
        },
    )
    return {"gsm8k": gsm, "mmlu": mmlu}


def quality_requests(items: dict) -> list[Request]:
    requests = []
    index = 0
    for item in items["gsm8k"]:
        requests.append(
            Request(
                index,
                gsm8k_prompt(item["question"]),
                GSM8K_MAX_TOKENS,
                "gsm8k",
                ignore_eos=False,
                max_tokens=GSM8K_MAX_TOKENS,
            )
        )
        index += 1
    for item in items["mmlu"]:
        requests.append(
            Request(
                index,
                mmlu_prompt(item),
                MMLU_MAX_TOKENS,
                "mmlu",
                ignore_eos=False,
                max_tokens=MMLU_MAX_TOKENS,
            )
        )
        index += 1
    return requests


def grade_quality(items: dict, traces) -> dict:
    by_id = {trace.request_id: trace for trace in traces}
    gsm_strict = []
    gsm_flex = []
    mmlu_ok = []
    details = []
    for offset, item in enumerate(items["gsm8k"]):
        trace = by_id[offset]
        gold = gsm8k_gold(item["answer"])
        strict = gsm8k_strict(trace.text) == gold if not trace.error else False
        flexible = gsm8k_flexible(trace.text) == gold if not trace.error else False
        gsm_strict.append(bool(strict))
        gsm_flex.append(bool(flexible))
        details.append(
            {
                "id": item["id"],
                "task": "gsm8k",
                "gold": gold,
                "strict": bool(strict),
                "flexible": bool(flexible),
                "error": trace.error,
                "text": trace.text,
            }
        )
    base = len(items["gsm8k"])
    letters = "ABCD"
    for offset, item in enumerate(items["mmlu"]):
        trace = by_id[base + offset]
        gold = letters[item["answer"]]
        pred = mmlu_letter(trace.text) if not trace.error else None
        ok = pred == gold
        mmlu_ok.append(bool(ok))
        details.append(
            {
                "id": item["id"],
                "task": "mmlu",
                "gold": gold,
                "pred": pred,
                "correct": bool(ok),
                "error": trace.error,
                "text": trace.text,
            }
        )
    return {
        "gsm8k_strict_acc": sum(gsm_strict) / len(gsm_strict),
        "gsm8k_flexible_acc": sum(gsm_flex) / len(gsm_flex),
        "mmlu_acc": sum(mmlu_ok) / len(mmlu_ok),
        "gsm8k_strict": gsm_strict,
        "gsm8k_flexible": gsm_flex,
        "mmlu": mmlu_ok,
        "details": details,
        "errors": sum(1 for trace in traces if trace.error),
        "unparsed_mmlu": sum(1 for row in details if row["task"] == "mmlu" and row.get("pred") is None),
    }


def require_quality_complete(graded: dict) -> None:
    errors = int(graded.get("errors") or 0)
    if errors:
        raise RuntimeError(f"quality run had {errors} item errors")
    expected = GSM8K_N + MMLU_N
    if graded.get("n_requests") not in (None, expected):
        raise RuntimeError(f"quality run scored {graded.get('n_requests')} items, expected {expected}")


async def run_quality(client, model: str, items: dict | None = None, concurrency: int = QUALITY_CONCURRENCY):
    items = items or load_eval_items()
    requests = quality_requests(items)
    start, traces = await closed_loop(client, requests, concurrency, model)
    graded = grade_quality(items, traces)
    graded["duration_s"] = (max(trace.done_s for trace in traces) - start) if traces else None
    graded["n_requests"] = len(traces)
    return graded, traces
