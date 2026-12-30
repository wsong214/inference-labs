"""GSM8K and MMLU scoring against a live OpenAI-compatible server."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from client import Request, closed_loop
from pins import (
    GSM8K_MAX_TOKENS,
    MMLU_MAX_TOKENS,
    QUALITY_CONCURRENCY,
    QWEN_CHAT_TEMPLATE,
)

GSM8K_ANSWER = re.compile(r"####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")
LAST_NUMBER = re.compile(r"-?[0-9][0-9,]*(?:\.[0-9]+)?")
MMLU_LETTER = re.compile(r"\b([ABCD])\b", re.IGNORECASE)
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
    match = MMLU_LETTER.search((text or "").strip())
    return match.group(1).upper() if match else None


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


def load_eval_items(eval_dir: Path | None = None) -> dict:
    root = eval_dir or EVAL_DIR
    gsm = load_jsonl(root / "gsm8k_500.jsonl")
    mmlu = load_jsonl(root / "mmlu_1000.jsonl")
    if len(gsm) != 500 or len(mmlu) != 1000:
        raise RuntimeError(f"expected 500 GSM8K and 1000 MMLU items, got {len(gsm)} and {len(mmlu)}")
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
    }


async def run_quality(client, model: str, items: dict | None = None, concurrency: int = QUALITY_CONCURRENCY):
    items = items or load_eval_items()
    requests = quality_requests(items)
    start, traces = await closed_loop(client, requests, concurrency, model)
    graded = grade_quality(items, traces)
    graded["duration_s"] = (max(trace.done_s for trace in traces) - start) if traces else None
    graded["n_requests"] = len(traces)
    return graded, traces
