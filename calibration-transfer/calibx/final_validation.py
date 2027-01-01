"""Frozen designs and paired statistics for the full-benchmark sprint."""

from __future__ import annotations

from decimal import Decimal
import re

import numpy as np

from .config import Checkpoint
from .types import Example

QWEN_BASE = Checkpoint("base", "Qwen/Qwen2.5-14B", "97e1e76335b7017d8f67c08a19d103c0504298c9")
QWEN_TARGET = Checkpoint("instruct", "Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8")
QWEN_CONTEXT = 2048
QWEN_GPU_MEMORY = 0.85
QWEN_SAMPLE = 200


def qwen_examples(examples, tulu_tokenizer, qwen_tokenizer):
    from .olmo_data import split_tulu_text

    retokenized = []
    for example in examples:
        formatted, answer = split_tulu_text(tulu_tokenizer, example)
        prompt = formatted.removeprefix("<|user|>\n").removesuffix("\n<|assistant|>\n")
        prompt_ids = qwen_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, return_dict=False,
        )
        answer_ids = qwen_tokenizer.encode(answer, add_special_tokens=False)
        tokens = (*prompt_ids, *answer_ids, qwen_tokenizer.eos_token_id)[:512]
        retokenized.append(Example(example.id, example.domain, tokens, len(prompt_ids)))
    return retokenized


def paired_interval(values, seed=0, n_boot=20_000):
    """Exact multinomial bootstrap of a sample with small discrete support."""
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("A finite nonempty vector is required")
    support, count = np.unique(values, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(values), count / len(values), size=n_boot)
    lo, hi = np.quantile((draws @ support) / len(values), [0.025, 0.975])
    return {"estimate": float(values.mean()), "ci95": [float(lo), float(hi)], "n": len(values)}


def aligned(left, right):
    def index(rows):
        result = {r["id"]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate prediction ID")
        return result
    a, b = index(left), index(right)
    if a.keys() != b.keys() or any(a[k]["task"] != b[k]["task"] for k in a):
        raise ValueError("Prediction IDs or tasks differ")
    return [(a[k], b[k]) for k in a]


def boxed_fallback(row):
    if row["answer"] is not None:
        return row["answer"]
    response = row["response"].rsplit("</think>", 1)[-1]
    boxes = re.findall(r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}", response)
    return str(Decimal(boxes[-1].replace(",", "")).normalize()) if boxes else None
