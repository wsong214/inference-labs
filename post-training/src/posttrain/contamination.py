"""Cheap 8-gram overlap check against the eval prompts."""

from __future__ import annotations

import re
from collections.abc import Iterable

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def word_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    tokens = word_tokens(text)
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_eval_ngrams(texts: Iterable[str], n: int = 8) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for text in texts:
        grams.update(ngrams(text, n=n))
    return grams


def overlap_count(text: str, eval_grams: set[tuple[str, ...]], n: int = 8) -> int:
    if not eval_grams:
        return 0
    return len(ngrams(text, n=n) & eval_grams)


def is_contaminated(text: str, eval_grams: set[tuple[str, ...]], n: int = 8) -> bool:
    return overlap_count(text, eval_grams, n=n) > 0
