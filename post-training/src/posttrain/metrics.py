"""Deterministic graders and style metrics."""

from __future__ import annotations

import math
import re
from collections import Counter

REFUSAL_RE = re.compile(
    r"\b(i (can't|cannot|am unable to)|i'm sorry,? but|as an ai|i will not|i won't)\b",
    re.IGNORECASE,
)
GSM_HASH_RE = re.compile(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)")
NUMBER_RE = re.compile(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?")
MMLU_RE = re.compile(r"\b([ABCD])\b")


def normalize_number(text: str) -> str | None:
    if text is None:
        return None
    cleaned = text.replace(",", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def extract_gsm8k_answer(text: str) -> str | None:
    hashed = GSM_HASH_RE.findall(text or "")
    if hashed:
        return normalize_number(hashed[-1])
    numbers = NUMBER_RE.findall(text or "")
    if not numbers:
        return None
    return normalize_number(numbers[-1])


def gsm8k_correct(prediction: str, gold: str) -> bool:
    gold_answer = extract_gsm8k_answer(gold) or normalize_number(gold)
    pred_answer = extract_gsm8k_answer(prediction)
    return gold_answer is not None and pred_answer == gold_answer


def extract_mmlu_choice(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    if stripped[:1].upper() in {"A", "B", "C", "D"} and (
        len(stripped) == 1 or stripped[1] in {".", ")", ":", " "}
    ):
        return stripped[:1].upper()
    matches = MMLU_RE.findall(stripped.upper())
    return matches[0] if matches else None


def mmlu_correct(prediction: str, gold: str) -> bool:
    choice = extract_mmlu_choice(prediction)
    return choice is not None and choice == str(gold).strip().upper()[:1]


def refusal_rate(texts: list[str]) -> float:
    if not texts:
        return 0.0
    hits = sum(1 for text in texts if REFUSAL_RE.search(text or ""))
    return hits / len(texts)


def trigram_repeat_rate(text: str) -> float:
    tokens = re.findall(r"\S+", text or "")
    if len(tokens) < 3:
        return 0.0
    grams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(grams)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def binomial_half_width(accuracy: float, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return float("nan")
    p = min(max(accuracy, 0.0), 1.0)
    return z * math.sqrt(p * (1.0 - p) / n)


def paired_delta(a: list[bool], b: list[bool]) -> dict:
    if len(a) != len(b) or not a:
        raise ValueError("paired_delta needs two non-empty lists of equal length")
    n = len(a)
    delta = (sum(b) - sum(a)) / n
    # Wald interval on the paired difference of means.
    diffs = [int(y) - int(x) for x, y in zip(a, b)]
    mean_diff = sum(diffs) / n
    var = sum((d - mean_diff) ** 2 for d in diffs) / max(n - 1, 1)
    half = 1.96 * math.sqrt(var / n)
    return {
        "n": n,
        "delta": delta,
        "ci95": [mean_diff - half, mean_diff + half],
        "a_acc": sum(a) / n,
        "b_acc": sum(b) / n,
    }


def length_controlled_win(winner_len: int, loser_len: int, slack: float = 1.10) -> bool:
    """A win counts as length-controlled only if the winner is not much longer."""
    if loser_len <= 0:
        return winner_len <= 0
    return winner_len <= loser_len * slack
