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
MMLU_LONE_RE = re.compile(r"^\s*\(?([ABCD])\)?(?:[\.\:\)])?\s*$", re.IGNORECASE)
MMLU_LEADING_RE = re.compile(r"^\s*\(?([ABCD])\)?[\.\:\)]\s+\S", re.IGNORECASE)
MMLU_MARKER_RE = re.compile(
    r"(?:final\s+answer|answer|choice|option)\s*(?:is|:)?\s*\(?\s*([ABCD])\s*\)?",
    re.IGNORECASE,
)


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


def extract_gsm8k_strict(text: str) -> str | None:
    """Read the GSM8K answer only from a #### line."""
    hashed = GSM_HASH_RE.findall(text or "")
    if not hashed:
        return None
    return normalize_number(hashed[-1])


def extract_gsm8k_flexible(text: str) -> str | None:
    """Use the #### answer when present, otherwise the last number."""
    strict = extract_gsm8k_strict(text)
    if strict is not None:
        return strict
    numbers = NUMBER_RE.findall(text or "")
    if not numbers:
        return None
    return normalize_number(numbers[-1])


def extract_gsm8k_answer(text: str) -> str | None:
    """Default GSM8K parse is the strict #### line."""
    return extract_gsm8k_strict(text)


def gsm8k_correct(prediction: str, gold: str, flexible: bool = False) -> bool:
    gold_answer = extract_gsm8k_flexible(gold) or normalize_number(gold)
    extract = extract_gsm8k_flexible if flexible else extract_gsm8k_strict
    pred_answer = extract(prediction)
    return gold_answer is not None and pred_answer == gold_answer


def extract_mmlu_choice(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    lone = MMLU_LONE_RE.match(stripped)
    if lone:
        return lone.group(1).upper()
    leading = MMLU_LEADING_RE.match(stripped)
    marked = [match.upper() for match in MMLU_MARKER_RE.findall(stripped)]
    letters = []
    if leading:
        letters.append(leading.group(1).upper())
    letters.extend(marked)
    unique = {letter for letter in letters if letter in {"A", "B", "C", "D"}}
    if len(unique) == 1:
        return unique.pop()
    return None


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
