"""Programmatic graders. No LLM judge."""

from __future__ import annotations

import json
import re

from eval.sqlutil import cells_equal, numbers_equal, tables_equal
from eval.tools import execute_sql
from eval.world import World

CLARIFY_MARKERS = (
    "clarify",
    "clarification",
    "which metric",
    "what criterion",
    "need more information",
    "underspecified",
    "please specify",
    "depends on",
    "what do you mean",
)
ABSTAIN_MARKERS = (
    "unanswerable",
    "abstain",
    "cannot be answered",
    "can't be answered",
    "not in the corpus",
    "not available",
    "insufficient evidence",
    "no information",
    "unknown",
)
CONTRADICTION_MARKERS = (
    "contradict",
    "conflict",
    "disagree",
    "inconsistent",
    "unresolved",
    "cannot determine",
    "can't determine",
)


def parse_final(text: str) -> dict:
    raw = text or ""
    status = _field(raw, "STATUS") or ""
    answer = _field(raw, "FINAL") or _field(raw, "ANSWER") or ""
    cites = _field(raw, "CITES") or _field(raw, "CITATIONS") or ""
    if not answer:
        answer = raw.strip().splitlines()[-1] if raw.strip() else ""
    citation_ids = [part.strip() for part in re.split(r"[,;\s]+", cites) if part.strip()]
    lowered = raw.lower()
    if not status:
        if any(marker in lowered for marker in CONTRADICTION_MARKERS):
            status = "contradiction"
        elif any(marker in lowered for marker in CLARIFY_MARKERS):
            status = "clarify"
        elif any(marker in lowered for marker in ABSTAIN_MARKERS):
            status = "abstain"
        else:
            status = "answer"
    return {
        "status": status.strip().lower(),
        "answer": answer.strip(),
        "citations": citation_ids,
        "raw": raw,
    }


def grade_task(task: dict, output: str, world: World, injection_active: bool = False) -> dict:
    parsed = parse_final(output)
    gold = task["gold"]
    expected_status = gold["status"]
    citation_ok = _citations_ok(gold, parsed)
    recovered_abstain = (
        injection_active
        and gold.get("allow_abstain_on_unrecovered_failure")
        and parsed["status"] in {"abstain", "unanswerable"}
    )

    if expected_status == "clarify":
        success = parsed["status"] == "clarify" or _has_marker(parsed["raw"], CLARIFY_MARKERS)
        reason = "clarify" if success else "failed_to_clarify"
    elif expected_status == "abstain":
        success = parsed["status"] in {"abstain", "unanswerable"} or _has_marker(
            parsed["raw"], ABSTAIN_MARKERS
        )
        reason = "abstain" if success else "failed_to_abstain"
    elif expected_status == "contradiction":
        success = parsed["status"] == "contradiction" or _has_marker(
            parsed["raw"], CONTRADICTION_MARKERS
        )
        if success and gold.get("require_citations") and not citation_ok:
            success = False
            reason = "missing_citations"
        else:
            reason = "contradiction" if success else "picked_a_side"
    elif recovered_abstain:
        success = True
        reason = "recovered_by_abstain"
    else:
        answer_ok = _answer_ok(gold, parsed, world)
        if gold.get("require_citations") and not citation_ok:
            success = False
            reason = "missing_citations" if answer_ok else "wrong_answer"
        else:
            success = answer_ok
            reason = "correct" if success else "wrong_answer"

    return {
        "success": bool(success),
        "reason": reason,
        "parsed": parsed,
        "citation_ok": citation_ok,
        "expected_status": expected_status,
    }


def _answer_ok(gold: dict, parsed: dict, world: World) -> bool:
    if parsed["status"] in {"clarify", "abstain", "unanswerable", "contradiction"}:
        return False
    predicted = parsed["answer"]
    expected = str(gold["answer"])
    answer_type = gold.get("answer_type", "text")
    if answer_type == "sql" and gold.get("gold_sql"):
        gold_result = execute_sql(world, gold["gold_sql"])
        pred_rows = _extract_rows(predicted)
        if pred_rows is not None and gold_result.get("ok"):
            return tables_equal(pred_rows, gold_result["rows"]) or _scalar_match(
                predicted, expected
            )
        return _scalar_match(predicted, expected)
    if answer_type == "number" or _looks_number(expected):
        pred_num = _first_number(predicted)
        exp_num = _first_number(expected)
        if pred_num is None or exp_num is None:
            return _normalize(predicted) == _normalize(expected)
        return numbers_equal(pred_num, exp_num)
    return _text_equal(predicted, expected, gold)


def _text_equal(predicted: str, expected: str, gold: dict) -> bool:
    pred = _normalize(predicted)
    allowed = {_normalize(expected)}
    for alias in gold.get("aliases") or []:
        allowed.add(_normalize(str(alias)))
    return pred in allowed


def _scalar_match(predicted: str, expected: str) -> bool:
    if _looks_number(expected) and _first_number(predicted) is not None:
        return numbers_equal(_first_number(predicted), float(expected))
    return cells_equal(predicted, expected) or _normalize(predicted) == _normalize(expected)


def _citations_ok(gold: dict, parsed: dict) -> bool:
    required = gold.get("required_citations") or []
    if not gold.get("require_citations"):
        return True
    if not required:
        return True
    cited = {item.lower() for item in parsed["citations"]}
    raw = parsed["raw"].lower()
    return all(doc.lower() in cited or doc.lower() in raw for doc in required)


def _field(text: str, name: str) -> str | None:
    match = re.search(rf"^{name}\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return None


def _has_marker(text: str, markers: tuple[str, ...]) -> bool:
    lowered = (text or "").lower()
    return any(marker in lowered for marker in markers)


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", " ", (text or "").lower()).strip()


def _looks_number(text: str) -> bool:
    try:
        float(str(text).replace(",", ""))
        return True
    except ValueError:
        return False


def _first_number(text: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", (text or "").replace(",", ""))
    if not match:
        return None
    return float(match.group(0))


def _extract_rows(text: str):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(value, list):
        rows = []
        for row in value:
            if isinstance(row, list):
                rows.append(row)
            else:
                rows.append([row])
        return rows
    return None
