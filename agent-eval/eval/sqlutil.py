"""Canonicalize SQL result tables for grading."""

from __future__ import annotations

from eval.config import NUMERIC_ABS_TOL, NUMERIC_REL_TOL


def canonical_table(columns, rows) -> list[tuple]:
    canon_rows = []
    for row in rows:
        canon_rows.append(tuple(_canon_cell(cell) for cell in row))
    canon_rows.sort()
    return canon_rows


def tables_equal(left_rows, right_rows) -> bool:
    if len(left_rows) != len(right_rows):
        return False
    for left, right in zip(sorted(left_rows), sorted(right_rows)):
        if len(left) != len(right):
            return False
        for a, b in zip(left, right):
            if not cells_equal(a, b):
                return False
    return True


def cells_equal(a, b) -> bool:
    if _is_number(a) and _is_number(b):
        return numbers_equal(float(a), float(b))
    return str(a).strip().lower() == str(b).strip().lower()


def numbers_equal(a: float, b: float, abs_tol: float = NUMERIC_ABS_TOL, rel_tol: float = NUMERIC_REL_TOL) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def _canon_cell(cell):
    if _is_number(cell):
        return round(float(cell), 6)
    if cell is None:
        return ""
    return str(cell).strip()


def _is_number(value) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return True
    try:
        float(str(value))
        return True
    except (TypeError, ValueError):
        return False
