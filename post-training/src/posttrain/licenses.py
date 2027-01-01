"""License filter for the Tulu-3 SFT mixture."""

from __future__ import annotations

from .pins import BLOCKED_SOURCE_SUBSTRINGS

# Dataset card licenses, keyed by a lowercase substring of the `source` field.
SOURCE_LICENSES = {
    "coconot": "ODC-BY-1.0",
    "flan": "Apache-2.0",
    "no_robots": "CC-BY-NC-4.0",
    "no-robots": "CC-BY-NC-4.0",
    "oasst": "Apache-2.0",
    "personas-math": "ODC-BY-1.0",
    "personas_math": "ODC-BY-1.0",
    "math-grade": "ODC-BY-1.0",
    "personas-code": "ODC-BY-1.0",
    "personas-algebra": "ODC-BY-1.0",
    "instruction-following": "ODC-BY-1.0",
    "numinamath": "Apache-2.0",
    "wildguard": "Apache-2.0",
    "wildjailbreak": "ODC-BY-1.0",
    "hard-coded": "CC-BY-4.0",
    "hardcoded": "CC-BY-4.0",
    "aya": "Apache-2.0",
    "wildchat": "ODC-BY-1.0",
    "table-gpt": "MIT",
    "tablegpt": "MIT",
    "sciriff": "ODC-BY-1.0",
    "evol-codealpaca": "Apache-2.0",
    "codealpaca": "Apache-2.0",
    "personahub": "ODC-BY-1.0",
    "hard_coded": "CC-BY-4.0",
    "table_gpt": "MIT",
    "open_math": "CC-BY-4.0",
    "openmath": "CC-BY-4.0",
}

NONCOMMERCIAL_MARKERS = ("nc", "noncommercial", "non-commercial", "cc-by-nc")


def normalize_source(source: str) -> str:
    return (source or "").strip().lower()


def license_for_source(source: str) -> str:
    key = normalize_source(source)
    for needle, license_name in SOURCE_LICENSES.items():
        if needle in key:
            return license_name
    return "unknown"


def is_blocked_source(source: str) -> bool:
    key = normalize_source(source)
    if any(marker in key for marker in BLOCKED_SOURCE_SUBSTRINGS):
        return True
    license_name = license_for_source(source).lower()
    if license_name == "unknown":
        # Drop sources whose card has not been checked.
        return True
    return any(marker in license_name for marker in NONCOMMERCIAL_MARKERS)
