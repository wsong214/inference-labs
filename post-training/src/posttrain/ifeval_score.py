"""Score IFEval generations with the vendored Google checker."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party"
NLTK_DATA = VENDOR / "nltk_data"


def _prepare_imports() -> None:
    vendor = str(VENDOR)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    import os

    os.environ.setdefault("NLTK_DATA", str(NLTK_DATA))
    import nltk

    nltk.data.path.insert(0, str(NLTK_DATA))


def score_ifeval(prompts: list[dict], responses: dict[str, str]) -> dict:
    """prompts are IFEval rows; responses maps prompt text to model output."""
    _prepare_imports()
    from instruction_following_eval import evaluation_lib

    inputs = []
    for row in prompts:
        inputs.append(
            evaluation_lib.InputExample(
                key=row["key"],
                instruction_id_list=row["instruction_id_list"],
                prompt=row["prompt"],
                kwargs=row["kwargs"],
            )
        )
    strict_outputs = [
        evaluation_lib.test_instruction_following_strict(example, responses) for example in inputs
    ]
    prompt_strict = sum(1 for item in strict_outputs if item.follow_all_instructions) / len(strict_outputs)
    inst_total = sum(len(item.follow_instruction_list) for item in strict_outputs)
    inst_correct = sum(sum(item.follow_instruction_list) for item in strict_outputs)
    return {
        "n": len(strict_outputs),
        "prompt_strict": prompt_strict,
        "instruction_strict": inst_correct / inst_total if inst_total else 0.0,
        "instruction_total": inst_total,
        "per_example": [
            {
                "key": example.key,
                "prompt": output.prompt,
                "follow_all_instructions": output.follow_all_instructions,
                "follow_instruction_list": output.follow_instruction_list,
            }
            for example, output in zip(inputs, strict_outputs)
        ],
    }
