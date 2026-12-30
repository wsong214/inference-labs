"""Score saved generations. No GPU required."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .ifeval_score import score_ifeval
from .io_utils import read_jsonl, write_json
from .metrics import (
    binomial_half_width,
    extract_mmlu_choice,
    extract_gsm8k_strict,
    gsm8k_correct,
    mean,
    mmlu_correct,
    paired_delta,
    refusal_rate,
    trigram_repeat_rate,
)


def _by_checkpoint(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["checkpoint"]].append(row)
    return grouped


def score_checkpoint(data_dir: Path, generations: list[dict]) -> dict:
    ifeval_gold = read_jsonl(data_dir / "ifeval.jsonl")
    gsm_gold = {row["id"]: row for row in read_jsonl(data_dir / "gsm8k.jsonl")}
    mmlu_gold = {row["id"]: row for row in read_jsonl(data_dir / "mmlu.jsonl")}
    letters = "ABCD"

    ifeval_resp = {row["prompt"]: row["response"] for row in generations if row["set"] == "ifeval"}
    ifeval = score_ifeval(ifeval_gold, ifeval_resp)

    gsm_flags = []
    gsm_flexible_flags = []
    gsm_parse_failures = 0
    for row in generations:
        if row["set"] != "gsm8k":
            continue
        gold = gsm_gold[row["id"]]["answer"]
        gsm_flags.append(gsm8k_correct(row["response"], gold, flexible=False))
        gsm_flexible_flags.append(gsm8k_correct(row["response"], gold, flexible=True))
        if extract_gsm8k_strict(row["response"]) is None:
            gsm_parse_failures += 1

    mmlu_flags = []
    for row in generations:
        if row["set"] != "mmlu":
            continue
        gold_letter = letters[int(mmlu_gold[row["id"]]["answer"])]
        mmlu_flags.append(mmlu_correct(row["response"], gold_letter))

    texts = [row["response"] for row in generations if row["set"] in {"ifeval", "gsm8k", "mmlu", "pairwise"}]
    token_counts = [row["n_tokens"] for row in generations]
    return {
        "ifeval_prompt_strict": ifeval["prompt_strict"],
        "ifeval_instruction_strict": ifeval["instruction_strict"],
        "ifeval_n": ifeval["n"],
        "ifeval_flags": [item["follow_all_instructions"] for item in ifeval["per_example"]],
        "gsm8k_acc": mean([float(x) for x in gsm_flags]),
        "gsm8k_strict_acc": mean([float(x) for x in gsm_flags]),
        "gsm8k_flexible_acc": mean([float(x) for x in gsm_flexible_flags]),
        "gsm8k_n": len(gsm_flags),
        "gsm8k_half_width": binomial_half_width(mean([float(x) for x in gsm_flags]), len(gsm_flags)),
        "gsm8k_flexible_half_width": binomial_half_width(
            mean([float(x) for x in gsm_flexible_flags]), len(gsm_flexible_flags)
        ),
        "gsm8k_parse_failures": gsm_parse_failures,
        "gsm8k_flags": gsm_flags,
        "gsm8k_flexible_flags": gsm_flexible_flags,
        "mmlu_acc": mean([float(x) for x in mmlu_flags]),
        "mmlu_n": len(mmlu_flags),
        "mmlu_half_width": binomial_half_width(mean([float(x) for x in mmlu_flags]), len(mmlu_flags)),
        "mmlu_flags": mmlu_flags,
        "mean_output_tokens": mean([float(x) for x in token_counts]),
        "refusal_rate": refusal_rate(texts),
        "trigram_repeat": mean([trigram_repeat_rate(text) for text in texts]),
        "mmlu_unparsed": sum(
            1
            for row in generations
            if row["set"] == "mmlu" and extract_mmlu_choice(row["response"]) is None
        ),
    }


def score_all(data_dir: Path, generation_paths: dict[str, Path], output_path: Path) -> dict:
    scored = {}
    for name, path in generation_paths.items():
        scored[name] = score_checkpoint(data_dir, read_jsonl(path))
    comparisons = {}
    if "sft" in scored and "dpo" in scored:
        comparisons["sft_vs_dpo_ifeval"] = paired_delta(scored["sft"]["ifeval_flags"], scored["dpo"]["ifeval_flags"])
        comparisons["sft_vs_dpo_gsm8k"] = paired_delta(scored["sft"]["gsm8k_flags"], scored["dpo"]["gsm8k_flags"])
        comparisons["sft_vs_dpo_gsm8k_flexible"] = paired_delta(
            scored["sft"]["gsm8k_flexible_flags"], scored["dpo"]["gsm8k_flexible_flags"]
        )
        comparisons["sft_vs_dpo_mmlu"] = paired_delta(scored["sft"]["mmlu_flags"], scored["dpo"]["mmlu_flags"])
    if "base" in scored and "sft" in scored:
        comparisons["base_vs_sft_ifeval"] = paired_delta(scored["base"]["ifeval_flags"], scored["sft"]["ifeval_flags"])
        comparisons["base_vs_sft_gsm8k"] = paired_delta(scored["base"]["gsm8k_flags"], scored["sft"]["gsm8k_flags"])
        comparisons["base_vs_sft_gsm8k_flexible"] = paired_delta(
            scored["base"]["gsm8k_flexible_flags"], scored["sft"]["gsm8k_flexible_flags"]
        )
        comparisons["base_vs_sft_mmlu"] = paired_delta(scored["base"]["mmlu_flags"], scored["sft"]["mmlu_flags"])
    payload = {"checkpoints": scored, "comparisons": comparisons, "seed_note": "Training used one seed (42). A 1-point DPO gap is not a real effect."}
    # Flags are bulky; keep them in the JSON for paired tests, the README table uses the scalars.
    write_json(output_path, payload)
    return payload
