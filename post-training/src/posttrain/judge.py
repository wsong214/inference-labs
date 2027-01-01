"""Pairwise judging with a stronger open model. Order is swapped."""

from __future__ import annotations

import re
from pathlib import Path

from .io_utils import read_jsonl, write_json, write_jsonl
from .metrics import length_controlled_win
from .pins import JUDGE_MODEL, JUDGE_REVISION, SEED

WINNER_RE = re.compile(r"\b(A|B|TIE)\b")

JUDGE_TEMPLATE = """You are an impartial judge. Compare two assistant answers to the same user prompt.
Prefer the answer that better follows the user's instructions, is more correct, and is more helpful.
Do not prefer an answer merely because it is longer.
Reply with exactly one token: A, B, or TIE.

User prompt:
{prompt}

Answer A:
{answer_a}

Answer B:
{answer_b}

Verdict:"""


def parse_verdict(text: str) -> str:
    match = WINNER_RE.search((text or "").upper())
    return match.group(1) if match else "TIE"


def summarize_judgements(records: list[dict], n_pairs: int) -> dict:
    """Raw win rate uses every decided judgment. Length-controlled uses only close-length wins."""
    dpo_wins = 0.0
    dpo_lc_wins = 0.0
    decided = 0
    lc_decided = 0
    for row in records:
        winner = row["winner"]
        if winner == "tie":
            continue
        decided += 1
        if winner == "dpo":
            dpo_wins += 1
            winner_len, loser_len = row["dpo_tokens"], row["sft_tokens"]
        else:
            winner_len, loser_len = row["sft_tokens"], row["dpo_tokens"]
        if length_controlled_win(winner_len, loser_len):
            lc_decided += 1
            if winner == "dpo":
                dpo_lc_wins += 1
    return {
        "judge_model": JUDGE_MODEL,
        "judge_revision": JUDGE_REVISION,
        "n_pairs": n_pairs,
        "n_judgements": len(records),
        "dpo_win_rate": (dpo_wins / decided) if decided else None,
        "dpo_length_controlled_win_rate": (dpo_lc_wins / lc_decided) if lc_decided else None,
        "ties": sum(1 for row in records if row["winner"] == "tie"),
        "decided": decided,
        "lc_decided": lc_decided,
    }


def build_pairs(sft_rows: list[dict], dpo_rows: list[dict]) -> list[dict]:
    dpo_by_id = {(row["set"], str(row["id"])): row for row in dpo_rows if row["set"] == "pairwise"}
    pairs = []
    for row in sft_rows:
        if row["set"] != "pairwise":
            continue
        other = dpo_by_id.get((row["set"], str(row["id"])))
        if other is None:
            continue
        pairs.append(
            {
                "id": row["id"],
                "prompt": row["prompt"],
                "sft": row["response"],
                "dpo": other["response"],
                "sft_tokens": row["n_tokens"],
                "dpo_tokens": other["n_tokens"],
            }
        )
    return pairs


def judge_pairs_vllm(pairs: list[dict], output_dir: Path) -> dict:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=JUDGE_MODEL,
        revision=JUDGE_REVISION,
        dtype="bfloat16",
        quantization="awq",
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        seed=SEED,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=8, seed=SEED)
    prompts = []
    meta = []
    for pair in pairs:
        prompts.append(
            JUDGE_TEMPLATE.format(prompt=pair["prompt"], answer_a=pair["sft"], answer_b=pair["dpo"])
        )
        meta.append(("sft_first", pair))
        prompts.append(
            JUDGE_TEMPLATE.format(prompt=pair["prompt"], answer_a=pair["dpo"], answer_b=pair["sft"])
        )
        meta.append(("dpo_first", pair))
    outputs = llm.generate(prompts, sampling)
    records = []
    for (order, pair), output in zip(meta, outputs):
        verdict = parse_verdict(output.outputs[0].text)
        if order == "sft_first":
            if verdict == "A":
                winner = "sft"
            elif verdict == "B":
                winner = "dpo"
            else:
                winner = "tie"
        else:
            if verdict == "A":
                winner = "dpo"
            elif verdict == "B":
                winner = "sft"
            else:
                winner = "tie"
        records.append(
            {
                "id": pair["id"],
                "order": order,
                "raw": output.outputs[0].text,
                "verdict": verdict,
                "winner": winner,
                "sft_tokens": pair["sft_tokens"],
                "dpo_tokens": pair["dpo_tokens"],
            }
        )
    write_jsonl(output_dir / "pairwise_judgements.jsonl", records)
    summary = summarize_judgements(records, n_pairs=len(pairs))
    write_json(output_dir / "pairwise_summary.json", summary)
    del llm
    return summary
