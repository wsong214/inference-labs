"""Build the pinned SFT, DPO, and eval slices on CPU."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from .chatml import apply_chatml, completion_text, ensure_system, prompt_messages_from_pair, render_messages
from .contamination import build_eval_ngrams, is_contaminated
from .io_utils import write_json, write_jsonl
from .licenses import is_blocked_source, license_for_source
from .pins import (
    BASE_MODEL,
    BASE_REVISION,
    DPO_DATASET,
    DPO_PAIRS,
    DPO_REVISION,
    GSM8K_CONFIG,
    GSM8K_DATASET,
    GSM8K_N,
    GSM8K_REVISION,
    IFEVAL_DATASET,
    IFEVAL_REVISION,
    MAX_LENGTH,
    MAX_PROMPT_LENGTH,
    MMLU_CONFIG,
    MMLU_DATASET,
    MMLU_PER_SUBJECT,
    MMLU_REVISION,
    PAIRWISE_N,
    SEED,
    SFT_DATASET,
    SFT_EXAMPLES,
    SFT_REVISION,
)


def _token_len(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _load_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, trust_remote_code=False)
    return apply_chatml(tokenizer)


def _sft_text(row: dict) -> str:
    parts = []
    for message in row.get("messages") or []:
        parts.append(str(message.get("content", "")))
    return "\n".join(parts)


def _render_sft(tokenizer, messages: list[dict]) -> tuple[str | None, str | None, str]:
    messages = ensure_system(messages)
    if not any(m["role"] == "assistant" for m in messages):
        return None, None, "no_assistant"
    if not any(m["role"] == "user" for m in messages):
        return None, None, "no_user"
    full = render_messages(tokenizer, messages, add_generation_prompt=False)
    last_assistant = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
    prompt = render_messages(tokenizer, messages[:last_assistant], add_generation_prompt=True)
    return full, prompt, "ok"


def _batch_lens(tokenizer, texts: list[str]) -> list[int]:
    if not texts:
        return []
    encoded = tokenizer(texts, add_special_tokens=False, padding=False)["input_ids"]
    return [len(ids) for ids in encoded]


def _stratified_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    rng = random.Random(seed)
    for source in by_source:
        rng.shuffle(by_source[source])
    total = sum(len(v) for v in by_source.values())
    if total == 0:
        return []
    raw = {source: n * len(items) / total for source, items in by_source.items()}
    alloc = {source: min(len(by_source[source]), int(raw[source])) for source in by_source}
    remaining = n - sum(alloc.values())
    remainders = sorted(by_source, key=lambda s: (raw[s] - alloc[s], len(by_source[s])), reverse=True)
    for source in remainders:
        if remaining <= 0:
            break
        if alloc[source] < len(by_source[source]):
            alloc[source] += 1
            remaining -= 1
    picked = []
    for source, count in alloc.items():
        picked.extend(by_source[source][:count])
    rng.shuffle(picked)
    return picked[:n]


def load_eval_prompt_texts() -> dict[str, list[str]]:
    from datasets import load_dataset

    ifeval = load_dataset(IFEVAL_DATASET, split="train", revision=IFEVAL_REVISION)
    gsm = load_dataset(GSM8K_DATASET, GSM8K_CONFIG, split="test", revision=GSM8K_REVISION)
    mmlu = load_dataset(MMLU_DATASET, MMLU_CONFIG, split="test", revision=MMLU_REVISION)
    return {
        "ifeval": [row["prompt"] for row in ifeval],
        "gsm8k": [row["question"] for row in gsm],
        "mmlu": [row["question"] for row in mmlu],
    }


def prepare_eval_sets(out_dir: Path) -> dict:
    from datasets import load_dataset

    rng = random.Random(SEED)
    ifeval = load_dataset(IFEVAL_DATASET, split="train", revision=IFEVAL_REVISION)
    ifeval_rows = [dict(row) for row in ifeval]
    write_jsonl(out_dir / "ifeval.jsonl", ifeval_rows)

    gsm = load_dataset(GSM8K_DATASET, GSM8K_CONFIG, split="test", revision=GSM8K_REVISION)
    gsm_idx = list(range(len(gsm)))
    rng.shuffle(gsm_idx)
    gsm_rows = []
    for i in gsm_idx[:GSM8K_N]:
        row = gsm[i]
        gsm_rows.append({"id": i, "question": row["question"], "answer": row["answer"]})
    write_jsonl(out_dir / "gsm8k.jsonl", gsm_rows)

    mmlu = load_dataset(MMLU_DATASET, MMLU_CONFIG, split="test", revision=MMLU_REVISION)
    by_subject: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(mmlu):
        by_subject[row["subject"]].append(i)
    mmlu_rows = []
    for subject in sorted(by_subject):
        ids = by_subject[subject][:]
        rng.shuffle(ids)
        for i in ids[:MMLU_PER_SUBJECT]:
            row = mmlu[i]
            mmlu_rows.append(
                {
                    "id": i,
                    "subject": subject,
                    "question": row["question"],
                    "choices": row["choices"],
                    "answer": int(row["answer"]),
                }
            )
    write_jsonl(out_dir / "mmlu.jsonl", mmlu_rows)
    return {
        "ifeval": len(ifeval_rows),
        "gsm8k": len(gsm_rows),
        "mmlu": len(mmlu_rows),
        "mmlu_subjects": len(by_subject),
    }


def prepare_sft(out_dir: Path, n_examples: int = SFT_EXAMPLES) -> dict:
    from datasets import load_dataset

    tokenizer = _load_tokenizer()
    eval_texts = load_eval_prompt_texts()
    eval_grams = build_eval_ngrams(eval_texts["ifeval"] + eval_texts["gsm8k"] + eval_texts["mmlu"])

    dataset = load_dataset(SFT_DATASET, split="train", revision=SFT_REVISION)
    kept = []
    drop = Counter()
    source_seen = Counter()
    source_kept = Counter()
    lengths = []
    contaminated = 0

    batch_rows = []

    def flush_batch() -> None:
        nonlocal contaminated
        if not batch_rows:
            return
        full_lens = _batch_lens(tokenizer, [item["full"] for item in batch_rows])
        prompt_lens = _batch_lens(tokenizer, [item["prompt"] for item in batch_rows])
        for item, n_full, n_prompt in zip(batch_rows, full_lens, prompt_lens):
            if n_prompt >= MAX_LENGTH - 16:
                drop["prompt_fills_window"] += 1
                continue
            if n_full > MAX_LENGTH:
                drop["over_max_length"] += 1
                continue
            kept.append(
                {
                    "id": item["id"],
                    "source": item["source"],
                    "license": item["license"],
                    "messages": item["messages"],
                    "n_tokens": n_full,
                }
            )
            source_kept[item["source"]] += 1
            lengths.append(n_full)
        batch_rows.clear()

    for i, row in enumerate(dataset):
        if i and i % 50000 == 0:
            flush_batch()
            print(f"SFT scan {i}/{len(dataset)} kept={len(kept)}", flush=True)
        source = str(row.get("source") or "unknown")
        source_seen[source] += 1
        if is_blocked_source(source):
            drop["license"] += 1
            continue
        messages = ensure_system(list(row.get("messages") or []))
        text = _sft_text({"messages": messages})
        if len(text) > 12000:
            drop["char_prefilter"] += 1
            continue
        if is_contaminated(text, eval_grams):
            drop["contamination_8gram"] += 1
            contaminated += 1
            continue
        full, prompt, reason = _render_sft(tokenizer, messages)
        if full is None:
            drop[reason] += 1
            continue
        batch_rows.append(
            {
                "id": row.get("id"),
                "source": source,
                "license": license_for_source(source),
                "messages": messages,
                "full": full,
                "prompt": prompt,
            }
        )
        if len(batch_rows) >= 256:
            flush_batch()
    flush_batch()

    sampled = _stratified_sample(kept, n_examples, SEED)
    write_jsonl(out_dir / "sft_train.jsonl", sampled)

    packed = 0
    pack_fill = 0
    for row in sampled:
        if pack_fill + row["n_tokens"] > MAX_LENGTH:
            packed += MAX_LENGTH
            pack_fill = row["n_tokens"]
        else:
            pack_fill += row["n_tokens"]
    packed += pack_fill

    hist = Counter((row["n_tokens"] // 64) * 64 for row in sampled)
    report = {
        "dataset": SFT_DATASET,
        "revision": SFT_REVISION,
        "requested": n_examples,
        "kept_pool": len(kept),
        "sampled": len(sampled),
        "drop": dict(drop),
        "source_seen": dict(source_seen),
        "source_kept_pool": dict(source_kept),
        "source_sampled": dict(Counter(row["source"] for row in sampled)),
        "token_mean": (sum(row["n_tokens"] for row in sampled) / len(sampled)) if sampled else 0.0,
        "token_hist_64": {str(k): hist[k] for k in sorted(hist)},
        "packed_tokens": packed,
        "max_length": MAX_LENGTH,
        "seed": SEED,
        "contaminated_dropped": contaminated,
        "eval_8grams": len(eval_grams),
    }
    write_json(out_dir / "sft_prep.json", report)
    return report


def _pair_texts(tokenizer, prompt: str, completion: str) -> tuple[str, str]:
    prompt_text = render_messages(tokenizer, prompt_messages_from_pair(prompt), add_generation_prompt=True)
    full_messages = prompt_messages_from_pair(prompt) + [{"role": "assistant", "content": completion}]
    full_text = render_messages(tokenizer, full_messages, add_generation_prompt=False)
    return prompt_text, full_text


def dpo_pair_fits(n_prompt: int, n_chosen_completion: int, n_rejected_completion: int) -> bool:
    """Keep a pair only when the trainer can see the full prompt and both completions."""
    if n_prompt > MAX_PROMPT_LENGTH:
        return False
    if n_prompt + n_chosen_completion > MAX_LENGTH:
        return False
    if n_prompt + n_rejected_completion > MAX_LENGTH:
        return False
    return True


def prepare_dpo(out_dir: Path, n_pairs: int = DPO_PAIRS) -> dict:
    from datasets import load_dataset

    tokenizer = _load_tokenizer()
    train = load_dataset(DPO_DATASET, split="train_prefs", revision=DPO_REVISION)
    test = load_dataset(DPO_DATASET, split="test_prefs", revision=DPO_REVISION)

    kept = []
    drop = Counter()
    pending = []

    def flush_dpo() -> None:
        if not pending:
            return
        prompt_lens = _batch_lens(tokenizer, [item["prompt_text"] for item in pending])
        chosen_full_lens = _batch_lens(tokenizer, [item["chosen_text"] for item in pending])
        rejected_full_lens = _batch_lens(tokenizer, [item["rejected_text"] for item in pending])
        chosen_comp_lens = _batch_lens(
            tokenizer, [item["chosen"] + (tokenizer.eos_token or "") for item in pending]
        )
        rejected_comp_lens = _batch_lens(
            tokenizer, [item["rejected"] + (tokenizer.eos_token or "") for item in pending]
        )
        for item, n_prompt, n_chosen, n_rejected, n_chosen_comp, n_rejected_comp in zip(
            pending, prompt_lens, chosen_full_lens, rejected_full_lens, chosen_comp_lens, rejected_comp_lens
        ):
            if n_prompt > MAX_PROMPT_LENGTH:
                drop["prompt_length"] += 1
                drop["length"] += 1
                continue
            if not dpo_pair_fits(n_prompt, n_chosen_comp, n_rejected_comp):
                drop["pair_length"] += 1
                drop["length"] += 1
                continue
            kept.append(
                {
                    "prompt_id": item["prompt_id"],
                    "prompt": item["prompt"],
                    "chosen": item["chosen"],
                    "rejected": item["rejected"],
                    "score_chosen": item["score_chosen"],
                    "score_rejected": item["score_rejected"],
                    "source": item["source"],
                    "n_prompt": n_prompt,
                    "n_chosen": n_chosen,
                    "n_rejected": n_rejected,
                    "n_chosen_completion": n_chosen_comp,
                    "n_rejected_completion": n_rejected_comp,
                }
            )
        pending.clear()

    for i, row in enumerate(train):
        if i and i % 10000 == 0:
            flush_dpo()
            print(f"DPO scan {i}/{len(train)} kept={len(kept)}", flush=True)
        score_c = float(row.get("score_chosen") or 0.0)
        score_r = float(row.get("score_rejected") or 0.0)
        if score_c == score_r:
            drop["score_tie"] += 1
            continue
        prompt = str(row.get("prompt") or "")
        chosen = completion_text(row.get("chosen") or [])
        rejected = completion_text(row.get("rejected") or [])
        if not prompt or not chosen or not rejected or chosen == rejected:
            drop["empty_or_identical"] += 1
            continue
        prompt_text, chosen_text = _pair_texts(tokenizer, prompt, chosen)
        _, rejected_text = _pair_texts(tokenizer, prompt, rejected)
        pending.append(
            {
                "prompt_id": row.get("prompt_id"),
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "score_chosen": score_c,
                "score_rejected": score_r,
                "source": row.get("source"),
                "prompt_text": prompt_text,
                "chosen_text": chosen_text,
                "rejected_text": rejected_text,
            }
        )
        if len(pending) >= 256:
            flush_dpo()
    flush_dpo()

    rng = random.Random(SEED)
    rng.shuffle(kept)
    sampled = kept[:n_pairs]
    write_jsonl(out_dir / "dpo_train.jsonl", sampled)

    pairwise = []
    test_rows = list(test)
    rng.shuffle(test_rows)
    for row in test_rows:
        prompt = str(row.get("prompt") or "")
        if not prompt:
            continue
        prompt_text = render_messages(tokenizer, prompt_messages_from_pair(prompt), add_generation_prompt=True)
        if _token_len(tokenizer, prompt_text) > MAX_PROMPT_LENGTH:
            continue
        pairwise.append({"prompt_id": row.get("prompt_id"), "prompt": prompt})
        if len(pairwise) >= PAIRWISE_N:
            break
    write_jsonl(out_dir / "pairwise_prompts.jsonl", pairwise)

    report = {
        "dataset": DPO_DATASET,
        "revision": DPO_REVISION,
        "requested": n_pairs,
        "kept_pool": len(kept),
        "sampled": len(sampled),
        "drop": dict(drop),
        "pairwise": len(pairwise),
        "max_length": MAX_LENGTH,
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "seed": SEED,
        "mean_prompt_tokens": (sum(r["n_prompt"] for r in sampled) / len(sampled)) if sampled else 0.0,
        "mean_chosen_tokens": (sum(r["n_chosen"] for r in sampled) / len(sampled)) if sampled else 0.0,
        "mean_rejected_tokens": (sum(r["n_rejected"] for r in sampled) / len(sampled)) if sampled else 0.0,
    }
    write_json(out_dir / "dpo_prep.json", report)
    return report


def prepare_all(out_dir: Path, sft_n: int = SFT_EXAMPLES, dpo_n: int = DPO_PAIRS) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_report = prepare_eval_sets(out_dir)
    sft_report = prepare_sft(out_dir, n_examples=sft_n)
    dpo_report = prepare_dpo(out_dir, n_pairs=dpo_n)
    summary = {"eval": eval_report, "sft": sft_report, "dpo": dpo_report}
    write_json(out_dir / "prep_summary.json", summary)
    return summary
