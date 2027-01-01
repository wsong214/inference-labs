"""Greedy generation for base, SFT, and SFT+DPO checkpoints."""

from __future__ import annotations

from pathlib import Path

from .chatml import apply_chatml, prompt_messages_from_pair, render_messages
from .io_utils import read_jsonl, write_jsonl
from .pins import BASE_MODEL, BASE_REVISION, MAX_NEW_TOKENS, SEED


def _prompts_from_eval(data_dir: Path) -> dict[str, list[dict]]:
    ifeval = [{"id": row["key"], "prompt": row["prompt"], "set": "ifeval"} for row in read_jsonl(data_dir / "ifeval.jsonl")]
    gsm = [
        {
            "id": row["id"],
            "prompt": row["question"] + "\nSolve the problem. End with #### and the numeric answer.",
            "set": "gsm8k",
        }
        for row in read_jsonl(data_dir / "gsm8k.jsonl")
    ]
    mmlu = []
    letters = "ABCD"
    for row in read_jsonl(data_dir / "mmlu.jsonl"):
        choices = row["choices"]
        body = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(len(choices)))
        mmlu.append(
            {
                "id": row["id"],
                "prompt": f"{row['question']}\n{body}\nAnswer with the letter A, B, C, or D only.",
                "set": "mmlu",
            }
        )
    pairwise = [
        {"id": row.get("prompt_id") or i, "prompt": row["prompt"], "set": "pairwise"}
        for i, row in enumerate(read_jsonl(data_dir / "pairwise_prompts.jsonl"))
    ]
    return {"ifeval": ifeval, "gsm8k": gsm, "mmlu": mmlu, "pairwise": pairwise}


def _format_prompt(tokenizer, prompt: str) -> str:
    return render_messages(tokenizer, prompt_messages_from_pair(prompt), add_generation_prompt=True)


def generate_vllm(
    data_dir: Path,
    output_path: Path,
    model_dir: str | Path,
    checkpoint_name: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    revision: str | None = BASE_REVISION,
    examples_per_set: int = 0,
) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_dir, revision=revision)
    apply_chatml(tokenizer)
    llm_kwargs = dict(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=MAX_NEW_TOKENS + 1024,
        gpu_memory_utilization=0.90,
        seed=SEED,
    )
    if revision and str(model_dir) == BASE_MODEL:
        llm_kwargs["revision"] = revision
    llm = LLM(**llm_kwargs)
    stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")]
    sampling = SamplingParams(
        temperature=0.0, max_tokens=max_new_tokens, seed=SEED, ignore_eos=True, stop_token_ids=stop_ids,
    )

    rows = []
    grouped = _prompts_from_eval(data_dir)
    for set_name, items in grouped.items():
        if examples_per_set:
            items = items[:examples_per_set]
        prompts = [_format_prompt(tokenizer, item["prompt"]) for item in items]
        outputs = llm.generate(prompts, sampling)
        for item, output in zip(items, outputs):
            text = output.outputs[0].text
            token_ids = output.outputs[0].token_ids
            rows.append(
                {
                    "checkpoint": checkpoint_name,
                    "set": set_name,
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "response": text,
                    "n_tokens": len(token_ids),
                }
            )
    write_jsonl(output_path, rows)
    # Drop the engine so the container can exit cleanly.
    del llm
    return {"checkpoint": checkpoint_name, "n": len(rows), "path": str(output_path)}


def generate_hf(
    data_dir: Path,
    output_path: Path,
    model_dir: str | Path,
    checkpoint_name: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    revision: str | None = BASE_REVISION,
) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, revision=revision)
    apply_chatml(tokenizer)
    load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if revision and str(model_dir) == BASE_MODEL:
        load_kwargs["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kwargs)
    model.eval()
    rows = []
    grouped = _prompts_from_eval(data_dir)
    for set_name, items in grouped.items():
        for item in items:
            prompt = _format_prompt(tokenizer, item["prompt"])
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen = out[0][inputs["input_ids"].shape[-1] :]
            rows.append(
                {
                    "checkpoint": checkpoint_name,
                    "set": set_name,
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "response": tokenizer.decode(gen, skip_special_tokens=True),
                    "n_tokens": int(gen.shape[0]),
                }
            )
    write_jsonl(output_path, rows)
    return {"checkpoint": checkpoint_name, "n": len(rows), "path": str(output_path)}
