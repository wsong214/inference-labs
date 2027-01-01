"""LoRA SFT and DPO training."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .chatml import apply_chatml
from .io_utils import read_jsonl, write_json
from .pins import (
    BASE_MODEL,
    BASE_REVISION,
    DPO_BETA,
    DPO_EFFECTIVE_BATCH,
    DPO_EPOCHS,
    DPO_LR,
    DPO_MICROBATCH,
    DPO_WARMUP_RATIO,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGETS,
    MAX_LENGTH,
    SEED,
    SFT_EFFECTIVE_BATCH,
    SFT_EPOCHS,
    SFT_LR,
    SFT_MICROBATCH,
    SFT_WARMUP_RATIO,
)


def _lora_config():
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=list(LORA_TARGETS),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def _load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    apply_chatml(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    return model, tokenizer


def _warmup_steps(n_examples: int, effective_batch: int, epochs: float, ratio: float) -> int:
    steps = max(1, int((n_examples / effective_batch) * epochs))
    return max(1, int(round(steps * ratio)))


def _sft_dataset(path: Path):
    from datasets import Dataset

    rows = read_jsonl(path)
    return Dataset.from_list([{"messages": row["messages"]} for row in rows])


def _dpo_dataset(path: Path, tokenizer):
    from datasets import Dataset

    from .chatml import prompt_messages_from_pair, render_messages

    rows = []
    for row in read_jsonl(path):
        prompt = render_messages(tokenizer, prompt_messages_from_pair(row["prompt"]), add_generation_prompt=True)
        chosen = row["chosen"] + tokenizer.eos_token
        rejected = row["rejected"] + tokenizer.eos_token
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return Dataset.from_list(rows)


def _config_kwargs(cls, **wanted):
    fields = getattr(cls, "__dataclass_fields__", {})
    return {key: value for key, value in wanted.items() if key in fields}


def train_sft(
    data_path: Path,
    output_dir: Path,
    max_steps: int | None = None,
    resume_adapter: Path | None = None,
) -> dict:
    import torch
    from trl import SFTConfig, SFTTrainer

    output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = _load_base()
    dataset = _sft_dataset(data_path)
    grad_accum = max(1, SFT_EFFECTIVE_BATCH // SFT_MICROBATCH)
    warmup = _warmup_steps(len(dataset), SFT_EFFECTIVE_BATCH, SFT_EPOCHS, SFT_WARMUP_RATIO)
    args = SFTConfig(
        **_config_kwargs(
            SFTConfig,
            output_dir=str(output_dir / "trainer"),
            per_device_train_batch_size=SFT_MICROBATCH,
            gradient_accumulation_steps=grad_accum,
            learning_rate=SFT_LR,
            num_train_epochs=SFT_EPOCHS,
            max_steps=max_steps if max_steps is not None else -1,
            warmup_steps=warmup,
            warmup_ratio=SFT_WARMUP_RATIO,
            lr_scheduler_type="cosine",
            logging_steps=5,
            save_strategy="no",
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            max_length=MAX_LENGTH,
            max_seq_length=MAX_LENGTH,
            # SDPA cannot isolate attention between TRL's packed examples.
            packing=False,
            assistant_only_loss=True,
            report_to="none",
            seed=SEED,
            eos_token=tokenizer.eos_token,
            remove_unused_columns=False,
        )
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=None if resume_adapter else _lora_config(),
    )
    # Inspect real collated labels before allocating time to training.
    batch = next(iter(trainer.get_train_dataloader()))
    labels = batch["labels"]
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    supervised_ends = int((labels == end_id).sum().item())
    if supervised_ends == 0:
        raise RuntimeError("The inspected SFT batch has no supervised assistant end tokens")
    write_json(output_dir / "batch_diagnostic.json", {
        "supervised_end_tokens": supervised_ends,
        "batch_shape": list(labels.shape),
        "packing": False,
        "end_token_id": end_id,
    })
    if resume_adapter:
        from peft import PeftModel

        trainer.model = PeftModel.from_pretrained(trainer.model, str(resume_adapter), is_trainable=True)

    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    result = trainer.train()
    elapsed = time.time() - started
    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    tokens = 0
    if hasattr(trainer.state, "num_input_tokens_seen") and trainer.state.num_input_tokens_seen:
        tokens = int(trainer.state.num_input_tokens_seen)
    tok_per_sec = tokens / elapsed if elapsed > 0 and tokens else None
    metrics = {
        "stage": "sft",
        "examples": len(dataset),
        "max_steps": max_steps,
        "elapsed_sec": elapsed,
        "train_loss": float(result.training_loss) if result.training_loss is not None else None,
        "tokens_seen": tokens or None,
        "tok_per_sec": tok_per_sec,
        "peak_mem_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "log_history": trainer.state.log_history,
        "adapter_dir": str(adapter_dir),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    write_json(output_dir / "sft_metrics.json", metrics)
    return metrics


def merge_adapter(adapter_dir: Path, output_dir: Path, base_dir: str | Path | None = None) -> Path:
    """Merge a LoRA adapter into frozen weights for eval or the next stage."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    source = str(base_dir) if base_dir is not None else BASE_MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=None if base_dir else BASE_REVISION)
    apply_chatml(tokenizer)
    load_kwargs = {"torch_dtype": torch.bfloat16}
    if base_dir is None:
        load_kwargs["revision"] = BASE_REVISION
    model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def train_dpo(
    data_path: Path,
    sft_model_dir: Path,
    output_dir: Path,
    max_steps: int | None = None,
) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(sft_model_dir)
    apply_chatml(tokenizer)
    # Reference is the merged SFT model. A new LoRA is trained on top of it.
    model = AutoModelForCausalLM.from_pretrained(
        sft_model_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    dataset = _dpo_dataset(data_path, tokenizer)
    grad_accum = max(1, DPO_EFFECTIVE_BATCH // DPO_MICROBATCH)
    warmup = _warmup_steps(len(dataset), DPO_EFFECTIVE_BATCH, DPO_EPOCHS, DPO_WARMUP_RATIO)
    args = DPOConfig(
        **_config_kwargs(
            DPOConfig,
            output_dir=str(output_dir / "trainer"),
            per_device_train_batch_size=DPO_MICROBATCH,
            gradient_accumulation_steps=grad_accum,
            learning_rate=DPO_LR,
            num_train_epochs=DPO_EPOCHS,
            max_steps=max_steps if max_steps is not None else -1,
            warmup_steps=warmup,
            warmup_ratio=DPO_WARMUP_RATIO,
            lr_scheduler_type="cosine",
            logging_steps=5,
            save_strategy="no",
            bf16=True,
            gradient_checkpointing=True,
            # Non-reentrant checkpointing died on A100 DPO at step 14/125:
            # SavedTensorHooks.cpp INTERNAL ASSERT while closing
            # _checkpoint_without_reentrant_generator. Reentrant checkpointing
            # avoids that generator cleanup path.
            gradient_checkpointing_kwargs={"use_reentrant": True},
            max_length=MAX_LENGTH,
            max_prompt_length=512,
            beta=DPO_BETA,
            precompute_ref_log_probs=True,
            precompute_ref_batch_size=1,
            report_to="none",
            seed=SEED,
            remove_unused_columns=False,
        )
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=_lora_config(),
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    result = trainer.train()
    elapsed = time.time() - started
    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    metrics = {
        "stage": "dpo",
        "pairs": len(dataset),
        "max_steps": max_steps,
        "elapsed_sec": elapsed,
        "train_loss": float(result.training_loss) if result.training_loss is not None else None,
        "learning_rate": DPO_LR,
        "beta": DPO_BETA,
        "peak_mem_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "log_history": trainer.state.log_history,
        "adapter_dir": str(adapter_dir),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "sft_model_dir": str(sft_model_dir),
    }
    write_json(output_dir / "dpo_metrics.json", metrics)
    # Keep a small loss curve extract for the report.
    losses = [row for row in trainer.state.log_history if "loss" in row]
    (output_dir / "dpo_loss.json").write_text(json.dumps(losses, indent=2) + "\n")
    return metrics


def reload_adapter(adapter_dir: Path, base_dir: str | Path | None = None) -> dict:
    """Smoke check: load the saved adapter onto the base or merged SFT weights."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if base_dir is None:
        model, tokenizer = _load_base()
        loaded_from = BASE_MODEL
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_dir)
        apply_chatml(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(
            base_dir,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        loaded_from = str(base_dir)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say hello in one short sentence."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        model = model.cuda()
        inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
    return {
        "reloaded": True,
        "sample": text,
        "adapter_dir": str(adapter_dir),
        "base_dir": loaded_from,
    }
