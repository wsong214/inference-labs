"""ChatML helpers for Qwen2.5 base, which has tokens but no chat template."""

from __future__ import annotations

from typing import Iterable

from .pins import CHATML_TEMPLATE, SYSTEM_PROMPT


def apply_chatml(tokenizer):
    if getattr(tokenizer, "_lab3_chatml", False):
        return tokenizer
    tokenizer.chat_template = CHATML_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Chat turns end at <|im_end|>. Keep eos as that token when it exists.
    im_end = "<|im_end|>"
    if im_end in tokenizer.get_vocab():
        tokenizer.eos_token = im_end
    tokenizer.padding_side = "right"
    tokenizer._lab3_chatml = True
    return tokenizer


def ensure_system(messages: list[dict]) -> list[dict]:
    cleaned = []
    for message in messages:
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", ""))
        if role not in {"system", "user", "assistant"}:
            continue
        cleaned.append({"role": role, "content": content})
    if not cleaned:
        return cleaned
    if cleaned[0]["role"] != "system":
        cleaned = [{"role": "system", "content": SYSTEM_PROMPT}] + cleaned
    return cleaned


def render_messages(tokenizer, messages: list[dict], add_generation_prompt: bool = False) -> str:
    if tokenizer is not None:
        apply_chatml(tokenizer)
    parts = []
    for message in ensure_system(messages):
        parts.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def prompt_messages_from_pair(prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def completion_text(messages: Iterable[dict]) -> str:
    texts = [str(m.get("content", "")) for m in messages if m.get("role") == "assistant"]
    if not texts:
        return ""
    return texts[-1]
