"""Calibration, eval, and on-policy data for the quantization experiment."""

from __future__ import annotations

import hashlib
import inspect
import json
import random
import re
from pathlib import Path
from typing import Callable

from .config import ExperimentConfig
from .types import Dataset, Example

Loader = Callable[[str, str, str], list[dict]]

MATH_REPO = "openai/gsm8k"
MATH_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MATH_TRAIN = "main/train-00000-of-00001.parquet"
MATH_TEST = "main/test-00000-of-00001.parquet"

CHAT_REPO = "HuggingFaceH4/no_robots"
CHAT_REVISION = "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b"
CHAT_TRAIN = "data/train_sft-00000-of-00001.parquet"
CHAT_TEST = "data/test_sft-00000-of-00001.parquet"

PROMPT_TEMPLATE = "<|user|>\n{prompt}\n<|assistant|>\n"
_CALC_RE = re.compile(r"<<.*?>>")
_TINY_RANGE = {"math": (1, 48), "chat": (48, 96)}
_SHUFFLE_TAGS = {"math-train": 11, "chat-train": 23, "math-test": 37, "chat-test": 41}


class HFTokenizer:
    """Adapter around a Hugging Face tokenizer. Special tokens are added by the caller."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_token_id = tokenizer.bos_token_id
        self.eos_token_id = tokenizer.eos_token_id
        if self.bos_token_id is None or self.eos_token_id is None:
            raise ValueError("tokenizer must define bos_token_id and eos_token_id")

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))


def _as_tokenizer(tokenizer):
    if isinstance(tokenizer, HFTokenizer):
        return tokenizer
    if not hasattr(tokenizer, "encode"):
        raise TypeError("tokenizer must provide encode(text) -> list[int]")
    module = getattr(tokenizer.__class__, "__module__", "")
    encode = tokenizer.encode
    try:
        params = inspect.signature(encode).parameters
    except (TypeError, ValueError):
        params = {}
    if module.startswith("transformers") or "add_special_tokens" in params:
        return HFTokenizer(tokenizer)
    if getattr(tokenizer, "bos_token_id", None) is None or getattr(tokenizer, "eos_token_id", None) is None:
        raise ValueError("tokenizer must define bos_token_id and eos_token_id")
    return tokenizer


def min_scored_tokens(cfg: ExperimentConfig) -> int:
    return min(32, cfg.max_len // 4)


def normalize_prompt(text: str) -> str:
    return " ".join(text.split()).casefold()


def strip_calculator(answer: str) -> str:
    return _CALC_RE.sub("", answer)


def _default_loader(repo: str, revision: str, filename: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def format_ids(tokenizer, prompt: str, answer: str) -> tuple[tuple[int, ...], int]:
    """Tulu chat ids: BOS + prompt template, then answer + EOS. Boundary is exact."""
    prompt_ids = list(tokenizer.encode(PROMPT_TEMPLATE.format(prompt=prompt)))
    answer_ids = list(tokenizer.encode(answer))
    ids = (int(tokenizer.bos_token_id),) + tuple(prompt_ids) + tuple(answer_ids) + (int(tokenizer.eos_token_id),)
    n_prompt = 1 + len(prompt_ids)
    return ids, n_prompt


def prompt_ids_only(tokenizer, prompt: str) -> tuple[int, ...]:
    prompt_ids = list(tokenizer.encode(PROMPT_TEMPLATE.format(prompt=prompt)))
    return (int(tokenizer.bos_token_id),) + tuple(prompt_ids)


def _truncate(ids: tuple[int, ...], n_prompt: int, max_len: int) -> tuple[tuple[int, ...], int] | None:
    if n_prompt < 1:
        return None
    if n_prompt >= max_len:
        return None
    if len(ids) > max_len:
        ids = ids[:max_len]
    if n_prompt >= len(ids):
        return None
    return ids, n_prompt


def _make_example(eid: str, domain: str, tokenizer, prompt: str, answer: str, cfg: ExperimentConfig) -> Example | None:
    ids, n_prompt = format_ids(tokenizer, prompt, answer)
    cut = _truncate(ids, n_prompt, cfg.max_len)
    if cut is None:
        return None
    ids, n_prompt = cut
    ex = Example(eid, domain, ids, n_prompt)
    if ex.n_scored < min_scored_tokens(cfg):
        return None
    return ex


def _first_user_assistant(messages) -> tuple[str, str] | None:
    if not messages:
        return None
    seq = list(messages)
    user_i = next((i for i, m in enumerate(seq) if _msg_role(m) == "user"), None)
    if user_i is None or user_i + 1 >= len(seq):
        return None
    nxt = seq[user_i + 1]
    if _msg_role(nxt) != "assistant":
        return None
    prompt = _msg_content(seq[user_i]).strip()
    answer = _msg_content(nxt).strip()
    if not prompt or not answer:
        return None
    return prompt, answer


def _msg_role(m) -> str:
    if isinstance(m, dict):
        return str(m.get("role", ""))
    return str(getattr(m, "role", ""))


def _msg_content(m) -> str:
    if isinstance(m, dict):
        return str(m.get("content", "") or "")
    return str(getattr(m, "content", "") or "")


def _parse_math_row(row: dict) -> tuple[str, str] | None:
    prompt = str(row.get("question") or "").strip()
    answer = strip_calculator(str(row.get("answer") or "")).strip()
    if not prompt or not answer:
        return None
    return prompt, answer


def _parse_chat_row(row: dict) -> tuple[str, str] | None:
    return _first_user_assistant(row.get("messages"))


def _load_split(loader: Loader, repo: str, revision: str, filename: str) -> list[dict]:
    rows = loader(repo, revision, filename)
    if not isinstance(rows, list):
        raise TypeError(f"loader({repo!r}, {filename!r}) must return list[dict]")
    return rows


def _collect_domain(rows: list[dict], parse, prefix: str, domain: str, tokenizer, cfg: ExperimentConfig,
                    seen: set[str]) -> list[tuple[Example, str, tuple[int, ...]]]:
    out = []
    for i, row in enumerate(rows):
        parsed = parse(row)
        if parsed is None:
            continue
        prompt, answer = parsed
        key = normalize_prompt(prompt)
        if not key or key in seen:
            continue
        ex = _make_example(f"{prefix}/{i}", domain, tokenizer, prompt, answer, cfg)
        if ex is None:
            continue
        seen.add(key)
        p_ids = prompt_ids_only(tokenizer, prompt)
        out.append((ex, prompt, p_ids))
    return out


def _shuffle(items: list, seed: int, tag: str) -> list:
    rng = random.Random(seed * 1009 + _SHUFFLE_TAGS[tag])
    out = list(items)
    rng.shuffle(out)
    return out


def _fill_fits(pool: list[Example], n_fits: int, budget: int, domain: str) -> list[list[Example]]:
    fits: list[list[Example]] = [[] for _ in range(n_fits)]
    cursor = 0
    for k in range(n_fits):
        total = 0
        while total < budget:
            if cursor >= len(pool):
                raise RuntimeError(
                    f"not enough {domain} calibration examples to fill fit {k} "
                    f"({total}/{budget} tokens, {len(pool)} available)"
                )
            ex = pool[cursor]
            cursor += 1
            fits[k].append(ex)
            total += len(ex.ids)
    return fits


def _take(pool: list, n: int, domain: str, kind: str) -> tuple[list, list]:
    if len(pool) < n:
        raise RuntimeError(f"not enough {domain} {kind} examples: need {n}, have {len(pool)}")
    return pool[:n], pool[n:]


def build_dataset(cfg: ExperimentConfig, tokenizer, loader: Loader | None = None
                  ) -> tuple[Dataset, list[Example]]:
    tokenizer = _as_tokenizer(tokenizer)
    loader = loader or _default_loader
    seen: set[str] = set()

    math_train = _collect_domain(
        _load_split(loader, MATH_REPO, MATH_REVISION, MATH_TRAIN),
        _parse_math_row, "gsm8k/train", "math", tokenizer, cfg, seen)
    chat_train = _collect_domain(
        _load_split(loader, CHAT_REPO, CHAT_REVISION, CHAT_TRAIN),
        _parse_chat_row, "no_robots/train", "chat", tokenizer, cfg, seen)
    math_test = _collect_domain(
        _load_split(loader, MATH_REPO, MATH_REVISION, MATH_TEST),
        _parse_math_row, "gsm8k/test", "math", tokenizer, cfg, seen)
    chat_test = _collect_domain(
        _load_split(loader, CHAT_REPO, CHAT_REVISION, CHAT_TEST),
        _parse_chat_row, "no_robots/test", "chat", tokenizer, cfg, seen)

    math_train = _shuffle(math_train, cfg.seed, "math-train")
    chat_train = _shuffle(chat_train, cfg.seed, "chat-train")
    math_test = _shuffle(math_test, cfg.seed, "math-test")
    chat_test = _shuffle(chat_test, cfg.seed, "chat-test")

    math_fits = _fill_fits([t[0] for t in math_train], cfg.n_fits, cfg.calib_tokens_per_domain, "math")
    chat_fits = _fill_fits([t[0] for t in chat_train], cfg.n_fits, cfg.calib_tokens_per_domain, "chat")
    calib = [math_fits[k] + chat_fits[k] for k in range(cfg.n_fits)]

    math_eval, math_rest = _take(math_test, cfg.eval_per_domain, "math", "eval")
    chat_eval, chat_rest = _take(chat_test, cfg.eval_per_domain, "chat", "eval")
    eval_examples = [t[0] for t in math_eval] + [t[0] for t in chat_eval]

    max_prompt = cfg.max_len // 2
    onpolicy: list[Example] = []
    for domain, rest, tag in (
        ("math", math_rest, "onpolicy_math"),
        ("chat", chat_rest, "onpolicy_chat"),
    ):
        eligible = [t for t in rest if len(t[2]) <= max_prompt]
        chosen, _ = _take(eligible, cfg.onpolicy_per_domain, domain, "onpolicy")
        eos = int(tokenizer.eos_token_id)
        for ex, _prompt, p_ids in chosen:
            ids = tuple(p_ids) + (eos,)
            onpolicy.append(Example(ex.id, tag, ids, len(p_ids)))

    return Dataset(calib, eval_examples), onpolicy


def freeze_onpolicy(model, prompts: list[Example], cfg: ExperimentConfig, eos_ids) -> list[Example]:
    """Greedy batched generation from on-policy prompts. Keeps each prompt's domain."""
    if not prompts:
        return []
    import torch

    eos_list = [int(x) for x in (eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids])]
    if not eos_list:
        raise ValueError("eos_ids must be non-empty")
    eos_set = set(eos_list)
    pad_id = int(eos_list[0])
    hf = model.hf
    device = model.device
    prev_cache = bool(getattr(hf.config, "use_cache", False))
    hf.config.use_cache = True
    out: list[Example] = []
    try:
        batch_tokens = max(1, int(cfg.batch_tokens))
        order = sorted(range(len(prompts)), key=lambda i: prompts[i].n_prompt)
        chunks: list[list[int]] = []
        cur: list[int] = []
        for i in order:
            width = prompts[i].n_prompt + min(cfg.onpolicy_max_new, max(1, cfg.max_len - prompts[i].n_prompt))
            if cur and (len(cur) + 1) * width > batch_tokens:
                chunks.append(cur)
                cur = []
            cur.append(i)
        if cur:
            chunks.append(cur)

        generated: dict[int, tuple[int, ...]] = {}
        for idx in chunks:
            prompt_toks = [tuple(prompts[i].ids[: prompts[i].n_prompt]) for i in idx]
            max_p = max(len(p) for p in prompt_toks)
            max_new_each = [min(cfg.onpolicy_max_new, max(0, cfg.max_len - prompts[i].n_prompt)) for i in idx]
            max_new = max(max_new_each) if max_new_each else 0
            if max_new <= 0:
                for i, p in zip(idx, prompt_toks):
                    generated[i] = p + (pad_id,)
                continue
            bsz = len(idx)
            input_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
            for r, p in enumerate(prompt_toks):
                input_ids[r, max_p - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
                attn[r, max_p - len(p):] = 1
            with torch.no_grad():
                seq = hf.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                    eos_token_id=eos_list if len(eos_list) > 1 else eos_list[0],
                )
            new_tokens = seq[:, max_p:]
            for r, i in enumerate(idx):
                cap = max_new_each[r]
                toks = [int(t) for t in new_tokens[r, :cap].tolist()]
                cut: list[int] = []
                for t in toks:
                    cut.append(t)
                    if t in eos_set:
                        break
                if not cut:
                    cut = [pad_id]
                generated[i] = tuple(prompt_toks[r]) + tuple(cut)
        for i, prompt in enumerate(prompts):
            ids = generated[i]
            n_prompt = prompt.n_prompt
            if n_prompt >= len(ids):
                ids = ids + (pad_id,)
            out.append(Example(prompt.id, prompt.domain, ids, n_prompt))
    finally:
        hf.config.use_cache = prev_cache
    return out


def _example_to_dict(ex: Example) -> dict:
    return {"id": ex.id, "domain": ex.domain, "ids": list(ex.ids), "n_prompt": ex.n_prompt}


def _example_from_dict(d: dict) -> Example:
    return Example(d["id"], d["domain"], tuple(int(x) for x in d["ids"]), int(d["n_prompt"]))


def _dataset_payload(ds: Dataset) -> dict:
    return {
        "calib": [[_example_to_dict(ex) for ex in fit] for fit in ds.calib],
        "eval": [_example_to_dict(ex) for ex in ds.eval],
    }


def _content_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def save_dataset(ds: Dataset, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _dataset_payload(ds)
    doc = {"payload": payload, "sha256": _content_hash(payload)}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    tmp.replace(path)


def load_dataset(path) -> Dataset:
    path = Path(path)
    doc = json.loads(path.read_text())
    payload = doc["payload"]
    expected = doc.get("sha256")
    actual = _content_hash(payload)
    if expected != actual:
        raise ValueError(f"dataset hash mismatch: expected {expected}, got {actual}")
    calib = [[_example_from_dict(ex) for ex in fit] for fit in payload["calib"]]
    ev = [_example_from_dict(ex) for ex in payload["eval"]]
    return Dataset(calib, ev)


def _tiny_example(rng: random.Random, eid: str, domain: str, n_prompt: int, n_scored: int) -> Example:
    lo, hi = _TINY_RANGE[domain]
    ids = tuple(rng.randrange(lo, hi) for _ in range(n_prompt + n_scored))
    return Example(eid, domain, ids, n_prompt)


def tiny_dataset(cfg: ExperimentConfig) -> tuple[Dataset, list[Example]]:
    rng = random.Random(cfg.seed)
    min_scored = max(1, min_scored_tokens(cfg))
    max_prompt = max(1, cfg.max_len // 2)
    calib: list[list[Example]] = [[] for _ in range(cfg.n_fits)]
    eval_examples: list[Example] = []
    onpolicy: list[Example] = []

    for domain, on_tag in (("math", "onpolicy_math"), ("chat", "onpolicy_chat")):
        for k in range(cfg.n_fits):
            total = 0
            i = 0
            while total < cfg.calib_tokens_per_domain:
                n_prompt = rng.randint(2, max(2, min(max_prompt, cfg.max_len - min_scored)))
                room = cfg.max_len - n_prompt
                n_scored = rng.randint(min_scored, max(min_scored, room))
                ex = _tiny_example(rng, f"tiny/{domain}/calib/{k}/{i}", domain, n_prompt, n_scored)
                calib[k].append(ex)
                total += len(ex.ids)
                i += 1
        for i in range(cfg.eval_per_domain):
            n_prompt = rng.randint(2, max(2, min(max_prompt, cfg.max_len - min_scored)))
            room = cfg.max_len - n_prompt
            n_scored = rng.randint(min_scored, max(min_scored, room))
            eval_examples.append(_tiny_example(rng, f"tiny/{domain}/eval/{i}", domain, n_prompt, n_scored))
        for i in range(cfg.onpolicy_per_domain):
            n_prompt = rng.randint(2, max(2, max_prompt))
            lo, hi = _TINY_RANGE[domain]
            p_ids = tuple(rng.randrange(lo, hi) for _ in range(n_prompt))
            placeholder = lo
            onpolicy.append(Example(f"tiny/{domain}/onpolicy/{i}", on_tag, p_ids + (placeholder,), n_prompt))

    return Dataset(calib, eval_examples), onpolicy


def subset(examples: list[Example], frac: float) -> list[Example]:
    """Per-domain prefix covering `frac` of that domain's tokens, at least one each."""
    if not examples:
        return []
    by_domain: dict[str, list[int]] = {}
    for i, ex in enumerate(examples):
        by_domain.setdefault(ex.domain, []).append(i)
    keep: set[int] = set()
    for domain, idxs in by_domain.items():
        total = sum(len(examples[i].ids) for i in idxs)
        target = frac * total
        acc = 0
        taken = 0
        for i in idxs:
            if taken >= 1 and acc >= target:
                break
            keep.add(i)
            acc += len(examples[i].ids)
            taken += 1
        if taken == 0 and idxs:
            keep.add(idxs[0])
    return [ex for i, ex in enumerate(examples) if i in keep]
