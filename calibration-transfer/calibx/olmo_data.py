"""Olmo-tokenized copy of the locked Tülu probe texts.

The source example IDs, domain splits, and prompt/answer boundary stay the same.
Token IDs are rebuilt with the Olmo tokenizer. Tülu IDs are never reused.
"""

from __future__ import annotations

from pathlib import Path

from .data import load_dataset, save_dataset
from .types import Dataset, Example

TULU_TOKENIZER_REPO = "allenai/Llama-3.1-Tulu-3-8B-SFT"
TULU_TOKENIZER_REVISION = "f2a0b46b0cfda21003c6141b1ff837b7e165524d"
OLMO_TOKENIZER_REPO = "allenai/Olmo-3-7B-Think"
OLMO_TOKENIZER_REVISION = "d97e442d7cc678210054dbcc9b440894d62c89a4"
DEFAULT_TULU_DATA = "runs/pilot-01/data.json"
DEFAULT_OLMO_DATA = "olmo_p4_data.json"
MAX_LEN = 512


class OlmoTokenizer:
    """Olmo encode path. These tokenizers do not add BOS during encode."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.bos_token_id = tokenizer.bos_token_id
        self.eos_token_id = tokenizer.eos_token_id
        if self.eos_token_id is None:
            raise ValueError("Olmo tokenizer must define eos_token_id")

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def split_tulu_text(tokenizer, example: Example) -> tuple[str, str]:
    """Recover the prompt and answer strings from a Tülu-tokenized example."""
    ids = list(example.ids)
    if not ids:
        raise ValueError(f"{example.id}: empty ids")
    prompt_ids = ids[: example.n_prompt]
    answer_ids = ids[example.n_prompt :]
    eos = getattr(tokenizer, "eos_token_id", None)
    if answer_ids and eos is not None and answer_ids[-1] == int(eos):
        answer_ids = answer_ids[:-1]
    # Drop a leading BOS from the prompt span; the template text is what we re-encode.
    bos = getattr(tokenizer, "bos_token_id", None)
    if prompt_ids and bos is not None and prompt_ids[0] == int(bos):
        prompt_ids = prompt_ids[1:]
    prompt = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    answer = tokenizer.decode(answer_ids, skip_special_tokens=False)
    if not prompt or not answer:
        raise ValueError(f"{example.id}: failed to recover prompt/answer text")
    return prompt, answer


def format_olmo_ids(tokenizer: OlmoTokenizer, prompt_text: str, answer: str) -> tuple[tuple[int, ...], int]:
    prompt_ids = list(tokenizer.encode(prompt_text))
    answer_ids = list(tokenizer.encode(answer))
    if not prompt_ids:
        raise ValueError("empty Olmo prompt encoding")
    ids = tuple(prompt_ids) + tuple(answer_ids) + (int(tokenizer.eos_token_id),)
    n_prompt = len(prompt_ids)
    if len(ids) > MAX_LEN:
        ids = ids[:MAX_LEN]
    if n_prompt >= len(ids):
        raise ValueError("Olmo truncation removed the continuation")
    return ids, n_prompt


def retokenize_example(ex: Example, tulu_tokenizer, olmo_tokenizer: OlmoTokenizer) -> Example:
    prompt, answer = split_tulu_text(tulu_tokenizer, ex)
    ids, n_prompt = format_olmo_ids(olmo_tokenizer, prompt, answer)
    if ids == ex.ids:
        raise RuntimeError(f"{ex.id}: Olmo IDs matched Tülu IDs; refusing reused tokenization")
    return Example(ex.id, ex.domain, ids, n_prompt)


def build_olmo_probe_dataset(
    tulu_path: str | Path = DEFAULT_TULU_DATA,
    tulu_tokenizer=None,
    olmo_tokenizer=None,
    n_fits: int = 2,
) -> Dataset:
    src = load_dataset(tulu_path)
    if tulu_tokenizer is None:
        from transformers import AutoTokenizer

        tulu_tokenizer = AutoTokenizer.from_pretrained(
            TULU_TOKENIZER_REPO, revision=TULU_TOKENIZER_REVISION
        )
    if olmo_tokenizer is None:
        from transformers import AutoTokenizer

        olmo_tokenizer = OlmoTokenizer(
            AutoTokenizer.from_pretrained(OLMO_TOKENIZER_REPO, revision=OLMO_TOKENIZER_REVISION)
        )
    elif not isinstance(olmo_tokenizer, OlmoTokenizer):
        olmo_tokenizer = OlmoTokenizer(olmo_tokenizer)
    if len(src.calib) < n_fits:
        raise ValueError(f"{tulu_path} has {len(src.calib)} fits, need {n_fits}")
    calib = [
        [retokenize_example(ex, tulu_tokenizer, olmo_tokenizer) for ex in fit]
        for fit in src.calib[:n_fits]
    ]
    ref_eval = [ex for ex in src.eval if ex.domain in ("math", "chat")]
    if len(ref_eval) != 128:
        raise ValueError(f"expected 128 reference prompts, got {len(ref_eval)}")
    eval_ex = [retokenize_example(ex, tulu_tokenizer, olmo_tokenizer) for ex in ref_eval]
    if [ex.id for ex in eval_ex] != [ex.id for ex in ref_eval]:
        raise RuntimeError("Olmo eval IDs drifted from the locked Tülu split")
    if [ex.domain for ex in eval_ex] != [ex.domain for ex in ref_eval]:
        raise RuntimeError("Olmo eval domains drifted from the locked Tülu split")
    return Dataset(calib, eval_ex)


def write_olmo_probe_dataset(
    out: str | Path = DEFAULT_OLMO_DATA,
    tulu_path: str | Path = DEFAULT_TULU_DATA,
    tulu_tokenizer=None,
    olmo_tokenizer=None,
) -> Path:
    ds = build_olmo_probe_dataset(
        tulu_path, tulu_tokenizer=tulu_tokenizer, olmo_tokenizer=olmo_tokenizer
    )
    path = Path(out)
    save_dataset(ds, path)
    return path


def main() -> None:
    path = write_olmo_probe_dataset()
    ds = load_dataset(path)
    print(f"wrote {path} fits={len(ds.calib)} eval={len(ds.eval)} max_len={MAX_LEN}")


if __name__ == "__main__":
    main()
