"""Offline tests for calibx.data. Fake loader and tokenizer only."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from calibx.config import TINY
from calibx.data import (
    CHAT_REPO,
    CHAT_REVISION,
    CHAT_TEST,
    CHAT_TRAIN,
    HFTokenizer,
    MATH_REPO,
    MATH_REVISION,
    MATH_TEST,
    MATH_TRAIN,
    PROMPT_TEMPLATE,
    build_dataset,
    format_ids,
    freeze_onpolicy,
    load_dataset,
    min_scored_tokens,
    normalize_prompt,
    save_dataset,
    strip_calculator,
    subset,
    tiny_dataset,
)
from calibx.model import tiny_model


# max_len must fit the Tulu template plus a scored answer; TINY.max_len=48 is for tiny_dataset ids.
CFG = replace(
    TINY,
    n_fits=2,
    calib_tokens_per_domain=80,
    eval_per_domain=3,
    onpolicy_per_domain=2,
    max_len=256,
    onpolicy_max_new=8,
    batch_tokens=256,
    seed=0,
)


class FakeTok:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text: str) -> list[int]:
        # Map characters into [3, 96) so ids stay in a small range.
        return [3 + (ord(c) % 90) for c in text]


class RecordingHFTok:
    """Looks enough like a HF tokenizer for the adapter path in unit tests."""

    bos_token_id = 1
    eos_token_id = 2

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append((text, add_special_tokens))
        if add_special_tokens:
            return [99] + FakeTok().encode(text) + [98]
        return FakeTok().encode(text)


def _long(text: str, n: int = 40) -> str:
    return (text + " ") * ((n // max(1, len(text) + 1)) + 1)


def _math_row(q: str, a: str) -> dict:
    return {"question": q, "answer": a}


def _chat_row(user: str, assistant: str, system: str | None = None, extra=None) -> dict:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    if extra:
        messages.extend(extra)
    return {"prompt": user, "prompt_id": "x", "messages": messages, "category": "Chat"}


def make_loader(n_train=40, n_test=20, short_train=False, dup=False):
    math_train = []
    chat_train = []
    math_test = []
    chat_test = []
    for i in range(n_train):
        ans = "x" if short_train and i == 0 else _long(f"reason {i} so the answer is {i}.", 40)
        math_train.append(_math_row(f"math train question {i}?", f"work <<{i}+1={i+1}>>{i+1}\n#### {i+1} " + ans))
        chat_train.append(_chat_row(
            f"chat train prompt {i}?",
            _long(f"chat train answer {i}.", 40),
            system="You are helpful." if i % 5 == 0 else None,
            extra=[{"role": "user", "content": "follow up"}, {"role": "assistant", "content": "later"}] if i % 7 == 0 else None,
        ))
    for i in range(n_test):
        math_test.append(_math_row(f"math test question {i}?", _long(f"test work {i} #### {i}", 40)))
        chat_test.append(_chat_row(
            f"chat test prompt {i}?",
            _long(f"chat test answer {i}.", 40),
            system="Stay in rhyme." if i % 4 == 0 else None,
        ))
    if dup:
        math_test[0] = _math_row("math train question 0?", _long("duplicate prompt answer", 40))
        chat_test[1] = _chat_row("  CHAT TRAIN PROMPT 1?  ", _long("dup chat", 40))

    tables = {
        (MATH_REPO, MATH_REVISION, MATH_TRAIN): math_train,
        (MATH_REPO, MATH_REVISION, MATH_TEST): math_test,
        (CHAT_REPO, CHAT_REVISION, CHAT_TRAIN): chat_train,
        (CHAT_REPO, CHAT_REVISION, CHAT_TEST): chat_test,
    }
    calls = []

    def loader(repo, revision, filename):
        calls.append((repo, revision, filename))
        return list(tables[(repo, revision, filename)])

    loader.calls = calls
    loader.tables = tables
    return loader


def test_strip_calculator_and_normalize():
    raw = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n#### 24"
    assert "<<" not in strip_calculator(raw)
    assert "24 clips" in strip_calculator(raw)
    assert normalize_prompt("  Hello   WORLD\n") == "hello world"


def test_format_ids_boundary_and_bos_eos():
    tok = FakeTok()
    prompt, answer = "What is 2+2?", "Four."
    ids, n_prompt = format_ids(tok, prompt, answer)
    p = tok.encode(PROMPT_TEMPLATE.format(prompt=prompt))
    a = tok.encode(answer)
    assert ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id
    assert n_prompt == 1 + len(p)
    assert list(ids[1:n_prompt]) == p
    assert list(ids[n_prompt:-1]) == a
    # Separate tokenization: concatenating texts can change the boundary.
    joined = tok.encode(PROMPT_TEMPLATE.format(prompt=prompt) + answer)
    assert list(ids[1:-1]) == p + a
    assert isinstance(joined, list)


def test_hf_tokenizer_disables_special_tokens():
    inner = RecordingHFTok()
    wrapped = HFTokenizer(inner)
    ids = wrapped.encode("abc")
    assert inner.calls == [("abc", False)]
    assert ids == FakeTok().encode("abc")
    ds, _ = build_dataset(CFG, HFTokenizer(inner), loader=make_loader())
    assert ds.eval
    assert inner.calls
    assert all(call[1] is False for call in inner.calls)


def test_build_dataset_pins_sources_and_ids():
    loader = make_loader()
    ds, prompts = build_dataset(CFG, FakeTok(), loader=loader)
    assert loader.calls == [
        (MATH_REPO, MATH_REVISION, MATH_TRAIN),
        (CHAT_REPO, CHAT_REVISION, CHAT_TRAIN),
        (MATH_REPO, MATH_REVISION, MATH_TEST),
        (CHAT_REPO, CHAT_REVISION, CHAT_TEST),
    ]
    assert len(ds.calib) == CFG.n_fits
    for fit in ds.calib:
        assert {ex.domain for ex in fit} == {"math", "chat"}
        for domain in ("math", "chat"):
            toks = sum(len(ex.ids) for ex in fit if ex.domain == domain)
            assert toks >= CFG.calib_tokens_per_domain
        for ex in fit:
            assert ex.id.startswith("gsm8k/train/") or ex.id.startswith("no_robots/train/")
            assert len(ex.ids) <= CFG.max_len
            assert ex.n_scored >= min_scored_tokens(CFG)
    assert len(ds.eval) == 2 * CFG.eval_per_domain
    assert {ex.domain for ex in ds.eval} == {"math", "chat"}
    for ex in ds.eval:
        assert "/test/" in ex.id
    assert len(prompts) == 2 * CFG.onpolicy_per_domain
    for ex in prompts:
        assert ex.domain in ("onpolicy_math", "onpolicy_chat")
        assert ex.n_scored == 1
        assert ex.n_prompt <= CFG.max_len // 2
        assert "/test/" in ex.id


def test_fits_are_disjoint_and_eval_onpolicy_disjoint():
    ds, prompts = build_dataset(CFG, FakeTok(), loader=make_loader())
    seen = set()
    for fit in ds.calib:
        ids = [ex.id for ex in fit]
        assert len(ids) == len(set(ids))
        assert not (set(ids) & seen)
        seen.update(ids)
    eval_ids = {ex.id for ex in ds.eval}
    on_ids = {ex.id for ex in prompts}
    assert not (eval_ids & on_ids)
    assert not (eval_ids & seen)
    assert not (on_ids & seen)


def test_deterministic_given_seed():
    a, pa = build_dataset(CFG, FakeTok(), loader=make_loader())
    b, pb = build_dataset(CFG, FakeTok(), loader=make_loader())
    assert [ex.id for fit in a.calib for ex in fit] == [ex.id for fit in b.calib for ex in fit]
    assert [ex.ids for ex in a.eval] == [ex.ids for ex in b.eval]
    assert [ex.id for ex in pa] == [ex.id for ex in pb]
    other = replace(CFG, seed=1)
    c, pc = build_dataset(other, FakeTok(), loader=make_loader())
    assert [ex.id for ex in a.eval] != [ex.id for ex in c.eval] or [ex.id for ex in pa] != [ex.id for ex in pc]


def test_dedup_across_splits_and_stable_ids():
    loader = make_loader(dup=True)
    ds, prompts = build_dataset(CFG, FakeTok(), loader=loader)
    eval_ids = [ex.id for ex in ds.eval]
    # The duplicated test prompts must not reappear; original train ids stay gsm8k/train/0.
    assert "gsm8k/test/0" not in eval_ids
    assert "no_robots/test/1" not in eval_ids
    assert "no_robots/test/1" not in {ex.id for ex in prompts}
    train_ids = [ex.id for fit in ds.calib for ex in fit]
    assert train_ids
    assert all(i.startswith("gsm8k/train/") or i.startswith("no_robots/train/") for i in train_ids)
    # Stable ids keep the original row index, not the shuffled position.
    for ex in ds.eval:
        prefix, split, idx = ex.id.split("/")
        assert prefix in ("gsm8k", "no_robots")
        assert split == "test"
        assert idx.isdigit()


def test_chat_uses_first_user_and_following_assistant_only():
    tok = FakeTok()
    row = _chat_row(
        "first user turn",
        _long("first assistant turn", 40),
        system="system text must be ignored",
        extra=[{"role": "user", "content": "second user"}, {"role": "assistant", "content": "second assistant"}],
    )
    tables_loader = make_loader()
    tables_loader.tables[(CHAT_REPO, CHAT_REVISION, CHAT_TEST)][0] = row
    ds, prompts = build_dataset(replace(CFG, eval_per_domain=8, onpolicy_per_domain=8, seed=3), tok, loader=tables_loader)
    found = [ex for ex in ds.eval + prompts if ex.id == "no_robots/test/0"]
    assert found, "expected the system-prefixed chat row to survive"
    answer = _long("first assistant turn", 40).strip()
    _, n_prompt = format_ids(tok, "first user turn", answer)
    prompt_only = (tok.bos_token_id,) + tuple(tok.encode(PROMPT_TEMPLATE.format(prompt="first user turn")))
    ex = found[0]
    assert ex.ids[: ex.n_prompt] == prompt_only
    if ex.domain == "chat":
        assert ex.n_prompt == n_prompt
        scored = list(ex.ids[ex.n_prompt : -1])
        assert scored == tok.encode(answer)[: len(scored)]
        assert tok.encode("second assistant") != scored[: len(tok.encode("second assistant"))]


def test_drop_short_scored_and_truncate():
    tok = FakeTok()
    loader = make_loader()
    # One train answer that is too short after formatting.
    loader.tables[(MATH_REPO, MATH_REVISION, MATH_TRAIN)][0] = _math_row("short?", "no")
    ds, _ = build_dataset(CFG, tok, loader=loader)
    train_ids = {ex.id for fit in ds.calib for ex in fit}
    assert "gsm8k/train/0" not in train_ids
    long_answer = "Z" * 400
    ids, n_prompt = format_ids(tok, "truncate me please?", long_answer)
    assert len(ids) > CFG.max_len
    loader.tables[(MATH_REPO, MATH_REVISION, MATH_TEST)][0] = _math_row("truncate me please?", long_answer)
    ds, _ = build_dataset(replace(CFG, eval_per_domain=20, onpolicy_per_domain=0), tok, loader=loader)
    found = [ex for ex in ds.eval if ex.id == "gsm8k/test/0"]
    assert found, "truncated test row should remain eligible for eval"
    assert len(found[0].ids) == CFG.max_len
    assert found[0].n_prompt == n_prompt


def test_gsm8k_calculator_annotations_do_not_change_tokens():
    tok = FakeTok()
    plain = "She makes 9 * 2 = $18 every day.\n#### 18"
    annotated = "She makes 9 * 2 = $<<9*2=18>>18 every day.\n#### 18"
    assert strip_calculator(annotated) == plain
    a, _ = format_ids(tok, "Q", strip_calculator(annotated))
    b, _ = format_ids(tok, "Q", plain)
    assert a == b


def test_save_load_roundtrip_and_hash(tmp_path: Path):
    ds, _ = build_dataset(CFG, FakeTok(), loader=make_loader())
    path = tmp_path / "ds.json"
    save_dataset(ds, path)
    loaded = load_dataset(path)
    assert [ex.id for fit in loaded.calib for ex in fit] == [ex.id for fit in ds.calib for ex in fit]
    assert [ex.ids for ex in loaded.eval] == [ex.ids for ex in ds.eval]
    doc = json.loads(path.read_text())
    doc["payload"]["eval"][0]["n_prompt"] = doc["payload"]["eval"][0]["n_prompt"]
    doc["payload"]["eval"][0]["ids"][0] = 95
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_dataset(path)


def test_tiny_dataset_ids_and_domain_distributions():
    ds, prompts = tiny_dataset(CFG)
    assert len(ds.calib) == CFG.n_fits
    examples = [ex for fit in ds.calib for ex in fit] + ds.eval + prompts
    assert examples
    for ex in examples:
        assert all(1 <= t < 96 for t in ex.ids)
        assert 1 <= ex.n_prompt < len(ex.ids)
        assert len(ex.ids) <= CFG.max_len
    math_toks = [t for ex in examples if ex.domain in ("math", "onpolicy_math") for t in ex.ids]
    chat_toks = [t for ex in examples if ex.domain in ("chat", "onpolicy_chat") for t in ex.ids]
    assert math_toks and chat_toks
    assert max(math_toks) < 48
    assert min(chat_toks) >= 48
    for fit in ds.calib:
        for domain in ("math", "chat"):
            assert sum(len(ex.ids) for ex in fit if ex.domain == domain) >= CFG.calib_tokens_per_domain
    assert sum(1 for ex in ds.eval if ex.domain == "math") == CFG.eval_per_domain
    assert sum(1 for ex in prompts if ex.domain == "onpolicy_math") == CFG.onpolicy_per_domain
    a, pa = tiny_dataset(CFG)
    b, pb = tiny_dataset(CFG)
    assert [ex.ids for ex in a.eval] == [ex.ids for ex in b.eval]
    assert [ex.ids for ex in pa] == [ex.ids for ex in pb]


def test_subset_per_domain_prefix():
    ds, _ = tiny_dataset(CFG)
    full = subset(ds.eval, 1.0)
    assert [ex.id for ex in full] == [ex.id for ex in ds.eval]
    half = subset(ds.eval, 0.5)
    assert half
    for domain in ("math", "chat"):
        src = [ex for ex in ds.eval if ex.domain == domain]
        got = [ex for ex in half if ex.domain == domain]
        assert got
        assert [ex.id for ex in got] == [ex.id for ex in src[: len(got)]]
        total = sum(len(ex.ids) for ex in src)
        covered = sum(len(ex.ids) for ex in got)
        if len(got) < len(src):
            assert covered >= 0.5 * total
            prev = sum(len(ex.ids) for ex in got[:-1])
            assert prev < 0.5 * total or len(got) == 1
    one = subset(ds.eval, 0.0)
    assert {ex.domain for ex in one} == {"math", "chat"}
    assert all(sum(1 for ex in one if ex.domain == d) == 1 for d in ("math", "chat"))


def test_freeze_onpolicy_tiny_model():
    _, prompts = tiny_dataset(CFG)
    model = tiny_model(seed=0)
    frozen = freeze_onpolicy(model, prompts, CFG, eos_ids=[2])
    assert len(frozen) == len(prompts)
    for src, ex in zip(prompts, frozen):
        assert ex.id == src.id
        assert ex.domain == src.domain
        assert ex.n_prompt == src.n_prompt
        assert ex.ids[: ex.n_prompt] == src.ids[: src.n_prompt]
        assert ex.n_scored >= 1
        assert len(ex.ids) <= CFG.max_len
        cont = list(ex.ids[ex.n_prompt :])
        assert len(cont) <= min(CFG.onpolicy_max_new, CFG.max_len - ex.n_prompt)
        if 2 in cont:
            assert cont[-1] == 2
            assert 2 not in cont[:-1]
    # Original domain is preserved, including the onpolicy_* labels.
    assert {ex.domain for ex in frozen} == {"onpolicy_math", "onpolicy_chat"}


def test_onpolicy_prompt_length_filter():
    tok = FakeTok()
    loader = make_loader(n_test=24)
    # A very long test prompt should be eligible for eval but not on-policy.
    long_q = "math test question LONG " + ("word " * 40)
    loader.tables[(MATH_REPO, MATH_REVISION, MATH_TEST)][0] = _math_row(long_q, _long("answer", 40))
    ds, prompts = build_dataset(replace(CFG, eval_per_domain=12, onpolicy_per_domain=4), tok, loader=loader)
    for ex in prompts:
        assert ex.n_prompt <= CFG.max_len // 2
    long_ids = [ex for ex in ds.eval + prompts if ex.id == "gsm8k/test/0"]
    if long_ids and long_ids[0].domain.startswith("onpolicy"):
        raise AssertionError("long prompt should not be selected for on-policy")
