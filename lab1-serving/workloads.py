"""Exact-length token prompts for short chat, RAG, shared prefix, and mixed load."""

from __future__ import annotations

import hashlib
import random

from client import Request
from pins import (
    PREFIX_OUTPUT,
    PREFIX_TAIL,
    PREFIX_TOKENS,
    RAG_INPUT,
    RAG_OUTPUT,
    SHORT_INPUT,
    SHORT_OUTPUT,
)


def make_prompt(rng: random.Random, pool: list[int], length: int) -> list[int]:
    if length < 1 or not pool:
        raise ValueError("prompt length and token pool must be positive")
    return rng.choices(pool, k=length)


def hashed_tail(pool: list[int], index: int, seed: int, length: int = PREFIX_TAIL) -> list[int]:
    """Unique tails that cannot accidentally recreate the shared prefix."""
    digest = hashlib.sha256(f"{seed}:{index}:lab1-prefix-tail".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "little"))
    tail = make_prompt(rng, pool, length)
    # Force the first tail token away from a typical prefix start when possible.
    if len(pool) > 1:
        tail[0] = pool[(pool.index(tail[0]) + 1 + index) % len(pool)]
    return tail


def shared_prefix(pool: list[int], seed: int, length: int = PREFIX_TOKENS) -> list[int]:
    rng = random.Random(seed + 17)
    return make_prompt(rng, pool, length)


def short_requests(count: int, seed: int, pool: list[int]) -> list[Request]:
    rng = random.Random(seed)
    return [
        Request(index, make_prompt(rng, pool, SHORT_INPUT), SHORT_OUTPUT, "short")
        for index in range(count)
    ]


def rag_requests(count: int, seed: int, pool: list[int]) -> list[Request]:
    rng = random.Random(seed + 1)
    return [
        Request(index, make_prompt(rng, pool, RAG_INPUT), RAG_OUTPUT, "rag")
        for index in range(count)
    ]


def prefix_requests(count: int, seed: int, pool: list[int]) -> list[Request]:
    prefix = shared_prefix(pool, seed)
    requests = []
    tails = []
    for index in range(count):
        tail = hashed_tail(pool, index, seed)
        tails.append(tuple(tail))
        requests.append(Request(index, prefix + tail, PREFIX_OUTPUT, "prefix"))
    if len(set(tails)) != len(tails):
        raise RuntimeError("shared-prefix tails were not unique")
    if any(request.prompt[:PREFIX_TOKENS] != prefix for request in requests):
        raise RuntimeError("shared prefix was not identical across requests")
    return requests


def mixed_open_loop(count: int, rate: float, seed: int, pool: list[int]) -> list[Request]:
    """90/10 short/RAG Poisson arrivals. Count must be a multiple of 10."""
    if count < 10 or count % 10 or rate <= 0:
        raise ValueError("mixed load needs a positive rate and a multiple of ten requests")
    arrivals = random.Random(seed)
    mix = random.Random(seed + 1)
    short_rng = random.Random(seed + 2)
    rag_rng = random.Random(seed + 3)
    rag_slots = set(mix.sample(range(count), count // 10))
    requests = []
    offset = 0.0
    for index in range(count):
        if index in rag_slots:
            prompt, output, kind = make_prompt(rag_rng, pool, RAG_INPUT), RAG_OUTPUT, "rag"
        else:
            prompt, output, kind = make_prompt(short_rng, pool, SHORT_INPUT), SHORT_OUTPUT, "short"
        requests.append(Request(index, prompt, output, kind, offset_s=offset))
        offset += arrivals.expovariate(rate)
    return requests


def request_count(concurrency: int) -> int:
    if concurrency == 1:
        return 32
    if concurrency == 8:
        return 64
    if concurrency == 32:
        return 96
    raise ValueError(f"unsupported concurrency {concurrency}")
