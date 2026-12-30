"""Streaming /v1/completions client reused from llm-serving measurement rules."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field, is_dataclass
import json
from pathlib import Path
from time import perf_counter

import httpx


@dataclass(frozen=True)
class Request:
    index: int
    prompt: list[int] | str
    output_tokens: int
    kind: str
    offset_s: float = 0.0
    ignore_eos: bool = True
    max_tokens: int | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt) if isinstance(self.prompt, list) else 0


@dataclass
class Trace:
    request_id: int
    kind: str
    scheduled_s: float
    sent_s: float
    done_s: float | None = None
    token_events: list[tuple[float, int]] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    text: str = ""
    error: str = ""
    token_source: str = "token_ids"

    @property
    def gaps_ms(self) -> list[float]:
        return [
            (right[0] - left[0]) * 1000
            for left, right in zip(self.token_events, self.token_events[1:])
        ]


def dataclass_to_dict(item):
    if is_dataclass(item):
        return asdict(item)
    raise TypeError(f"Cannot serialize {type(item).__name__}")


def save_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for item in records:
            handle.write(json.dumps(item, default=dataclass_to_dict) + "\n")


class GPU:
    def __init__(self, nvml, device: str = "0"):
        self.nvml = nvml
        self.handle = (
            nvml.nvmlDeviceGetHandleByIndex(int(device))
            if str(device).isdecimal()
            else nvml.nvmlDeviceGetHandleByUUID(device)
        )
        self.index = nvml.nvmlDeviceGetIndex(self.handle)
        self.uuid = nvml.nvmlDeviceGetUUID(self.handle)
        self.name = nvml.nvmlDeviceGetName(self.handle)
        self.total_mib = nvml.nvmlDeviceGetMemoryInfo(self.handle).total / 2**20

    def used_mib(self) -> float:
        return self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20

    def vllm_env(self) -> dict:
        import os

        return {
            **os.environ,
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(self.index),
            "MPLBACKEND": "Agg",
        }

    @asynccontextmanager
    async def sample(self):
        samples = [self.used_mib()]

        async def poll():
            while True:
                await asyncio.sleep(0.1)
                samples.append(self.used_mib())

        polling = asyncio.create_task(poll())
        try:
            yield samples
        finally:
            polling.cancel()
            with suppress(asyncio.CancelledError):
                await polling
            samples.append(self.used_mib())


async def stream(client: httpx.AsyncClient, request: Request, scheduled_s: float, model: str) -> Trace:
    max_tokens = request.max_tokens if request.max_tokens is not None else request.output_tokens
    body = {
        "model": model,
        "prompt": request.prompt,
        "add_special_tokens": False,
        "temperature": 0,
        "ignore_eos": request.ignore_eos,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    trace = Trace(request.index, request.kind, scheduled_s, perf_counter())
    done = False
    pieces: list[str] = []
    try:
        timeout = 180 if max_tokens > 128 or request.prompt_len > 512 else 120
        async with asyncio.timeout(timeout), client.stream("POST", "/v1/completions", json=body) as response:
            if response.is_error:
                detail = (await response.aread()).decode(errors="replace")
                raise ValueError(f"HTTP {response.status_code}: {detail[:500]}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                now = perf_counter()
                payload = line.removeprefix("data:").strip()
                if payload == "[DONE]":
                    done = True
                    trace.done_s = now
                    break
                event = json.loads(payload)
                if "error" in event:
                    raise ValueError(str(event["error"]))
                for choice in event.get("choices", []):
                    ids = choice.get("token_ids")
                    text = choice.get("text") or ""
                    if text:
                        pieces.append(text)
                    if ids:
                        trace.token_events.append((now, len(ids)))
                    elif text:
                        trace.token_source = "text_chunks"
                        trace.token_events.append((now, 1))
                if usage := event.get("usage"):
                    trace.prompt_tokens = usage["prompt_tokens"]
                    trace.output_tokens = usage["completion_tokens"]
        trace.text = "".join(pieces)
        if not done:
            raise ValueError("stream ended before [DONE]")
        if isinstance(request.prompt, list) and trace.prompt_tokens not in (0, len(request.prompt)):
            raise ValueError(
                f"expected {len(request.prompt)} prompt tokens, got {trace.prompt_tokens}"
            )
        if request.ignore_eos:
            received = sum(count for _, count in trace.token_events)
            if trace.token_source == "token_ids":
                if received != trace.output_tokens or received != request.output_tokens:
                    raise ValueError(
                        f"expected {request.output_tokens} output tokens, got {received} IDs "
                        f"and {trace.output_tokens} in server usage"
                    )
            elif trace.output_tokens != request.output_tokens:
                raise ValueError(
                    f"expected {request.output_tokens} output tokens, got {trace.output_tokens}"
                )
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as error:
        trace.error = f"{type(error).__name__}: {error}"
        trace.done_s = perf_counter()
        trace.text = "".join(pieces)
    return trace


async def closed_loop(client, requests: list[Request], concurrency: int, model: str):
    """Keep `concurrency` requests in flight until the queue is empty."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    start = perf_counter()
    queue: asyncio.Queue[Request] = asyncio.Queue()
    for request in requests:
        queue.put_nowait(request)
    traces: list[Trace] = []

    async def worker():
        while True:
            try:
                request = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            traces.append(await stream(client, request, start, model))

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    traces.sort(key=lambda item: item.request_id)
    return start, traces


async def replay(client, requests: list[Request], model: str):
    """Open-loop Poisson replay against a monotonic clock."""
    start = perf_counter()

    async def send(request: Request):
        scheduled = start + request.offset_s
        await asyncio.sleep(max(0.0, scheduled - perf_counter()))
        return await stream(client, request, scheduled, model)

    traces = await asyncio.gather(*(send(request) for request in requests))
    return start, list(traces)


async def token_pool(client, model: str, source_text: str) -> list[int]:
    payload = None
    for path in ("/tokenize", "/v1/tokenize"):
        try:
            response = await client.post(
                path, json={"model": model, "prompt": source_text, "add_special_tokens": False}
            )
            if response.is_success:
                payload = response.json()
                break
        except httpx.HTTPError:
            continue
    pool = []
    if payload:
        pool = list(dict.fromkeys(payload.get("tokens") or payload.get("token_ids") or []))
    if not pool:
        pool = _local_token_pool(model, source_text)
    if not pool:
        raise RuntimeError("The serving tokenizer returned no prompt tokens")
    return pool


def _local_token_pool(model: str, source_text: str) -> list[int]:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return []
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    ids = tokenizer.encode(source_text, add_special_tokens=False)
    return list(dict.fromkeys(ids))
