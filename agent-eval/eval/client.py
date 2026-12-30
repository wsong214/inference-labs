"""OpenAI-compatible chat client and a scripted mock for CPU tests."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field


@dataclass
class ModelTurn:
    content: str
    tool_calls: list[dict]
    input_tokens: int
    output_tokens: int
    latency_s: float
    raw: dict = field(default_factory=dict)


class ChatClient:
    def complete(self, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> ModelTurn:
        raise NotImplementedError


class OpenAIChatClient(ChatClient):
    def __init__(self, base_url: str, model: str, temperature: float = 0.0):
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")

    def complete(self, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> ModelTurn:
        started = time.perf_counter()
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        response = self.client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - started
        choice = response.choices[0]
        message = choice.message
        tool_calls = []
        for call in message.tool_calls or []:
            arguments = call.function.arguments
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    parsed = {"_raw": arguments}
            else:
                parsed = arguments or {}
            tool_calls.append(
                {"id": call.id, "name": call.function.name, "arguments": parsed}
            )
        content = message.content or ""
        if not tool_calls:
            tool_calls = parse_hermes_tool_calls(content)
        usage = response.usage
        return ModelTurn(
            content=content,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
            raw=response.model_dump() if hasattr(response, "model_dump") else {},
        )


class MockChatClient(ChatClient):
    """Deterministic stand-in. `script` maps a task prompt substring to turns."""

    def __init__(self, turns: list[ModelTurn] | None = None, by_prompt: dict | None = None):
        self.turns = list(turns or [])
        self.by_prompt = by_prompt or {}
        self.calls = 0

    def complete(self, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> ModelTurn:
        self.calls += 1
        prompt = _last_user(messages)
        if prompt in self.by_prompt:
            queue = self.by_prompt[prompt]
            if queue:
                return queue.pop(0)
        if self.turns:
            return self.turns.pop(0)
        return ModelTurn(
            content="STATUS: abstain\nFINAL: unanswerable\nCITES:",
            tool_calls=[],
            input_tokens=8,
            output_tokens=8,
            latency_s=0.0,
        )


def parse_hermes_tool_calls(content: str) -> list[dict]:
    calls = []
    for index, match in enumerate(re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL)):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        arguments = payload.get("arguments") or payload.get("parameters") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {"_raw": arguments}
        if name:
            calls.append({"id": f"hermes-{index}", "name": name, "arguments": arguments})
    return calls


def _last_user(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message.get("content") or ""
    return ""
