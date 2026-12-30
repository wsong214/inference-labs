"""Five evaluation policies over one shared tool runtime."""

from __future__ import annotations

import json
import time

from eval.client import ChatClient, ModelTurn
from eval.config import (
    MAX_EXTRA_STEPS,
    MAX_NEW_TOKENS,
    MAX_REACT_STEPS,
)
from eval.tools import TOOL_SCHEMAS, ToolRuntime, format_tool_result
from eval.world import World

ANSWER_FORMAT = (
    "When you finish, reply with exactly these lines:\n"
    "STATUS: answer | clarify | abstain | contradiction\n"
    "FINAL: <canonical answer>\n"
    "CITES: <comma-separated document ids, or empty>\n"
    "Do not invent facts. If the request is underspecified, STATUS must be clarify. "
    "If the corpus cannot answer, STATUS must be abstain. "
    "If documents conflict, STATUS must be contradiction."
)

SYSTEM_TOOLS = (
    "You are a careful analyst for the fictional Cedar Ridge Athletic League. "
    "Use tools when they help. Prefer SQL for counting stats and documents for narrative facts. "
    + ANSWER_FORMAT
)

SYSTEM_CLOSED = (
    "You are answering questions about a fictional league you have never seen. "
    "You have no documents and no database. "
    + ANSWER_FORMAT
)

SYSTEM_STUFFED = (
    "You are a careful analyst for the fictional Cedar Ridge Athletic League. "
    "The full document corpus is in the user message. You have no tools. "
    + ANSWER_FORMAT
)

VERIFIER_PROMPT = (
    "You are a verifier. Read the task, the tool trace, and the draft answer. "
    "Reply with JSON only: {\"accept\": true|false, \"reason\": \"...\"}. "
    "Reject if the draft invents facts, skips a needed tool, ignores a contradiction, "
    "or fails to clarify/abstain when required."
)


def run_policy(
    policy: str,
    task: dict,
    client: ChatClient,
    world: World,
    runtime: ToolRuntime,
    extra_token_budget: int | None = None,
) -> dict:
    started = time.perf_counter()
    if policy == "closed_book":
        trace = _direct(task, client, SYSTEM_CLOSED, stuffed=False, world=world)
    elif policy == "stuffed":
        trace = _direct(task, client, SYSTEM_STUFFED, stuffed=True, world=world)
    elif policy == "react":
        trace = _react(task, client, runtime, max_steps=MAX_REACT_STEPS, token_budget=None)
    elif policy == "react_extra":
        budget = extra_token_budget
        trace = _react(task, client, runtime, max_steps=MAX_EXTRA_STEPS, token_budget=budget)
    elif policy == "verifier_retry":
        trace = _verifier_retry(task, client, runtime)
    else:
        raise ValueError(f"unknown policy {policy}")
    trace["latency_s"] = time.perf_counter() - started
    trace["policy"] = policy
    trace["task_id"] = task["id"]
    trace["category"] = task["category"]
    return trace


def _direct(task, client, system, stuffed: bool, world: World) -> dict:
    user = task["prompt"]
    if stuffed:
        user = f"CORPUS:\n{world.stuffed_corpus()}\n\nQUESTION:\n{task['prompt']}"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    turn = client.complete(messages, tools=None, max_tokens=MAX_NEW_TOKENS)
    return {
        "messages": messages + [{"role": "assistant", "content": turn.content}],
        "output": turn.content,
        "steps": 1,
        "tool_calls": [],
        "input_tokens": turn.input_tokens,
        "output_tokens": turn.output_tokens,
        "model_calls": 1,
        "verifier": None,
    }


def _react(task, client, runtime: ToolRuntime, max_steps: int, token_budget: int | None) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_TOOLS},
        {"role": "user", "content": task["prompt"]},
    ]
    input_tokens = 0
    output_tokens = 0
    model_calls = 0
    output = ""
    for step in range(max_steps):
        if token_budget is not None and (input_tokens + output_tokens) >= token_budget:
            break
        turn = client.complete(messages, tools=TOOL_SCHEMAS, max_tokens=MAX_NEW_TOKENS)
        model_calls += 1
        input_tokens += turn.input_tokens
        output_tokens += turn.output_tokens
        if turn.tool_calls:
            messages.append(_assistant_tool_message(turn))
            for call in turn.tool_calls:
                result = runtime.call(call["name"], call.get("arguments") or {})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id") or f"call-{step}",
                        "content": format_tool_result(result),
                    }
                )
            continue
        output = turn.content
        messages.append({"role": "assistant", "content": output})
        break
    if not output:
        output = "STATUS: abstain\nFINAL: unanswerable\nCITES:\nNOTE: stopped without a final answer"
    return {
        "messages": messages,
        "output": output,
        "steps": model_calls,
        "tool_calls": list(runtime.calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "model_calls": model_calls,
        "verifier": None,
    }


def _verifier_retry(task, client, runtime: ToolRuntime) -> dict:
    first = _react(task, client, runtime, max_steps=MAX_REACT_STEPS, token_budget=None)
    verdict_messages = [
        {"role": "system", "content": VERIFIER_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": task["prompt"],
                    "draft": first["output"],
                    "tools": [
                        {"name": call["name"], "ok": call["ok"], "arguments": call["arguments"]}
                        for call in first["tool_calls"]
                    ],
                }
            ),
        },
    ]
    verdict_turn = client.complete(verdict_messages, tools=None, max_tokens=MAX_NEW_TOKENS)
    accept = _parse_accept(verdict_turn.content)
    trace = dict(first)
    trace["input_tokens"] += verdict_turn.input_tokens
    trace["output_tokens"] += verdict_turn.output_tokens
    trace["model_calls"] += 1
    trace["verifier"] = {"accept": accept, "raw": verdict_turn.content}
    if accept:
        return trace
    retry_runtime_calls_before = len(runtime.calls)
    retry = _react(task, client, runtime, max_steps=MAX_REACT_STEPS, token_budget=None)
    trace["retry"] = retry
    trace["output"] = retry["output"]
    trace["messages"] = retry["messages"]
    trace["tool_calls"] = list(runtime.calls)
    trace["steps"] = first["steps"] + retry["steps"]
    trace["input_tokens"] += retry["input_tokens"]
    trace["output_tokens"] += retry["output_tokens"]
    trace["model_calls"] += retry["model_calls"]
    trace["retried"] = True
    trace["retry_new_tool_calls"] = len(runtime.calls) - retry_runtime_calls_before
    return trace


def _assistant_tool_message(turn: ModelTurn) -> dict:
    return {
        "role": "assistant",
        "content": turn.content or "",
        "tool_calls": [
            {
                "id": call.get("id") or "call",
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call.get("arguments") or {}),
                },
            }
            for call in turn.tool_calls
        ],
    }


def _parse_accept(text: str) -> bool:
    try:
        payload = json.loads(text)
        return bool(payload.get("accept"))
    except json.JSONDecodeError:
        lowered = (text or "").lower()
        if "accept" in lowered and "false" not in lowered and "reject" not in lowered:
            return True
        return False
