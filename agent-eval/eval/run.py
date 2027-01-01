"""CLI: python -m eval.run --policy react --limit 20"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from eval.agent import run_policy
from eval.client import MockChatClient, OpenAIChatClient
from eval.config import (
    FALLBACK_CONCURRENCY,
    MODEL_ID,
    MODEL_REVISION,
    N_INJECTION,
    N_PILOT,
    PLANNING_CONCURRENCY,
    POLICIES,
    SEED,
    VLLM_FLAGS,
    VLLM_VERSION,
)
from eval.generate_tasks import load_tasks, write_suite
from eval.grade import grade_task
from eval.metrics import paired_delta, planned_mde, recovery_rate, summarize_policy
from eval.tools import Injection, ToolRuntime
from eval.world import load_world

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Lab 4 agent evaluation harness")
    parser.add_argument("--policy", choices=POLICIES, default="react")
    parser.add_argument("--policies", nargs="+", choices=POLICIES)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--injection", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--out", default=str(ROOT / "runs" / "latest"))
    parser.add_argument("--concurrency", type=int, default=PLANNING_CONCURRENCY)
    parser.add_argument("--mock", action="store_true", help="CPU mock client; not a model result")
    parser.add_argument("--extra-token-budget", type=int, default=0)
    parser.add_argument("--rebuild-suite", action="store_true")
    args = parser.parse_args(argv)

    ensure_suite(rebuild=args.rebuild_suite)
    world = load_world(DATA / "world")
    tasks = load_tasks(DATA / "tasks.jsonl")
    if args.pilot:
        tasks = pilot_tasks(tasks)
    if args.injection:
        tasks = injection_tasks(tasks)
    if args.limit:
        tasks = tasks[: args.limit]

    policies = args.policies or [args.policy]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = MockChatClient() if args.mock else OpenAIChatClient(args.base_url, args.model)
    extra_budget = args.extra_token_budget or None
    if "react_extra" in policies and not extra_budget:
        raise SystemExit(
            "react_extra requires --extra-token-budget from the pilot "
            "(verifier mean tokens, matched to ReAct)."
        )

    all_rows = {}
    policy_wall = {}
    started = time.perf_counter()
    for policy in policies:
        policy_started = time.perf_counter()
        rows = evaluate_policy(
            policy,
            tasks,
            client,
            world,
            concurrency=max(1, args.concurrency),
            extra_token_budget=extra_budget,
            injection=args.injection,
        )
        policy_wall[policy] = time.perf_counter() - policy_started
        all_rows[policy] = rows
        write_jsonl(out / f"traces_{policy}.jsonl", rows)
    wall = time.perf_counter() - started

    summary = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "vllm": VLLM_VERSION,
        "vllm_flags": list(VLLM_FLAGS),
        "mock": args.mock,
        "n_tasks": len(tasks),
        "injection": args.injection,
        "concurrency": args.concurrency,
        "wall_s": wall,
        "extra_token_budget": extra_budget,
        "planned_mde_q25": planned_mde(len(tasks) if not args.pilot else N_PILOT),
        "policies": {},
        "paired": {},
    }
    for policy, rows in all_rows.items():
        summary["policies"][policy] = summarize_policy(rows, wall_s=policy_wall[policy])
        summary["policies"][policy]["wall_s"] = policy_wall[policy]
        if args.injection:
            summary["policies"][policy]["recovery_rate"] = recovery_rate(rows)
    if "react" in all_rows and "verifier_retry" in all_rows:
        summary["paired"]["verifier_minus_react"] = paired_delta(
            all_rows["react"], all_rows["verifier_retry"]
        )
    if "react_extra" in all_rows and "verifier_retry" in all_rows:
        summary["paired"]["verifier_minus_react_extra"] = paired_delta(
            all_rows["react_extra"], all_rows["verifier_retry"]
        )
    if "stuffed" in all_rows and "react" in all_rows:
        summary["paired"]["react_minus_stuffed"] = paired_delta(
            all_rows["stuffed"], all_rows["react"]
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if args.mock:
        print("Mock client: these grades are harness checks, not model results.", file=sys.stderr)
    return 0


def ensure_suite(rebuild: bool = False) -> None:
    tasks_path = DATA / "tasks.jsonl"
    world_path = DATA / "world" / "world.json"
    if rebuild or not tasks_path.exists() or not world_path.exists():
        write_suite(DATA, seed=SEED)


def evaluate_policy(policy, tasks, client, world, concurrency, extra_token_budget, injection):
    rows = [None] * len(tasks)

    def one(index_task):
        index, task = index_task
        inj = injection_for(task) if injection else Injection()
        runtime = ToolRuntime(world, injection=inj)
        trace = run_policy(
            policy,
            task,
            client,
            world,
            runtime,
            extra_token_budget=extra_token_budget,
        )
        grade = grade_task(task, trace["output"], world, injection_active=injection)
        return index, {
            "task": task,
            "trace": _public_trace(trace),
            "grade": grade,
            "injection": inj.__dict__ if injection else None,
        }

    workers = min(concurrency, max(1, len(tasks)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, item) for item in enumerate(tasks)]
        for future in as_completed(futures):
            index, row = future.result()
            rows[index] = row
    return rows


def injection_for(task: dict) -> Injection:
    digest = sum(ord(ch) for ch in task["id"])
    mode = digest % 4
    return Injection(
        empty_search=mode == 0,
        malformed_sql=mode == 1,
        timeout=mode == 2,
        contradictory_doc=mode == 3,
    )


def pilot_tasks(tasks: list[dict]) -> list[dict]:
    chosen = []
    by_cat = {}
    for task in tasks:
        by_cat.setdefault(task["category"], []).append(task)
    for category, group in by_cat.items():
        chosen.extend(group[:3])
    # 21 so far; add one more from the first three categories
    extras = [by_cat[cat][3] for cat in list(by_cat)[:3]]
    chosen.extend(extras)
    return chosen[:N_PILOT]


def extra_budget_from_pilot(summary: dict) -> int:
    """Match ReAct+extra to the pilot verifier+retry mean token count."""
    import math

    policies = summary.get("policies") or {}
    if "react" not in policies or "verifier_retry" not in policies:
        raise ValueError("pilot summary must include react and verifier_retry")
    verifier_mean = float(policies["verifier_retry"]["mean_tokens"])
    react_mean = float(policies["react"]["mean_tokens"])
    extra = verifier_mean - react_mean
    budget = math.ceil(verifier_mean)
    if budget < 1:
        raise ValueError("pilot verifier mean tokens must be positive")
    summary.setdefault("compute_match", {})
    summary["compute_match"] = {
        "react_mean_tokens": react_mean,
        "verifier_mean_tokens": verifier_mean,
        "verifier_minus_react_mean_tokens": extra,
        "extra_token_budget": budget,
    }
    return budget


def injection_tasks(tasks: list[dict]) -> list[dict]:
    # Prefer tool-failure and cascade, then fill from the rest, frozen order.
    preferred = [task for task in tasks if task["category"] in {"tool_failure", "cascade", "sql"}]
    rest = [task for task in tasks if task not in preferred]
    ordered = preferred + rest
    return ordered[:N_INJECTION]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def _public_trace(trace: dict) -> dict:
    keep = {
        "policy",
        "task_id",
        "category",
        "output",
        "steps",
        "tool_calls",
        "input_tokens",
        "output_tokens",
        "model_calls",
        "latency_s",
        "verifier",
        "retried",
        "messages",
    }
    return {key: trace.get(key) for key in keep if key in trace}


if __name__ == "__main__":
    raise SystemExit(main())
