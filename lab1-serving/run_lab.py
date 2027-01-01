"""Run Lab 1 phases against one GPU. Measured cells keep CUDA graphs."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import shutil
import sys
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import httpx

from client import GPU, closed_loop, replay, save_jsonl, token_pool
from metrics import cell_metrics, median_repeats, paired_delta_ci
from pins import (
    BF16_MODEL,
    BF16_REVISION,
    CONCURRENCY32_REQUESTS,
    ENFORCE_EAGER,
    SERVING_ALL_IN_USD_PER_HOUR,
    SERVING_GPU,
    PHASE1_REPEATS,
    PHASE2_REPEATS,
    PHASE3_REPEATS,
    PHASE3_REQUESTS,
    PRECISIONS,
    SEED,
    SGLANG_HEALTH_TIMEOUT_S,
    SGLANG_REPEATS,
    SGLANG_SMOKE_REQUESTS,
    SMOKE_REQUESTS,
    SOURCE_TEXT,
    VLLM_VERSION,
)
from quality import load_eval_items, require_quality_complete, run_quality
from server import (
    ServerStartupError,
    engine_env,
    fp8_backend_status,
    free_port,
    parse_kv_log,
    read_vllm_settings,
    require_startup_kv,
    serve_process,
    sglang_command,
    vllm_command,
    wait_healthy,
)
from workloads import (
    mixed_open_loop,
    prefix_requests,
    rag_requests,
    request_count,
    short_requests,
)

ROOT = Path(__file__).resolve().parent
RESULT_FIELDS = [
    "phase",
    "engine",
    "precision",
    "prefix_caching",
    "workload",
    "concurrency",
    "load",
    "repeat",
    "seed",
    "status",
    "note",
    "requests",
    "ok",
    "errors",
    "duration_s",
    "output_tok_s",
    "input_tok_s",
    "requests_s",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "tpot_p50_ms",
    "tpot_p95_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "gpu_peak_mib",
    "usd_per_million_output_tokens",
    "usd_per_million_input_tokens",
    "usd_per_million_requests",
    "goodput_interactive_attainment",
    "goodput_batch_attainment",
    "kv_cache_tokens",
    "max_concurrency_256",
    "cuda_graphs",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".tmp")
    with scratch.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=RESULT_FIELDS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    scratch.replace(path)


def append_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


@contextmanager
def vllm_session(precision: str, prefix_caching: bool, gpu, out: Path, startup_timeout: float):
    executable = shutil.which("vllm")
    if not executable:
        raise RuntimeError("vLLM CLI is missing; install requirements-gpu.txt")
    port = free_port()
    log_path = out / "logs" / f"vllm-{precision}-prefix{int(prefix_caching)}.log"
    cmd = vllm_command(executable, port, precision, prefix_caching)
    if "--enforce-eager" in cmd:
        raise RuntimeError("measured Lab 1 servers must keep CUDA graphs")
    env = engine_env(gpu)
    spec = PRECISIONS[precision]
    with serve_process(cmd, env, log_path) as (proc, started):
        healthy_at = wait_healthy(port, proc, log_path, startup_timeout)
        settings = read_vllm_settings(port, prefix_caching)
        log_text = log_path.read_text(errors="replace")
        kv = parse_kv_log(log_text)
        backend = fp8_backend_status(log_text) if precision == "fp8" else None
        meta = {
            "engine": "vllm",
            "precision": precision,
            "model": spec["model"],
            "revision": spec["revision"],
            "prefix_caching": prefix_caching,
            "cuda_graphs": not ENFORCE_EAGER,
            "cold_start_s": healthy_at - started,
            "settings": {k: v for k, v in settings.items() if k != "raw"},
            "kv": kv,
            "fp8_backend": backend,
            "command": cmd,
            "log": str(log_path),
        }
        if precision == "fp8" and backend and not backend["ok"]:
            raise ServerStartupError(f"FP8 smoke failed: {backend['note']}")
        require_startup_kv(kv)
        yield port, spec["model"], meta


@contextmanager
def sglang_session(prefix_caching: bool, gpu, out: Path, timeout: float):
    port = free_port()
    log_path = out / "logs" / f"sglang-bf16-prefix{int(prefix_caching)}.log"
    cmd = sglang_command(port, BF16_MODEL, BF16_REVISION, prefix_caching)
    env = engine_env(gpu)
    with serve_process(cmd, env, log_path) as (proc, started):
        healthy_at = wait_healthy(port, proc, log_path, timeout)
        log_text = log_path.read_text(errors="replace")
        kv = parse_kv_log(log_text)
        meta = {
            "engine": "sglang",
            "precision": "bf16",
            "model": BF16_MODEL,
            "revision": BF16_REVISION,
            "prefix_caching": prefix_caching,
            "cuda_graphs": True,
            "cold_start_s": healthy_at - started,
            "kv": kv,
            "command": cmd,
            "log": str(log_path),
        }
        try:
            meta["sglang_version"] = version("sglang")
        except PackageNotFoundError:
            meta["sglang_version"] = "unknown"
        yield port, BF16_MODEL, meta


async def warmup(client, model, pool):
    requests = short_requests(4, SEED, pool)
    _, traces = await closed_loop(client, requests, 2, model)
    for trace in traces:
        if trace.error:
            raise RuntimeError(f"warmup failed: {trace.error}")


async def measure_closed(client, model, requests, concurrency, gpu):
    async with gpu.sample() as samples:
        start, traces = await closed_loop(client, requests, concurrency, model)
    metrics = cell_metrics(start, traces, samples, len(requests))
    return metrics, traces, samples


async def measure_open(client, model, requests, gpu):
    async with gpu.sample() as samples:
        start, traces = await replay(client, requests, model)
    metrics = cell_metrics(start, traces, samples, len(requests))
    return metrics, traces, samples


def cell_row(phase, engine, precision, prefix, workload, concurrency, load, repeat, seed, metrics, meta):
    row = {field: None for field in RESULT_FIELDS}
    row.update(
        phase=phase,
        engine=engine,
        precision=precision,
        prefix_caching=prefix,
        workload=workload,
        concurrency=concurrency,
        load=load,
        repeat=repeat,
        seed=seed,
        cuda_graphs=True,
        kv_cache_tokens=(meta.get("kv") or {}).get("kv_cache_tokens"),
        max_concurrency_256=(meta.get("kv") or {}).get("max_concurrency_256"),
    )
    row.update(metrics)
    return row


def pick_winners(rows: list[dict], quality: dict) -> list[str]:
    failed = {
        precision
        for precision, report in quality.items()
        if report.get("gate") == "fail"
    }
    candidates = []
    for precision in PRECISIONS:
        if precision in failed:
            continue
        cells = [
            row
            for row in rows
            if row["phase"] == "phase1"
            and row["precision"] == precision
            and row["workload"] == "short"
            and row["status"] == "measured"
            and row.get("usd_per_million_output_tokens") is not None
        ]
        if not cells:
            continue
        cost = median_repeats(cells, "usd_per_million_output_tokens")
        candidates.append((cost, precision))
    candidates.sort()
    winners = [precision for _, precision in candidates[:2]]
    if len(winners) < 2:
        winners = [precision for precision in PRECISIONS if precision not in failed][:2]
    return winners


def quality_gate(bf16: dict, other: dict) -> dict:
    require_quality_complete(bf16)
    require_quality_complete(other)
    gsm = paired_delta_ci(bf16["gsm8k_strict"], other["gsm8k_strict"])
    mmlu = paired_delta_ci(bf16["mmlu"], other["mmlu"])
    # Full gate: report the CI. Collapse detector thresholds stay available.
    fail = gsm["delta"] < -0.05 or mmlu["delta"] < -0.06
    return {"gsm8k": gsm, "mmlu": mmlu, "gate": "fail" if fail else "pass"}


def choose_open_loop_rates(rows: list[dict], precision: str) -> tuple[float, float]:
    cells = [
        row
        for row in rows
        if row["phase"] == "phase1"
        and row["precision"] == precision
        and row["workload"] == "short"
        and row["concurrency"] == 8
        and row["status"] == "measured"
        and row.get("requests_s")
    ]
    sat = median_repeats(cells, "requests_s") or 4.0
    below = max(0.5, 0.4 * sat)
    knee = max(below + 0.25, 0.85 * sat)
    return below, knee


async def run_precision_block(precision, rows, quality, servers, args, gpu, items):
    print(f"Starting vLLM {precision} prefix=off", flush=True)
    with vllm_session(precision, False, gpu, args.out, args.startup_timeout) as (port, model, meta):
        servers.append(meta)
        append_json(args.out / f"server-vllm-{precision}-off.json", meta)
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=64)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=180, limits=limits, trust_env=False
        ) as client:
            pool = await token_pool(client, model, SOURCE_TEXT)
            await warmup(client, model, pool)
            smoke_reqs = short_requests(SMOKE_REQUESTS, SEED, pool)
            metrics, traces, samples = await measure_closed(client, model, smoke_reqs, 1, gpu)
            save_jsonl(args.out / "traces" / f"phase0.{precision}.jsonl", traces)
            rows.append(cell_row("phase0", "vllm", precision, False, "short", 1, "closed", 1, SEED, metrics, meta))
            write_csv(args.out / "results.csv", rows)
            print(f"  phase0 {precision}: {metrics['status']} tpot_p50={metrics.get('tpot_p50_ms')}", flush=True)
            if metrics["status"] != "measured":
                raise RuntimeError(f"phase 0 failed for {precision}")

            concurrencies = [1, 8]
            kv256 = (meta.get("kv") or {}).get("max_concurrency_256")
            if kv256 is not None and kv256 >= 32:
                concurrencies.append(32)
            for concurrency in concurrencies:
                count = CONCURRENCY32_REQUESTS if concurrency == 32 else request_count(concurrency)
                for workload, builder in (("short", short_requests), ("rag", rag_requests)):
                    if workload == "rag" and concurrency == 32:
                        continue
                    for repeat in range(1, PHASE1_REPEATS + 1):
                        seed = SEED + repeat - 1
                        requests = builder(count, seed, pool)
                        metrics, traces, samples = await measure_closed(
                            client, model, requests, concurrency, gpu
                        )
                        save_jsonl(
                            args.out / "traces" / f"phase1.{precision}.{workload}.c{concurrency}.r{repeat}.jsonl",
                            traces,
                        )
                        rows.append(
                            cell_row(
                                "phase1", "vllm", precision, False, workload, concurrency,
                                "closed", repeat, seed, metrics, meta,
                            )
                        )
                        write_csv(args.out / "results.csv", rows)
                        print(
                            f"  phase1 {precision} {workload} c={concurrency} r={repeat}: {metrics['status']}",
                            flush=True,
                        )

            print(f"  quality {precision}", flush=True)
            graded, traces = await run_quality(client, model, items)
            save_jsonl(args.out / "traces" / f"quality.{precision}.jsonl", traces)
            (args.out / f"quality.{precision}.json").write_text(
                json.dumps({k: v for k, v in graded.items() if k != "details"}, indent=2) + "\n"
            )
            save_jsonl(args.out / f"quality.{precision}.details.jsonl", graded["details"])
            quality[precision] = graded
            write_csv(args.out / "results.csv", rows)
            append_json(
                args.out / "quality_summary.json",
                {
                    name: {
                        "gsm8k_strict_acc": report["gsm8k_strict_acc"],
                        "gsm8k_flexible_acc": report["gsm8k_flexible_acc"],
                        "mmlu_acc": report["mmlu_acc"],
                        "errors": report["errors"],
                    }
                    for name, report in quality.items()
                },
            )
            require_quality_complete(graded)


async def run_phase2(winners, rows, servers, args, gpu):
    for precision in winners:
        for prefix in (False, True):
            print(f"Phase 2 {precision} prefix={prefix}", flush=True)
            with vllm_session(precision, prefix, gpu, args.out, args.startup_timeout) as (port, model, meta):
                servers.append(meta)
                async with httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False
                ) as client:
                    pool = await token_pool(client, model, SOURCE_TEXT)
                    await warmup(client, model, pool)
                    for repeat in range(1, PHASE2_REPEATS + 1):
                        seed = SEED + 100 + repeat
                        requests = prefix_requests(64, seed, pool)
                        metrics, traces, samples = await measure_closed(client, model, requests, 8, gpu)
                        save_jsonl(
                            args.out / "traces" / f"phase2.{precision}.prefix{int(prefix)}.r{repeat}.jsonl",
                            traces,
                        )
                        rows.append(
                            cell_row(
                                "phase2", "vllm", precision, prefix, "prefix", 8,
                                "closed", repeat, seed, metrics, meta,
                            )
                        )
                        write_csv(args.out / "results.csv", rows)


async def run_phase3(precision, rows, servers, args, gpu):
    below, knee = choose_open_loop_rates(rows, precision)
    append_json(args.out / "phase3_rates.json", {"precision": precision, "below": below, "knee": knee})
    print(f"Phase 3 {precision} rates {below:.3f} and {knee:.3f}", flush=True)
    with vllm_session(precision, False, gpu, args.out, args.startup_timeout) as (port, model, meta):
        servers.append(meta)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False
        ) as client:
            pool = await token_pool(client, model, SOURCE_TEXT)
            await warmup(client, model, pool)
            for rate, label in ((below, "below"), (knee, "knee")):
                for repeat in range(1, PHASE3_REPEATS + 1):
                    seed = SEED + 200 + repeat
                    requests = mixed_open_loop(PHASE3_REQUESTS, rate, seed, pool)
                    metrics, traces, samples = await measure_open(client, model, requests, gpu)
                    save_jsonl(
                        args.out / "traces" / f"phase3.{precision}.{label}.r{repeat}.jsonl",
                        traces,
                    )
                    rows.append(
                        cell_row(
                            "phase3", "vllm", precision, False, "mixed", None,
                            label, repeat, seed, metrics, meta,
                        )
                    )
                    write_csv(args.out / "results.csv", rows)


async def run_sglang(rows, servers, args, gpu, vllm_prefix_meta_needed: bool):
    print("SGLang smoke", flush=True)
    smoke_started = perf_counter()
    with sglang_session(False, gpu, args.out, SGLANG_HEALTH_TIMEOUT_S) as (port, model, meta):
        servers.append(meta)
        append_json(args.out / "server-sglang-off.json", meta)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False
        ) as client:
            pool = await token_pool(client, model, SOURCE_TEXT)
            await warmup(client, model, pool)
            requests = short_requests(SGLANG_SMOKE_REQUESTS, SEED, pool)
            metrics, traces, samples = await measure_closed(client, model, requests, 1, gpu)
            save_jsonl(args.out / "traces" / "sglang.smoke.jsonl", traces)
            rows.append(cell_row("phase6", "sglang", "bf16", False, "short", 1, "smoke", 1, SEED, metrics, meta))
            write_csv(args.out / "results.csv", rows)
            if metrics["status"] != "measured":
                raise RuntimeError("SGLang smoke requests failed")
            if perf_counter() - smoke_started > 10 * 60:
                raise RuntimeError("SGLang smoke exceeded 10 minutes")
            for concurrency in (1, 8):
                count = request_count(concurrency)
                for workload, builder in (("short", short_requests), ("rag", rag_requests)):
                    for repeat in range(1, SGLANG_REPEATS + 1):
                        seed = SEED + 300 + repeat
                        reqs = builder(count, seed, pool)
                        metrics, traces, samples = await measure_closed(
                            client, model, reqs, concurrency, gpu
                        )
                        save_jsonl(
                            args.out / "traces" / f"sglang.{workload}.c{concurrency}.r{repeat}.jsonl",
                            traces,
                        )
                        rows.append(
                            cell_row(
                                "phase6", "sglang", "bf16", False, workload, concurrency,
                                "closed", repeat, seed, metrics, meta,
                            )
                        )
                        write_csv(args.out / "results.csv", rows)
    if vllm_prefix_meta_needed:
        print("SGLang shared-prefix cache on", flush=True)
        with sglang_session(True, gpu, args.out, args.startup_timeout) as (port, model, meta):
            servers.append(meta)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False
            ) as client:
                pool = await token_pool(client, model, SOURCE_TEXT)
                await warmup(client, model, pool)
                for repeat in range(1, SGLANG_REPEATS + 1):
                    seed = SEED + 400 + repeat
                    requests = prefix_requests(64, seed, pool)
                    metrics, traces, samples = await measure_closed(client, model, requests, 8, gpu)
                    save_jsonl(args.out / "traces" / f"sglang.prefix.r{repeat}.jsonl", traces)
                    rows.append(
                        cell_row(
                            "phase6", "sglang", "bf16", True, "prefix", 8,
                            "closed", repeat, seed, metrics, meta,
                        )
                    )
                    write_csv(args.out / "results.csv", rows)


async def experiment(args):
    import pynvml as nvml

    nvml.nvmlInit()
    gpu = GPU(nvml, args.gpu)
    rows: list[dict] = []
    servers: list[dict] = []
    quality: dict = {}
    items = load_eval_items()
    started = perf_counter()
    try:
        for precision in PRECISIONS:
            await run_precision_block(precision, rows, quality, servers, args, gpu, items)
        gates = {"bf16": {"gate": "pass", "note": "reference"}}
        for precision in ("fp8", "awq"):
            gates[precision] = quality_gate(quality["bf16"], quality[precision])
        quality_summary = {
            precision: {
                "gsm8k_strict_acc": quality[precision]["gsm8k_strict_acc"],
                "gsm8k_flexible_acc": quality[precision]["gsm8k_flexible_acc"],
                "mmlu_acc": quality[precision]["mmlu_acc"],
                "errors": quality[precision]["errors"],
                **gates[precision],
            }
            for precision in PRECISIONS
        }
        append_json(args.out / "quality_summary.json", quality_summary)
        winners = pick_winners(rows, {k: gates[k] for k in gates})
        append_json(args.out / "winners.json", {"winners": winners})
        await run_phase2(winners, rows, servers, args, gpu)
        phase1_winner = winners[0]
        await run_phase3(phase1_winner, rows, servers, args, gpu)
        # Matching vLLM prefix-on cell for the BF16 engine comparison.
        print("vLLM BF16 shared-prefix cache on", flush=True)
        with vllm_session("bf16", True, gpu, args.out, args.startup_timeout) as (port, model, meta):
            servers.append(meta)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False
            ) as client:
                pool = await token_pool(client, model, SOURCE_TEXT)
                await warmup(client, model, pool)
                for repeat in range(1, SGLANG_REPEATS + 1):
                    seed = SEED + 400 + repeat
                    requests = prefix_requests(64, seed, pool)
                    metrics, traces, samples = await measure_closed(client, model, requests, 8, gpu)
                    save_jsonl(args.out / "traces" / f"vllm.prefix-on.r{repeat}.jsonl", traces)
                    rows.append(
                        cell_row(
                            "phase6", "vllm", "bf16", True, "prefix", 8,
                            "closed", repeat, seed, metrics, meta,
                        )
                    )
                    write_csv(args.out / "results.csv", rows)
        if not args.skip_sglang:
            await run_sglang(rows, servers, args, gpu, True)
        elapsed_h = (perf_counter() - started) / 3600
        summary = {
            "elapsed_h": elapsed_h,
            "estimated_l4_usd": elapsed_h * SERVING_ALL_IN_USD_PER_HOUR,
            "hourly_usd": SERVING_ALL_IN_USD_PER_HOUR,
            "gpu": SERVING_GPU,
            "vllm": VLLM_VERSION,
            "cuda_graphs": True,
            "winners": winners,
            "servers": [
                {k: v for k, v in server.items() if k != "settings" or True}
                for server in servers
            ],
        }
        append_json(args.out / "run.json", summary)
        write_csv(args.out / "results.csv", rows)
        if any(row["status"] == "incomplete" for row in rows):
            raise RuntimeError("some cells were incomplete")
    finally:
        nvml.nvmlShutdown()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--skip-sglang", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} already exists")
    args.out.mkdir(parents=True)
    (args.out / "traces").mkdir()
    (args.out / "logs").mkdir()
    try:
        asyncio.run(experiment(args))
    except (RuntimeError, ServerStartupError, OSError, httpx.HTTPError) as error:
        sys.exit(f"Lab 1 stopped: {error}")


if __name__ == "__main__":
    main()
