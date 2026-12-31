"""Frozen Lab 4 serving, decoding, and grading settings."""

from __future__ import annotations

MODEL_ID = "Qwen/Qwen3-8B-AWQ"
MODEL_REVISION = "4da05a8edb55c6046cce958586c33b61da07bb79"
VLLM_VERSION = "0.11.2"

# Proposal used 4096 / 192. Those windows are too tight once tool results
# accumulate across a 6-step ReAct loop and a stuffed corpus sits in the prompt.
MAX_MODEL_LEN = 8192
MAX_NEW_TOKENS = 512
MAX_REACT_STEPS = 6
MAX_EXTRA_STEPS = 10
RETRIEVED_CHUNK_TOKENS = 800
TEMPERATURE = 0.0
SEED = 2026
WORLD_SEED = 2026

GPU_MEMORY_UTILIZATION = 0.90
PLANNING_CONCURRENCY = 8
FALLBACK_CONCURRENCY = 4
PREFIX_CACHING = True
ENABLE_THINKING = False

# L40S $1.99/h + 4 physical cores at $0.0473 + 32 GiB at $0.0080.
L40S_ALL_IN_USD_PER_HOUR = 2.44
L4_ALL_IN_USD_PER_HOUR = L40S_ALL_IN_USD_PER_HOUR  # cost helpers still import this name
CPU_CORES = 4
MEMORY_MIB = 32768

N_TASKS = 168
N_PER_CATEGORY = 24
N_PILOT = 24
N_INJECTION = 40
N_HUMAN_LABELS = 50

CATEGORIES = (
    "lookup",
    "multihop",
    "sql",
    "clarify",
    "abstain",
    "tool_failure",
    "cascade",
)

POLICIES = (
    "closed_book",
    "stuffed",
    "react",
    "react_extra",
    "verifier_retry",
)

TOOL_NAMES = ("search_docs", "sql_query", "calculator", "python")

PYTHON_CPU_SECONDS = 2
PYTHON_WALL_SECONDS = 3
# CPython maps more virtual address space than RSS. 256 MiB AS OOMs the interpreter.
PYTHON_MEMORY_BYTES = 1024 * 1024 * 1024
PYTHON_OUTPUT_BYTES = 32 * 1024

SQL_TIMEOUT_SECONDS = 2.0
NUMERIC_ABS_TOL = 0.02
NUMERIC_REL_TOL = 1e-4

VLLM_FLAGS = (
    f"--revision {MODEL_REVISION}",
    "--quantization awq",
    "--dtype float16",
    f"--max-model-len {MAX_MODEL_LEN}",
    f"--gpu-memory-utilization {GPU_MEMORY_UTILIZATION}",
    "--enable-auto-tool-choice",
    "--tool-call-parser hermes",
    "--reasoning-parser qwen3",
    "--enable-prefix-caching",
    f"--max-num-seqs {PLANNING_CONCURRENCY}",
    "--disable-log-requests",
)
