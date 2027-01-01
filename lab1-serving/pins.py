"""Pinned Lab 1 models, flags, SLOs, and planning rates."""

from __future__ import annotations

SEED = 2026
VLLM_VERSION = "0.11.2"
SGLANG_IMAGE = "lmsysorg/sglang:v0.5.12.post1-cu130"

BF16_MODEL = "Qwen/Qwen2.5-7B-Instruct"
BF16_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
FP8_MODEL = "RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic"
FP8_REVISION = "ac476eaa998e2828f703e2be7d2a36f4cdfa2d4a"
AWQ_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
AWQ_REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"

PRECISIONS = {
    "bf16": {
        "model": BF16_MODEL,
        "revision": BF16_REVISION,
        "dtype": "bfloat16",
        "quantization": None,
    },
    "fp8": {
        "model": FP8_MODEL,
        "revision": FP8_REVISION,
        "dtype": "auto",
        "quantization": None,
    },
    "awq": {
        "model": AWQ_MODEL,
        "revision": AWQ_REVISION,
        "dtype": "auto",
        "quantization": "awq",
    },
}

MAX_MODEL_LEN = 8192
GPU_MEMORY_UTILIZATION = 0.90
SGLANG_MEM_FRACTION = 0.88
MAX_NUM_SEQS = 32
MAX_NUM_BATCHED_TOKENS = 8192
TENSOR_PARALLEL = 1

# Measured cells keep CUDA graphs. Do not pass --enforce-eager.
ENFORCE_EAGER = False

# Serving GPU: L4 workers stayed queued. All serving cells use one L40S
# (Ada, native FP8). Quantization gpu-small stays on the existing T4 job.
SERVING_GPU = "L40S"
# Local planning rate: L40S $1.99/h + 4 cores + 32 GiB.
SERVING_ALL_IN_USD_PER_HOUR = 2.44
L4_ALL_IN_USD_PER_HOUR = SERVING_ALL_IN_USD_PER_HOUR  # cost helpers still import this name
T4_ALL_IN_USD_PER_HOUR = 0.76
CPU_CACHE_USD_PER_HOUR = 0.16

L4_CPU = 4
L4_MEMORY_MIB = 32768
T4_CPU = 2
T4_MEMORY_MIB = 16384

SHORT_INPUT = 128
SHORT_OUTPUT = 128
RAG_INPUT = 2000
RAG_OUTPUT = 256
PREFIX_TOKENS = 2000
PREFIX_TAIL = 128
PREFIX_OUTPUT = 128

SMOKE_REQUESTS = 8
CONCURRENCY1_REQUESTS = 32
CONCURRENCY8_REQUESTS = 64
CONCURRENCY32_REQUESTS = 96
PHASE1_REPEATS = 3
PHASE2_REPEATS = 3
PHASE3_REPEATS = 3
PHASE3_REQUESTS = 150
SGLANG_REPEATS = 2
SGLANG_SMOKE_REQUESTS = 8
SGLANG_HEALTH_TIMEOUT_S = 8 * 60
SGLANG_SMOKE_BUDGET_S = 10 * 60

GSM8K_N = 500
MMLU_N = 1000
GSM8K_MAX_TOKENS = 512
MMLU_MAX_TOKENS = 16
QUALITY_CONCURRENCY = 8

# Frozen eval draws. Revisions are Hub commit hashes; item-id hashes live in eval_manifest.json.
GSM8K_DATASET = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_SPLIT = "test"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MMLU_DATASET = "cais/mmlu"
MMLU_CONFIG = "all"
MMLU_SPLIT = "test"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"

# Frozen before the grid. Recomputed for L40S from published Qwen2.5-7B
# vLLM numbers: BF16 c=1 TPOT ~21 ms, FP8 c=1 ~14 ms. Interactive TPOT 25 ms
# is tight for BF16 and reachable for FP8. Batch TPOT 40 ms is reachable for
# BF16 at moderate concurrency. TTFT stays close to the L4 profiles because
# the original TTFT bars were already loose relative to L40S prefill.
GOODPUT_PROFILES = {
    "interactive": {"short": (500, 25), "rag": (2000, 25), "prefix": (2000, 25)},
    "batch": {"short": (2000, 40), "rag": (8000, 40), "prefix": (8000, 40)},
}

SOURCE_TEXT = """The lab notebook records one experiment at a time. A server receives
requests from several clients. Some requests include lengthy documents, while others
contain only a short question. The scheduler assigns work to each batch. A batch can
include prompt processing and the generation of new tokens. The graphics processor
keeps model weights and attention state in memory. Each experiment records the time
of arrival, the first result, and the last result. Compare two runs at the same
arrival rate. Keep the model, hardware, and generated sequence length fixed.
If a measurement changes, check whether the queue grew or whether individual
requests took longer to make progress. Repeat the experiment to see how much of
the effect is visible across runs. Record the software version and settings."""

QWEN_CHAT_TEMPLATE = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\n{prompt}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
