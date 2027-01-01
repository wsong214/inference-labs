"""Pinned revisions, recipes, and hardware choices for Lab 3."""

from __future__ import annotations

# Base model. ChatML is applied at SFT time; do not start from Instruct.
BASE_MODEL = "Qwen/Qwen2.5-7B"
BASE_REVISION = "d149729398750b98c0af14eb82c78cfe92750796"

# Stronger open judge for the pairwise slice. AWQ keeps the judge on one GPU.
JUDGE_MODEL = "Qwen/Qwen2.5-32B-Instruct-AWQ"
JUDGE_REVISION = "5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c"

SFT_DATASET = "allenai/tulu-3-sft-mixture"
SFT_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"

DPO_DATASET = "allenai/ultrafeedback_binarized_cleaned"
DPO_REVISION = "f304ce59671d155273c861746581faa354d8a9af"

IFEVAL_DATASET = "google/IFEval"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"

GSM8K_DATASET = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"

MMLU_DATASET = "cais/mmlu"
MMLU_CONFIG = "all"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"

SEED = 42
MAX_LENGTH = 1024
MAX_PROMPT_LENGTH = 512
MAX_NEW_TOKENS = 1024

SFT_EXAMPLES = 6000
SFT_EXAMPLES_CUT = 4000
DPO_PAIRS = 2000
DPO_PAIRS_CUT = 1500
GSM8K_N = 200
MMLU_PER_SUBJECT = 10
MMLU_PER_SUBJECT_CUT = 5
PAIRWISE_N = 40

# LoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# SFT recipe from the proposal.
SFT_LR = 2e-4
SFT_EPOCHS = 1
SFT_EFFECTIVE_BATCH = 16
SFT_MICROBATCH = 1
SFT_WARMUP_RATIO = 0.03
SFT_MIN_TOK_PER_SEC = 400.0

# DPO. Proposal listed 5e-7 to 1e-6, which is a full-finetune range.
# LoRA DPO on 7B is trained at 5e-6.
DPO_LR = 5e-6
DPO_BETA = 0.1
DPO_EPOCHS = 1
DPO_EFFECTIVE_BATCH = 16
DPO_MICROBATCH = 1
DPO_WARMUP_RATIO = 0.03

# Hardware. L4 workers stayed queued. SFT, DPO, eval, and the judge use L40S.
# L40S has 48 GiB, above the A100-40GB DPO request and the smoke DPO peak of 18.7 GiB.
SFT_GPU = "L40S"
DPO_GPU = "L40S"
EVAL_GPU = "L40S"
JUDGE_GPU = "L40S"
CPU_CORES = 4
MEMORY_MIB = 32768
SCALEDOWN_WINDOW = 10

# Planning rates, GPU + 4 cores + 32 GiB, Modal list prices 30 Dec 2026.
RATE_USD_PER_HOUR = {
    "L4": 0.74 + 4 * 0.0473 + 32 * 0.0080,
    "L40S": 1.99 + 4 * 0.0473 + 32 * 0.0080,
    "A100-40GB": 2.19 + 4 * 0.0473 + 32 * 0.0080,
    "A100-80GB": 2.69 + 8 * 0.0473 + 64 * 0.0080,
    "CPU": 2 * 0.0473 + 8 * 0.0080,
}

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' }}"
    "{% if message['role'] == 'assistant' %}"
    "{% generation %}{{ message['content'] + '<|im_end|>' }}{% endgeneration %}"
    "{% else %}{{ message['content'] + '<|im_end|>' }}{% endif %}"
    "{{ '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{% endif %}"
)

# Sources whose cards are non-commercial or otherwise out of this lab.
BLOCKED_SOURCE_SUBSTRINGS = (
    "no_robots",
    "no-robots",
    "norobots",
)

SYSTEM_PROMPT = "You are a helpful assistant."
