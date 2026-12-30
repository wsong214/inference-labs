"""Shared settings for the semester speculative-decoding lab."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DRAFT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
# Same 0.5B pin as kv-cache and llm-serving. 1.5B uses the current Hub commit.
DRAFT_MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TARGET_MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
DEFAULT_REPEATS = 1

# T4 cards in Colab are Turing: float16 is the practical dtype.
# The checkpoints ship bfloat16 weights, which this lab does not use on a T4.
DTYPE_NAME = "float16"

DRAFT_LENGTHS = (2, 4, 8)
PROMPT_GROUPS = ("factual", "reasoning", "code", "awkward")
PROMPTS_PER_MAIN_GROUP = 20

MAX_NEW_TOKENS = 64
WARMUP_NEW_TOKENS = 8
CORRECTNESS_PROMPTS_PER_GROUP = 2

RAW_CSV_PATH = REPO_ROOT / "results" / "raw_runs.csv"
SUMMARY_CSV_PATH = REPO_ROOT / "results" / "summary.csv"
CORRECTNESS_CSV_PATH = REPO_ROOT / "results" / "correctness.csv"
RUN_META_PATH = REPO_ROOT / "results" / "run_meta.json"
FIGURE_PATH = REPO_ROOT / "figures" / "decode_latency.png"
PUBLISHED_RESULTS = REPO_ROOT / "results"
PUBLISHED_FIGURES = REPO_ROOT / "figures"


def new_run_id() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_dir(run_id: str | None = None, publish: bool = False) -> Path:
    if publish:
        return PUBLISHED_RESULTS
    return REPO_ROOT / "runs" / (run_id or new_run_id())

SYSTEM_PROMPT = "You are a helpful assistant."
