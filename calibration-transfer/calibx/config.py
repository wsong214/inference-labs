"""Experiment configuration and presets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace


@dataclass(frozen=True)
class Checkpoint:
    name: str
    repo: str
    revision: str


@dataclass(frozen=True)
class MethodConfig:
    name: str
    kind: str  # "awq" | "w8a8" | "gptq"
    bits: int = 4
    group_size: int = 128
    # awq
    n_grid: int = 20
    search_tokens: int = 2048
    scale_o_proj: bool = False  # reference AWQ skips o_proj under grouped-query attention
    # w8a8
    fmt: str = "int8"  # "int8" | "fp8"
    smooth_alpha: float | None = 0.5  # None disables smoothing
    smooth_groups: tuple[str, ...] = ("qkv", "gate_up")
    weight_granularity: str = "channel"  # "channel" | "tensor"
    observer: str = "max"  # "max" | "mean_seq_max"
    # gptq
    damp: float = 0.01


AWQ = MethodConfig("awq_w4", "awq")
INT8 = MethodConfig("sq_int8", "w8a8", bits=8, fmt="int8", smooth_alpha=0.5)
FP8 = MethodConfig("fp8_static", "w8a8", bits=8, fmt="fp8", smooth_alpha=None, weight_granularity="tensor")
GPTQ = MethodConfig("gptq_w4", "gptq")


@dataclass(frozen=True)
class DecisionConfig:
    abs_tol: float = 0.001  # nats/token
    rel_tol: float = 0.10  # fraction of native KL
    confidence: float = 0.95
    n_boot: int = 2000
    recover_frac: float = 0.25  # share of blocks refreshed in the recovery check
    min_recovery: float = 0.5


@dataclass(frozen=True)
class ExperimentConfig:
    preset: str
    target: str
    sources: tuple[str, ...]  # ordered from nearest to farthest
    checkpoints: tuple[Checkpoint, ...]
    methods: tuple[MethodConfig, ...]
    primary: tuple[str, str]  # (method, source)
    n_fits: int = 4
    calib_tokens_per_domain: int = 8192
    eval_per_domain: int = 64
    onpolicy_per_domain: int = 32
    onpolicy_max_new: int = 256
    max_len: int = 512
    batch_tokens: int = 8192
    local_eval_per_domain: int = 16
    recovery: str = "auto"  # "auto" | "always" | "never"
    n_random_sets: int = 3
    cheap_refit_frac: float = 0.25
    seed: int = 0
    dtype: str = "bfloat16"
    budget_usd: float = 15.0
    usd_per_hour: float = 2.44
    decision: DecisionConfig = field(default_factory=DecisionConfig)

    def checkpoint(self, name: str) -> Checkpoint:
        return next(c for c in self.checkpoints if c.name == name)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


TULU = (
    Checkpoint("base", "unsloth/Meta-Llama-3.1-8B", "e9a141a2091ea561b96483212645a2a05e6f99fc"),
    Checkpoint("sft", "allenai/Llama-3.1-Tulu-3-8B-SFT", "f2a0b46b0cfda21003c6141b1ff837b7e165524d"),
    Checkpoint("dpo", "allenai/Llama-3.1-Tulu-3-8B-DPO", "a7beb67e33ffd01cc87ac3b46cadc1000985b8db"),
    Checkpoint("rlvr", "allenai/Llama-3.1-Tulu-3-8B", "666943798adbde0b1aff34626007e26986a3c107"),
)

PILOT = ExperimentConfig(
    preset="pilot",
    target="rlvr",
    sources=("dpo", "sft", "base"),
    checkpoints=TULU,
    methods=(AWQ, INT8, FP8),
    primary=("awq_w4", "sft"),
)

SMOKE = replace(
    PILOT,
    preset="smoke",
    sources=("sft",),
    n_fits=2,
    calib_tokens_per_domain=1024,
    eval_per_domain=8,
    onpolicy_per_domain=4,
    onpolicy_max_new=64,
    max_len=256,
    local_eval_per_domain=4,
    recovery="always",
    n_random_sets=1,
    budget_usd=2.0,
)

TINY = ExperimentConfig(
    preset="tiny",
    target="t",
    sources=("near", "far"),
    checkpoints=(Checkpoint("t", "tiny", "0"), Checkpoint("near", "tiny", "0.002"), Checkpoint("far", "tiny", "0.3")),
    methods=(
        replace(AWQ, group_size=16, n_grid=6, search_tokens=256),
        INT8,
        FP8,
        replace(GPTQ, group_size=16),
    ),
    primary=("awq_w4", "near"),
    n_fits=3,
    calib_tokens_per_domain=256,
    eval_per_domain=6,
    onpolicy_per_domain=2,
    onpolicy_max_new=8,
    max_len=48,
    batch_tokens=256,
    local_eval_per_domain=3,
    recovery="always",
    n_random_sets=1,
    dtype="float32",
    decision=DecisionConfig(n_boot=200),
)

PRESETS = {"pilot": PILOT, "smoke": SMOKE, "tiny": TINY}


def from_dict(d: dict) -> ExperimentConfig:
    d = dict(d)
    d["sources"] = tuple(d["sources"])
    d["primary"] = tuple(d["primary"])
    d["checkpoints"] = tuple(Checkpoint(**c) for c in d["checkpoints"])
    d["methods"] = tuple(MethodConfig(**{**m, "smooth_groups": tuple(m["smooth_groups"])}) for m in d["methods"])
    d["decision"] = DecisionConfig(**d["decision"])
    return ExperimentConfig(**d)
