"""Shared data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

# Linear layers that read the same input share calibration state.
GROUPS: dict[str, tuple[str, ...]] = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o": ("self_attn.o_proj",),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}


@dataclass(frozen=True)
class Example:
    id: str
    domain: str  # "math" | "chat" | "onpolicy_math" | "onpolicy_chat"
    ids: tuple[int, ...]
    n_prompt: int  # tokens before the scored continuation; >= 1

    def __post_init__(self):
        if not 1 <= self.n_prompt < len(self.ids):
            raise ValueError(f"{self.id}: n_prompt={self.n_prompt} invalid for length {len(self.ids)}")

    @property
    def n_scored(self) -> int:
        return len(self.ids) - self.n_prompt


@dataclass
class Dataset:
    calib: list[list[Example]]  # one disjoint list per fit
    eval: list[Example]


@dataclass
class GroupStats:
    """Activation statistics at one group's input, over valid calibration tokens."""

    n: int
    mean_abs: torch.Tensor  # [C] float32
    max_abs: torch.Tensor  # [C] float32
    seq_max: torch.Tensor  # [S, C] float32, per-sequence channel max
    sample: torch.Tensor | None = None  # [T, C] subsampled tokens
    gram: torch.Tensor | None = None  # [C, C] float32 mean outer product


@dataclass
class CalibState:
    """Fitted calibration state. blocks[i][group] maps names to CPU float32 tensors.

    Keys by method:
      awq:  scale [C], alpha [], curve [n_grid]
      w8a8: scale [C] (ones if unsmoothed), act_max [] in smoothed coordinates
      gptq: gram [C, C]
    """

    method: str
    source: str
    fit: int
    blocks: list[dict[str, dict[str, torch.Tensor]]]
    meta: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(self.__dict__, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "CalibState":
        return cls(**torch.load(path, map_location="cpu", weights_only=True))

    def hybrid(self, other: "CalibState", refresh: set[int]) -> "CalibState":
        """Copy of self with the listed blocks taken from other."""
        if self.method != other.method or len(self.blocks) != len(other.blocks):
            raise ValueError("incompatible states")
        blocks = [other.blocks[i] if i in refresh else b for i, b in enumerate(self.blocks)]
        return CalibState(self.method, f"{self.source}+{other.source}", self.fit, blocks, {"refresh": sorted(refresh)})
