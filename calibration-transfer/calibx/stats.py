"""Collect per-group activation statistics from unquantized block inputs."""

from __future__ import annotations

import torch

from .model import Batch, Model
from .types import GROUPS, GroupStats


@torch.no_grad()
def collect_block(model: Model, i: int, hidden: list[torch.Tensor], batches: list[Batch],
                  sample_tokens: int = 0, gram: bool = False, seed: int = 0
                  ) -> tuple[dict[str, GroupStats], list[torch.Tensor]]:
    """Run block i over all batches. Returns stats and the block outputs."""
    total = sum(int(b.lengths.sum()) for b in batches)
    gen = torch.Generator().manual_seed(seed * 1000 + i)
    keep = None
    if sample_tokens:
        keep = torch.zeros(total, dtype=torch.bool)
        keep[torch.randperm(total, generator=gen)[:sample_tokens]] = True
        keep = keep.to(model.device)
    acc = {g: {"sum": 0.0, "seq": [], "sample": [], "gram": 0.0} for g in GROUPS}
    outs, offset = [], 0
    for h, b in zip(hidden, batches):
        n = int(b.lengths.sum())

        def fn(g, x, b=b, n=n, offset=offset):
            a = acc[g]
            xa = x.float().abs()
            a["seq"].append((xa * b.valid[..., None]).amax(1).cpu())
            v = x[b.valid].float()
            a["sum"] = a["sum"] + v.abs().sum(0)
            if keep is not None:
                a["sample"].append(v[keep[offset:offset + n]])
            if gram:
                a["gram"] = a["gram"] + v.T @ v

        with model.capture(i, fn):
            outs.append(model.run_block(i, h, b))
        offset += n
    stats = {}
    for g, a in acc.items():
        seq = torch.cat(a["seq"])
        stats[g] = GroupStats(
            n=total, mean_abs=(a["sum"] / total).cpu(), max_abs=seq.amax(0), seq_max=seq,
            sample=torch.cat(a["sample"]) if keep is not None else None,
            gram=(a["gram"] / total) if gram else None)
    return stats, outs
