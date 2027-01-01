"""Error metrics for kernel outputs against a float32 reference."""

from __future__ import annotations

import torch


def compare_outputs(got, ref, rel_floor: float = 1e-3) -> dict:
    got_f = got.detach().float().reshape(-1)
    ref_f = ref.detach().float().reshape(-1)
    delta = (got_f - ref_f).abs()
    denom = torch.linalg.vector_norm(got_f) * torch.linalg.vector_norm(ref_f)
    cosine = float((got_f * ref_f).sum() / denom) if float(denom) > 0 else 1.0
    gated = ref_f.abs() >= rel_floor
    if bool(gated.any()):
        max_rel = float((delta[gated] / ref_f[gated].abs()).max())
    else:
        max_rel = None
    return {
        "max_abs_error": float(delta.max()) if delta.numel() else 0.0,
        "rmse": float(torch.sqrt(torch.mean(delta.square()))) if delta.numel() else 0.0,
        "cosine_similarity": cosine,
        "max_rel_error_gated": max_rel,
        "frac_below_rel_floor": float((~gated).float().mean()) if gated.numel() else 0.0,
        "rel_floor": rel_floor,
    }
