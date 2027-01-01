"""Block-by-block execution of a Llama-style model with swappable quantized blocks."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from .config import Checkpoint
from .types import GROUPS, Example


@dataclass
class BlockPatch:
    """Effective weights in original coordinates and optional input transforms per group."""

    weights: dict[str, torch.Tensor]  # linear name -> [out, in]
    act: dict[str, Callable[[torch.Tensor], torch.Tensor]]


@dataclass
class Batch:
    index: list[int]  # positions in the example list
    ids: torch.Tensor  # [B, L] right-padded
    lengths: torch.Tensor  # [B]
    valid: torch.Tensor  # [B, L] bool
    kwargs: dict
    layer_kwargs: list[dict] | None = None


def make_batches(examples: list[Example], batch_tokens: int, device) -> list[Batch]:
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].ids))
    chunks, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(examples[i].ids) > batch_tokens:
            chunks.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    out = []
    for idx in chunks:
        lens = torch.tensor([len(examples[i].ids) for i in idx], device=device)
        ids = torch.zeros(len(idx), int(lens.max()), dtype=torch.long, device=device)
        for r, i in enumerate(idx):
            ids[r, : len(examples[i].ids)] = torch.tensor(examples[i].ids, device=device)
        # Right padding cannot affect earlier positions under causal attention.
        valid = torch.arange(ids.shape[1], device=device)[None] < lens[:, None]
        out.append(Batch(idx, ids, lens, valid, {}))
    return out


class _Stop(Exception):
    pass


class Model:
    def __init__(self, hf: nn.Module):
        self.hf = hf.eval().requires_grad_(False)
        self.hf.config.use_cache = False
        self.layers = list(hf.model.layers)

    @property
    def n_blocks(self) -> int:
        return len(self.layers)

    @property
    def device(self):
        return self.hf.lm_head.weight.device

    @property
    def dtype(self):
        return self.hf.lm_head.weight.dtype

    def layer_types(self) -> list[str]:
        types = getattr(self.hf.config, "layer_types", None)
        if types:
            return [str(t) for t in types]
        return ["full_attention"] * self.n_blocks

    def linears(self, i: int) -> dict[str, nn.Linear]:
        missing = []
        out = {}
        for names in GROUPS.values():
            for n in names:
                try:
                    out[n] = self.layers[i].get_submodule(n)
                except AttributeError:
                    missing.append(n)
        if missing:
            raise AttributeError(f"block {i} is missing modules {missing}")
        return out

    def group_weights(self, i: int, group: str) -> dict[str, torch.Tensor]:
        return {n: self.layers[i].get_submodule(n).weight.data for n in GROUPS[group]}

    @torch.no_grad()
    def embed(self, batch: Batch) -> torch.Tensor:
        """Return block-0 inputs and record per-block kwargs.

        Llama-style models reuse one mask. Olmo3 builds a separate sliding-window
        or full-attention mask and RoPE pair for each layer, so every block keeps
        the kwargs captured from a full unquantized forward.
        """
        caught: list[tuple[torch.Tensor, dict] | None] = [None] * self.n_blocks

        def make_hook(i: int):
            def pre(mod, args, kwargs):
                hidden = args[0] if args else kwargs["hidden_states"]
                caught[i] = (hidden, {k: v for k, v in kwargs.items() if k != "hidden_states"})
            return pre

        hooks = [
            layer.register_forward_pre_hook(make_hook(i), with_kwargs=True)
            for i, layer in enumerate(self.layers)
        ]
        try:
            self.hf.model(input_ids=batch.ids, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        if any(item is None for item in caught):
            raise RuntimeError("failed to capture per-block forward kwargs")
        batch.layer_kwargs = [item[1] for item in caught]  # type: ignore[index]
        batch.kwargs = batch.layer_kwargs[0]
        return caught[0][0]  # type: ignore[index]

    @torch.no_grad()
    def run_block(self, i: int, h: torch.Tensor, batch: Batch) -> torch.Tensor:
        kwargs = batch.layer_kwargs[i] if batch.layer_kwargs is not None else batch.kwargs
        out = self.layers[i](h, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Logits in float32 from last-block outputs."""
        return self.hf.lm_head(self.hf.model.norm(h)).float()

    @contextmanager
    def capture(self, i: int, fn: Callable[[str, torch.Tensor], None]):
        """Call fn(group, x) on each group's input inside block i."""
        hooks = [
            self.layers[i].get_submodule(names[0]).register_forward_pre_hook(
                lambda m, a, g=g: fn(g, a[0]))
            for g, names in GROUPS.items()
        ]
        try:
            yield
        finally:
            for h in hooks:
                h.remove()

    @contextmanager
    def patched(self, i: int, patch: BlockPatch | None):
        """Temporarily install a quantized block. The originals are restored on exit."""
        if patch is None:
            yield
            return
        saved, hooks = [], []
        try:
            for n, w in patch.weights.items():
                lin = self.layers[i].get_submodule(n)
                saved.append((lin, lin.weight.data))
                lin.weight.data = w.to(device=lin.weight.device, dtype=lin.weight.dtype)
            for g, fn in patch.act.items():
                for n in GROUPS[g]:
                    hooks.append(self.layers[i].get_submodule(n).register_forward_pre_hook(
                        lambda m, a, fn=fn: (fn(a[0]).to(a[0].dtype),)))
            yield
        finally:
            for h in hooks:
                h.remove()
            for lin, w in saved:
                lin.weight.data = w


def tiny_model(drift: float = 0.0, seed: int = 0, n_blocks: int = 8) -> Model:
    """Random Llama for offline tests. `drift` is the relative size of a fixed perturbation."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=n_blocks,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      initializer_range=0.08, attn_implementation="sdpa", tie_word_embeddings=False)
    hf = LlamaForCausalLM(cfg)
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        # A few large input channels so that calibration has something to find.
        boost = torch.ones(64)
        boost[:3] = 8.0
        hf.model.embed_tokens.weight *= boost * 4
        for layer in hf.model.layers:
            layer.input_layernorm.weight *= boost
            layer.post_attention_layernorm.weight *= boost
        if drift:
            for name, p in hf.named_parameters():
                noise = torch.randn(p.shape, generator=gen)
                if p.dim() == 2:
                    depth = int(name.split(".")[2]) if ".layers." in name else 0
                    scale = drift * (0.5 + depth / n_blocks)
                    p += noise / noise.norm() * p.norm() * scale
    return Model(hf)


def tiny_olmo3_model(seed: int = 0, n_blocks: int = 4) -> Model:
    """Random Olmo3 for offline architecture checks. Mixes sliding and full attention."""
    from transformers import Olmo3Config, Olmo3ForCausalLM

    torch.manual_seed(seed)
    cfg = Olmo3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=n_blocks,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        sliding_window=16,
        pad_token_id=0,
        eos_token_id=1,
        attn_implementation="sdpa",
        tie_word_embeddings=False,
    )
    return Model(Olmo3ForCausalLM(cfg))


def load_model(ckpt: Checkpoint, dtype: str, device: str) -> Model:
    if ckpt.repo == "tiny":
        return tiny_model(float(ckpt.revision))
    from transformers import AutoModelForCausalLM

    return Model(AutoModelForCausalLM.from_pretrained(
        ckpt.repo, revision=ckpt.revision, dtype=getattr(torch, dtype), device_map=device,
        attn_implementation="sdpa", use_safetensors=True))
