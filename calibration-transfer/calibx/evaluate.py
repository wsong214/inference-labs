"""Block-by-block evaluation of a quantized model against an unquantized reference.

The Evaluator walks the transformer one block at a time, building each block's
quantized patch once and applying it to every batch before moving on. Only one
quantized block is resident at a time, which is what lets an 8B model, ~200
sequences of length 512, and a 128k vocab fit on a 48 GB GPU.

Reference final hidden states are kept only at scored positions (hidden indices
``n_prompt-1 .. len-2``). Token metrics are computed in float32 over small token
chunks so a full-vocab logit tensor for the whole eval set never exists.

Cross-checkpoint shift
----------------------
``export_reference()`` returns ``{id: cpu tensor}`` of scored pre-norm hidden
states, as specified. Hidden states alone are not enough for KL when the other
checkpoint's RMSNorm or ``lm_head`` differs (and the base Llama vocab is 128256
while Tulu is 128264). Saving source log-probs is also impractical: 200
sequences × ~256 scored tokens × 128k vocab × 4 bytes is tens of gigabytes.

The practical snapshot is ``store_reference_for_shift()``: scored hidden states
plus cloned CPU copies of the source RMSNorm weight, epsilon, and ``lm_head``.
That bundle is ~1–2 GB for 8B / 128k and remains usable after the source model
has been freed. ``shift_from`` also accepts another live ``Evaluator`` or a
``(hidden_dict, logits_fn)`` pair, so a caller who still has the source model
can avoid cloning the head.

``shift(target_eval, source)`` is the convenience entry point. Passing a live
``Model`` rebuilds a temporary source Evaluator and therefore requires both
models to fit at once; pass a shift bundle when they do not.

When vocabularies differ, both sides are restricted to the common prefix
``min(V_target, V_source)`` and each distribution is renormalized on that
prefix. The compared size is recorded on every returned example as
``vocab_compared`` and on ``Evaluator.shift_meta``.
"""

from __future__ import annotations

import time
from typing import Callable

import torch
import torch.nn.functional as F

from . import methods
from .config import MethodConfig
from .model import Batch, Model, make_batches
from .types import CalibState, Example

# 512 tokens x 128k vocab x 4 bytes = 256 MB per logits tensor.
_LOGIT_CHUNK = 512
_DENOM_EPS = 1e-12


def _sync(device) -> None:
    if not torch.cuda.is_available():
        return
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _scored_bounds(example: Example) -> tuple[int, int]:
    """Hidden indices [start, end) that predict the continuation tokens."""
    return example.n_prompt - 1, len(example.ids) - 1


def _example_metrics(example: Example, n: int, kl: float, flip: float, margin_delta: float) -> dict:
    return {
        "id": example.id,
        "domain": example.domain,
        "n": int(n),
        "kl": float(kl),
        "flip": float(flip),
        "margin_delta": float(margin_delta),
    }


def _apply_rms_norm(h: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm used by shift bundles.

    Llama applies the weight after casting back to the input dtype. Olmo3 keeps
    the multiply in float32. The KL formula itself is unchanged.
    """
    input_dtype = h.dtype
    x = h.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x.to(input_dtype)


def _apply_olmo3_rms_norm(h: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Olmo3 RMSNorm: float32 variance and weight, then cast back."""
    input_dtype = h.dtype
    x = h.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.float() * x).to(input_dtype)


def _bundle_logits_fn(bundle: dict, device) -> tuple[Callable[[torch.Tensor], torch.Tensor], int]:
    weight = bundle["norm_weight"].to(device)
    eps = float(bundle["norm_eps"])
    lm_head = bundle["lm_head"].to(device)
    bias = bundle.get("lm_head_bias")
    if bias is not None:
        bias = bias.to(device)
    vocab = int(bundle.get("vocab_size", lm_head.shape[0]))

    def logits_fn(h: torch.Tensor) -> torch.Tensor:
        h = h.to(device=device)
        apply = _apply_olmo3_rms_norm if bundle.get("rmsnorm") == "olmo3" else _apply_rms_norm
        normed = apply(h, weight.to(dtype=h.dtype), eps)
        return F.linear(normed, lm_head.to(dtype=normed.dtype), None if bias is None else bias.to(dtype=normed.dtype)).float()

    return logits_fn, vocab


def _token_metrics(ref_h, test_h, ref_fn, test_fn, vocab=None, chunk=_LOGIT_CHUNK) -> torch.Tensor:
    """Per-token [kl, flip, margin_delta] for KL(ref || test)."""
    if ref_h.shape[0] != test_h.shape[0]:
        raise ValueError(f"scored length mismatch: {ref_h.shape[0]} vs {test_h.shape[0]}")
    out = []
    for a in range(0, ref_h.shape[0], chunk):
        lr = ref_fn(ref_h[a:a + chunk]).float()
        lt = test_fn(test_h[a:a + chunk]).float().to(lr.device)
        v = min(vocab or lr.shape[-1], lr.shape[-1], lt.shape[-1])
        lr, lt = lr[:, :v], lt[:, :v]
        log_p, log_q = F.log_softmax(lr, -1), F.log_softmax(lt, -1)
        kl = (log_p.exp() * (log_p - log_q)).sum(-1).clamp_min(0.0)
        flip = (lr.argmax(-1) != lt.argmax(-1)).float()
        top2 = lr.topk(2, dim=-1).indices
        mr, mt = lr.gather(-1, top2), lt.gather(-1, top2)
        out.append(torch.stack([kl, flip, (mt[:, 0] - mt[:, 1]) - (mr[:, 0] - mr[:, 1])], 1).cpu())
    return torch.cat(out)


class Evaluator:
    """Unquantized reference plus block-wise quantized evaluation."""

    def __init__(self, model: Model, examples: list[Example], batch_tokens: int, local_ids=()):
        self.model = model
        self.examples = list(examples)
        self.batch_tokens = int(batch_tokens)
        self.local_ids = [str(i) for i in local_ids]
        self._id_to_index = {ex.id: i for i, ex in enumerate(self.examples)}
        missing = [i for i in self.local_ids if i not in self._id_to_index]
        if missing:
            raise ValueError(f"local_ids not in examples: {missing}")
        self.batches = make_batches(self.examples, self.batch_tokens, self.model.device)
        self.shift_meta: dict | None = None
        self._local = None
        # Scored pre-norm hidden states, original example order, CPU.
        self.reference: list[torch.Tensor] = self._unquantized_scored(self.batches)

    @property
    def vocab_size(self) -> int:
        return int(self.model.hf.lm_head.weight.shape[0])

    def _logits_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        model = self.model

        def fn(h: torch.Tensor) -> torch.Tensor:
            return model.logits(h.to(device=model.device, dtype=model.dtype))

        return fn

    def _run_blocks(
        self,
        batches: list[Batch],
        patch_for_block: Callable[[int], object] | None = None,
    ) -> list[torch.Tensor]:
        hs = [self.model.embed(b) for b in batches]
        for i in range(self.model.n_blocks):
            patch = None if patch_for_block is None else patch_for_block(i)
            with self.model.patched(i, patch):
                hs = [self.model.run_block(i, h, b) for h, b in zip(hs, batches)]
        return hs

    def _gather_scored(self, batches: list[Batch], hs: list[torch.Tensor]) -> list[torch.Tensor]:
        out: list[torch.Tensor | None] = [None] * len(self.examples)
        for batch, h in zip(batches, hs):
            for row, ex_i in enumerate(batch.index):
                start, end = _scored_bounds(self.examples[ex_i])
                out[ex_i] = h[row, start:end].detach().to("cpu").contiguous()
        if any(t is None for t in out):
            raise RuntimeError("missing scored hidden states")
        return out  # type: ignore[return-value]

    def _unquantized_scored(self, batches: list[Batch]) -> list[torch.Tensor]:
        hs = self._run_blocks(batches, patch_for_block=None)
        return self._gather_scored(batches, hs)

    def _metrics_against_reference(self, test_hidden, test_logits_fn=None, vocab_compared=None) -> list[dict]:
        ref_fn = self._logits_fn()
        tok = _token_metrics(torch.cat(self.reference), torch.cat(test_hidden), ref_fn,
                             test_logits_fn or ref_fn, vocab_compared)
        rows = []
        for ex, t in zip(self.examples, tok.split([len(h) for h in self.reference])):
            rows.append(_example_metrics(ex, len(t), *t.double().mean(0).tolist()))
        return rows

    def _local_setup(self):
        if self._local is None:
            exs = [self.examples[self._id_to_index[i]] for i in self.local_ids]
            self._local = (exs, make_batches(exs, self.batch_tokens, self.model.device))
        return self._local

    @torch.no_grad()
    def evaluate(
        self,
        cfg: MethodConfig | None = None,
        state: CalibState | None = None,
        quantized: bool = True,
        local: bool = False,
    ) -> dict:
        """Compare a (possibly quantized) pass to the cached unquantized reference.

        ``quantized=False`` and ``cfg=None`` run the unquantized model.
        ``state=None`` with a method config is the calibration-free reference.
        """
        _sync(self.model.device)
        t0 = time.perf_counter()
        apply = cfg is not None

        # One patch at a time: build block i, run every batch, restore, continue.
        hs = [self.model.embed(b) for b in self.batches]
        local_out = None
        if local:
            exs, lb = self._local_setup()
            local_out = torch.empty((len(exs), self.model.n_blocks), device=self.model.device)
            clean = [self.model.embed(b) for b in lb]
        for i in range(self.model.n_blocks):
            patch = methods.build_patch(cfg, self.model, i, state, quantize=quantized) if apply else None
            if local:
                ref = [self.model.run_block(i, h, b) for h, b in zip(clean, lb)]
            with self.model.patched(i, patch):
                hs = [self.model.run_block(i, h, b) for h, b in zip(hs, self.batches)]
                if local:
                    for h, r, b in zip(clean, ref, lb):
                        q = self.model.run_block(i, h, b)
                        for row, j in enumerate(b.index):
                            a, z = _scored_bounds(exs[j])
                            a = max(a, 1) if z > 1 else a  # skip the attention-sink position
                            rr = r[row, a:z].float()
                            num = (q[row, a:z].float() - rr).pow(2).sum()
                            den = (rr - h[row, a:z].float()).pow(2).sum().clamp_min(_DENOM_EPS)
                            local_out[j, i] = num / den
            if local:
                clean = ref
            del patch
        test_hidden = self._gather_scored(self.batches, hs)
        del hs

        rows = self._metrics_against_reference(test_hidden)
        _sync(self.model.device)
        seconds = time.perf_counter() - t0
        return {
            "examples": rows,
            "local": local_out.tolist() if local else None,
            "local_ids": list(self.local_ids),
            "seconds": float(seconds),
        }

    def export_reference(self) -> dict[str, torch.Tensor]:
        """Scored pre-norm hidden states, ``id -> cpu tensor [n_scored, hidden]``."""
        return {ex.id: self.reference[i].detach().cpu().contiguous().clone()
                for i, ex in enumerate(self.examples)}

    def store_reference_for_shift(self) -> dict:
        """CPU snapshot that can score this model after it has been freed.

        Includes scored hidden states and the RMSNorm / lm_head weights needed
        to turn those states into logits. Prefer this over storing log-probs.
        """
        norm = self.model.hf.model.norm
        head = self.model.hf.lm_head
        bias = None if getattr(head, "bias", None) is None else head.bias.detach().cpu().clone()
        eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
        rmsnorm = "olmo3" if type(norm).__name__ == "Olmo3RMSNorm" else "llama"
        return {
            "hidden": self.export_reference(),
            "norm_weight": norm.weight.detach().cpu().clone(),
            "norm_eps": eps,
            "rmsnorm": rmsnorm,
            "lm_head": head.weight.detach().cpu().clone(),
            "lm_head_bias": bias,
            "vocab_size": int(head.weight.shape[0]),
            "hidden_size": int(head.weight.shape[1]),
        }

    def _resolve_other(self, other) -> tuple[dict[str, torch.Tensor], Callable, int]:
        """Return (hidden_by_id, logits_fn, vocab_size) for the comparison model."""
        if isinstance(other, Evaluator):
            return other.export_reference(), other._logits_fn(), other.vocab_size
        if isinstance(other, Model):
            tmp = Evaluator(other, self.examples, self.batch_tokens)
            return tmp.export_reference(), tmp._logits_fn(), tmp.vocab_size
        if callable(other) and not isinstance(other, dict):
            raise TypeError(
                "a bare logits callable is missing hidden states; pass "
                "(hidden_dict, logits_fn) or a shift bundle")
        if isinstance(other, tuple) and len(other) == 2 and callable(other[1]):
            hidden, fn = other
            vocab = int(fn(next(iter(hidden.values()))[:1]).shape[-1])
            return hidden, fn, vocab
        if isinstance(other, dict) and "hidden" in other and "lm_head" in other:
            fn, vocab = _bundle_logits_fn(other, self.model.device)
            return other["hidden"], fn, vocab
        if isinstance(other, dict) and other and all(torch.is_tensor(v) for v in other.values()):
            # Hidden states only: assume this model's head (same checkpoint).
            return other, self._logits_fn(), self.vocab_size
        raise TypeError(f"unsupported shift source: {type(other)!r}")

    @torch.no_grad()
    def shift_from(self, other) -> list[dict]:
        """Same per-example metrics for KL(this reference || other).

        ``other`` may be an ``Evaluator``, a ``store_reference_for_shift``
        bundle, a live ``Model``, a ``{id: hidden}`` dict (same head as this
        model), or ``(hidden_dict, logits_fn)``.
        """
        hidden, logits_fn, vocab_other = self._resolve_other(other)
        vocab_this = self.vocab_size
        vocab_compared = min(vocab_this, vocab_other)
        self.shift_meta = {
            "vocab_this": vocab_this,
            "vocab_other": vocab_other,
            "vocab_compared": vocab_compared,
            "truncated": vocab_compared < vocab_this or vocab_compared < vocab_other,
            "renormalized_prefix": True,
        }
        missing = [ex.id for ex in self.examples if ex.id not in hidden]
        if missing:
            raise KeyError(f"shift source missing example {missing[0]}")
        other_h = [torch.as_tensor(hidden[ex.id]).cpu() for ex in self.examples]
        rows = self._metrics_against_reference(other_h, logits_fn, vocab_compared)
        for row in rows:
            row["vocab_compared"] = int(vocab_compared)
        return rows


@torch.no_grad()
def shift_to(target_bundle: dict, source_eval: Evaluator) -> list[dict]:
    """KL(saved target || live source), so only one model has to be resident."""
    fn, vocab = _bundle_logits_fn(target_bundle, source_eval.model.device)
    v = min(vocab, source_eval.vocab_size)
    ref = torch.cat([target_bundle["hidden"][ex.id] for ex in source_eval.examples])
    tok = _token_metrics(ref, torch.cat(source_eval.reference), fn, source_eval._logits_fn(), v)
    rows = []
    for ex, t in zip(source_eval.examples, tok.split([len(h) for h in source_eval.reference])):
        rows.append({**_example_metrics(ex, len(t), *t.double().mean(0).tolist()), "vocab_compared": v})
    return rows


def shift(target_eval: Evaluator, source) -> list[dict]:
    """KL(target unquantized || source). ``source`` is a Model, Evaluator, or bundle.

    A live ``Model`` requires both checkpoints to be resident. After the source
    has been freed, pass ``store_reference_for_shift()`` from the source Evaluator.
    """
    return target_eval.shift_from(source)


def _alt_batch_tokens(examples: list[Example], batch_tokens: int, device) -> int:
    batches = make_batches(examples, batch_tokens, device)
    if any(len(b.index) > 1 for b in batches):
        return 1
    total = sum(len(e.ids) for e in examples)
    return max(int(batch_tokens) * 2, total, 1)


@torch.no_grad()
def noise_floor(model: Model, examples: list[Example], batch_tokens: int) -> list[dict]:
    """Unquantized metrics comparing two different batch packings."""
    examples = list(examples)
    _sync(model.device)
    primary = Evaluator(model, examples, batch_tokens)
    alt_tokens = _alt_batch_tokens(examples, batch_tokens, model.device)
    alt_batches = make_batches(examples, alt_tokens, model.device)
    alt_hidden = primary._unquantized_scored(alt_batches)
    rows = primary._metrics_against_reference(alt_hidden)
    _sync(model.device)
    return rows
