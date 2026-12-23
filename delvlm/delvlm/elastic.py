"""Per-token LLM width for Qwen3-style decoders (training path) and exact sliced views (inference path).

Width w keeps, in every layer:
  * the first round(n_q * w) query heads, i.e. the first round(n_kv * w) whole GQA groups;
  * the first round(d_ff * w) FFN units.
Hidden size, embeddings, norms, q/k RMSNorm (per head) and the LM head stay full (plan, Deliverable 2).
After importance reordering (`reorder.py`) "first" means "most important".

Training: one teacher-forced pass with a per-token width. Two forward pre-hooks zero
  * the inputs of `o_proj` belonging to inactive query heads of that token, and
  * the inputs of `down_proj` belonging to inactive FFN units of that token.
That is exactly the sliced computation for that token. Keys and values of inactive KV groups are still
computed for a narrow token, but no head that is active at that token or at any later, not-wider token
reads them, as long as width never increases along the sequence after the first narrow token (narrowing
is free, widening needs a re-prefill). `check_monotone` enforces that rule. tests/test_width_equivalence.py
checks masked training logits against sliced prefill-plus-decode inference.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class WidthSpec:
    n_q: int
    n_kv: int
    head_dim: int
    d_ff: int

    @property
    def q_per_kv(self) -> int:
        return self.n_q // self.n_kv

    def heads(self, w: float) -> int:
        # whole GQA groups when there are several KV heads; single-KV models (Gemma 3) slice query heads only
        if self.n_kv > 1:
            return self.groups(w) * self.q_per_kv
        return max(1, int(round(self.n_q * w)))

    def groups(self, w: float) -> int:
        if self.n_kv > 1:
            return max(1, int(round(self.n_kv * w)))
        return 1

    def ffn(self, w: float) -> int:
        return max(1, int(round(self.d_ff * w)))

    @staticmethod
    def from_config(cfg) -> "WidthSpec":
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        return WidthSpec(cfg.num_attention_heads, cfg.num_key_value_heads, hd, cfg.intermediate_size)


def _decoder_layers(llm: nn.Module):
    base = llm.model if hasattr(llm, "model") else llm
    return base.layers


class TokenWidthController:
    """Installs the two pre-hooks per layer. Set `widths` ([B, T] float in (0, 1]) before a forward;
    None (or all ones) means full width and the hooks are no-ops."""

    def __init__(self, llm: nn.Module):
        cfg = llm.config
        self.spec = WidthSpec.from_config(cfg)
        self.widths: Optional[torch.Tensor] = None
        # which sub-blocks a narrow width narrows; training and deployment use both. A subset is a diagnostic
        # (attribution of the quality loss: heads-only vs FFN-only narrowing, EXPERIMENT_LOG 2026-12-17).
        self.axes = frozenset({"attn", "ffn"})
        # layers a narrow width narrows (None = all, as in training and deployment); a range is the layer-sensitivity
        # diagnostic (EXPERIMENT_LOG 2026-12-23).
        self.layers: Optional[range] = None
        self._layer_of = {}
        self._cache = {}
        self._handles = []
        for i, layer in enumerate(_decoder_layers(llm)):
            self._layer_of[layer.self_attn.o_proj] = self._layer_of[layer.mlp.down_proj] = i
            self._handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self._attn_hook))
            self._handles.append(layer.mlp.down_proj.register_forward_pre_hook(self._ffn_hook))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextmanager
    def width(self, widths: Optional[torch.Tensor]):
        """Set the per-token widths for the next forward. They deliberately stay active after the block: activation
        checkpointing re-runs each layer during backward, and the recomputation must see the same masks
        (otherwise torch.utils.checkpoint raises "different number of tensors saved"). Every forward sets its own
        widths (None = full), so do not run two differently-masked forwards of one model before a backward."""
        self.widths = widths
        self._cache = {}
        yield

    def _masks(self, x: torch.Tensor):
        """Return (head_mask [B,T,n_q*hd], ffn_mask [B,T,d_ff]) for the current widths, cached per forward."""
        w = self.widths
        key = (x.device, x.dtype, w.data_ptr(), tuple(w.shape))
        if key not in self._cache:
            s = self.spec
            w = w.to(x.device, torch.float32)
            if s.n_kv > 1:
                n_heads = torch.clamp(torch.round(s.n_kv * w), min=1) * s.q_per_kv
            else:
                n_heads = torch.clamp(torch.round(s.n_q * w), min=1)
            n_ff = torch.clamp(torch.round(s.d_ff * w), min=1)
            h_idx = torch.arange(s.n_q, device=x.device)
            head_mask = (h_idx[None, None, :] < n_heads[..., None]).to(x.dtype)
            head_mask = head_mask.repeat_interleave(s.head_dim, dim=-1)
            f_idx = torch.arange(s.d_ff, device=x.device)
            ffn_mask = (f_idx[None, None, :] < n_ff[..., None]).to(x.dtype)
            self._cache = {key: (head_mask, ffn_mask)}
        return self._cache[key]

    def _active(self, x):
        return self.widths is not None and x.dim() == 3 and self.widths.shape == x.shape[:2]

    def _narrows(self, module, axis):
        return axis in self.axes and (self.layers is None or self._layer_of[module] in self.layers)

    def _attn_hook(self, module, args):
        x = args[0]
        if not self._narrows(module, "attn") or not self._active(x):
            return None
        return (x * self._masks(x)[0],) + tuple(args[1:])

    def _ffn_hook(self, module, args):
        x = args[0]
        if not self._narrows(module, "ffn") or not self._active(x):
            return None
        return (x * self._masks(x)[1],) + tuple(args[1:])


def check_monotone(widths: torch.Tensor, prefill_len: torch.Tensor) -> None:
    """After each sequence's prefill, width may only stay or shrink (raises otherwise)."""
    for b in range(widths.shape[0]):
        tail = widths[b, int(prefill_len[b]):]
        if tail.numel() > 1 and bool((tail[1:] > tail[:-1] + 1e-6).any()):
            raise ValueError("width increases during decode; widening needs a re-prefill")


# ----------------------------------------------------------------------------- sliced inference views


@torch.no_grad()
def sliced_copy(llm: nn.Module, w: float) -> nn.Module:
    """A standalone model holding the width-w slice (for the equivalence test and the runtime).
    The runtime uses zero-copy views of the reordered, transposed weights instead; values are identical."""
    import copy
    spec = WidthSpec.from_config(llm.config)
    g, h, f = spec.groups(w), spec.heads(w), spec.ffn(w)
    cfg = copy.deepcopy(llm.config)
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size = h, g, f
    cfg.head_dim = spec.head_dim
    small = type(llm)(cfg).to(next(llm.parameters()).device, next(llm.parameters()).dtype).eval()
    sd, out = llm.state_dict(), {}
    hd = spec.head_dim
    for k, v in sd.items():
        if k.endswith("self_attn.q_proj.weight"):
            v = v[: h * hd]
        elif k.endswith("self_attn.q_proj.bias"):
            v = v[: h * hd]
        elif k.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.k_proj.bias",
                         "self_attn.v_proj.bias")):
            v = v[: g * hd]
        elif k.endswith("self_attn.o_proj.weight"):
            v = v[:, : h * hd]
        elif k.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")):
            v = v[:f]
        elif k.endswith("mlp.down_proj.weight"):
            v = v[:, :f]
        out[k] = v.clone()
    small.load_state_dict(out, strict=True)
    return small


def slice_kv_cache_(cache, w: float, spec: WidthSpec):
    """Keep the first groups(w) KV heads of every layer of a DynamicCache (in place)."""
    g = spec.groups(w)
    if hasattr(cache, "layers"):  # transformers >= 4.56
        for layer in cache.layers:
            layer.keys = layer.keys[:, :g].contiguous()
            layer.values = layer.values[:, :g].contiguous()
    else:
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i][:, :g].contiguous()
            cache.value_cache[i] = cache.value_cache[i][:, :g].contiguous()
    return cache
