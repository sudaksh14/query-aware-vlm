"""Width-elastic Gemma 3n: run any published MatFormer slice of E4B in place, with a different slice for prompt and answer.

A slice = one FFN width per layer (8192 or 16384; 0 = the layer is skipped), from slicing_configs.json. Attention, KV
cache, embeddings and norms are the same for every slice. Skipped layers must lie in the KV-sharing block (layers
20-34 read the KV of layers 18/19 and write none), so every slice writes the same, complete KV cache. That is why the
cache stays usable in both directions here: narrowing AND widening mid-request need no re-prefill (the entries written
by a narrower slice are approximate, not missing). In our Qwen3 models a narrow prefill leaves KV heads missing.

`NestedCtl.set(cfg_prompt, cfg_answer, answer_mask)` applies per token; tests/test_nested.py checks it against
standalone sliced models and against token-by-token decoding.
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

CONFIGS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "slicing_configs.json")))["configs"]


def decode_reads(ffn, h=2048, vocab=262400, kv_layers=20, n_layers=35):
    """Weights read per decoded token (parameters), without per-layer embeddings (table look-ups)."""
    kept = [f for f in ffn if f]
    per = 2 * h * h + 2 * h * 64 + 2 * h * 256                      # q/o, LAuReL, per-layer-input gate/projection
    return (len(kept) * per + sum(3 * h * f for f in kept) + kv_layers * 2 * h * 512   # k/v of the KV-writing layers
            + vocab * h + h * n_layers * 256 + 6 * h * h)           # LM head, PLE projection, AltUp


class NestedCtl:
    def __init__(self, text_model):
        cfg = text_model.config
        self.n = cfg.num_hidden_layers
        self.first_shared = cfg.num_hidden_layers - cfg.num_kv_shared_layers
        self.full = [int(x) for x in cfg.intermediate_size]
        self.a = self.b = self.full
        self.mask = None                                            # [B, T] bool, True = slice b
        for i, layer in enumerate(text_model.layers):
            self._patch(i, layer)

    def set(self, a, b=None, mask=None):
        """All tokens at slice a, or (mask given) tokens with mask True at slice b."""
        for c in (a, b or a):
            assert len(c) == self.n and all(f <= g for f, g in zip(c, self.full)), "bad slice"
            assert all(f or i >= self.first_shared for i, f in enumerate(c)), "a KV-writing layer cannot be skipped"
        self.a, self.b, self.mask = a, b or a, mask

    def _patch(self, i, layer):
        mlp, layer_fwd, ctl = layer.mlp, layer.forward, self

        def ffn(x, f):
            g = F.linear(x, mlp.gate_proj.weight[:f])
            if mlp.activation_sparsity > 0.0:
                g = mlp._gaussian_topk(g)                           # statistics over the slice, as in a sliced model
            return F.linear(mlp.act_fn(g) * F.linear(x, mlp.up_proj.weight[:f]), mlp.down_proj.weight[:, :f])

        def mlp_forward(x):
            fa, fb = ctl.a[i], ctl.b[i]
            if ctl.mask is None or fa == fb:
                return ffn(x, fa)
            if not fa or not fb:                                    # skipped side is overwritten by layer_forward
                return ffn(x, fa or fb)
            return torch.where(ctl.mask[..., None], ffn(x, fb), ffn(x, fa))

        def layer_forward(hidden_states, *args, **kw):
            fa, fb = ctl.a[i], ctl.b[i]
            if (ctl.mask is None and not fa) or (not fa and not fb):
                return (hidden_states,)
            out = layer_fwd(hidden_states, *args, **kw)
            if ctl.mask is None or (fa and fb):
                return out
            skip = ctl.mask if not fb else ~ctl.mask                # hidden_states: [altup, B, T, H]
            return (torch.where(skip[None, ..., None], hidden_states, out[0]),) + tuple(out[1:])

        mlp.forward, layer.forward = mlp_forward, layer_forward
