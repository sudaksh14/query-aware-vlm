"""Masked per-token-width training pass == sliced prefill (full width) + narrow decode (plan, Deliverable 2).

A tiny random Qwen3 (and a Gemma-3-like single-KV config) runs:
  A) one teacher-forced pass, tokens [0, P) at width 1 and tokens [P, T) at width w_d (TokenWidthController);
  B) full-width prefill of [0, P), KV cache sliced to the first groups(w_d) heads, then token-by-token decode of
     [P, T) with the standalone width-w_d model (elastic.sliced_copy).
Logits at positions P-1 .. T-1 must match. Also checks uniform narrow (prefill and decode at w) against the sliced
model run on the whole sequence, and that check_monotone rejects widening.
"""
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from delvlm.elastic import TokenWidthController, WidthSpec, check_monotone, slice_kv_cache_, sliced_copy

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def tiny_qwen3(n_q=8, n_kv=4):
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                      num_attention_heads=n_q, num_key_value_heads=n_kv, head_dim=16,
                      max_position_embeddings=128, tie_word_embeddings=True)
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).to(DEV, torch.float32).eval()


@torch.no_grad()
@pytest.mark.parametrize("n_q,n_kv", [(8, 4), (4, 1)])
@pytest.mark.parametrize("w_d", [0.25, 0.5, 0.75])
def test_asymmetric_equivalence(n_q, n_kv, w_d):
    m = tiny_qwen3(n_q, n_kv)
    ctl = TokenWidthController(m)
    T, P = 20, 12
    ids = torch.randint(0, 97, (1, T), device=DEV)
    widths = torch.ones(1, T, device=DEV); widths[:, P:] = w_d
    check_monotone(widths, torch.tensor([P]))
    with ctl.width(widths):
        la = m(ids).logits[0]
    # B: prefill at full width, slice cache, narrow decode with the standalone sliced model
    ctl.remove()
    out = m(ids[:, :P], use_cache=True)
    lb = [out.logits[0, -1]]
    cache = slice_kv_cache_(out.past_key_values, w_d, WidthSpec.from_config(m.config))
    small = sliced_copy(m, w_d)
    for t in range(P, T):
        o = small(ids[:, t:t + 1], past_key_values=cache, use_cache=True,
                  cache_position=torch.tensor([t], device=DEV))
        cache = o.past_key_values
        lb.append(o.logits[0, -1])
    lb = torch.stack(lb)
    torch.testing.assert_close(la[P - 1:], lb, atol=1e-4, rtol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("w", [0.25, 0.5, 1.0])
def test_uniform_equivalence(w):
    m = tiny_qwen3()
    ctl = TokenWidthController(m)
    ids = torch.randint(0, 97, (2, 16), device=DEV)
    with ctl.width(torch.full((2, 16), w, device=DEV)):
        la = m(ids).logits
    ctl.remove()
    lb = sliced_copy(m, w)(ids).logits
    torch.testing.assert_close(la, lb, atol=1e-4, rtol=1e-4)


def test_monotone_rejects_widening():
    w = torch.tensor([[1, 1, 0.5, 0.75]])
    with pytest.raises(ValueError):
        check_monotone(w, torch.tensor([2]))


@torch.no_grad()
@pytest.mark.parametrize("axes", [("ffn",), ("attn",)])
def test_single_axis_masking(axes):
    """Diagnostic axes subset: narrowing one axis == zeroing exactly that axis' inactive weight columns
    (o_proj columns of inactive query heads, or down_proj columns of inactive FFN units), other axis full."""
    m = tiny_qwen3()
    spec = WidthSpec.from_config(m.config)
    ctl = TokenWidthController(m)
    ctl.axes = frozenset(axes)
    ids = torch.randint(0, 97, (2, 12), device=DEV)
    w = 0.5
    with ctl.width(torch.full(ids.shape, w, device=DEV)):
        got = m(ids).logits
    ctl.remove()
    ref = tiny_qwen3()
    for layer in ref.model.layers:
        if "attn" in axes:
            layer.self_attn.o_proj.weight[:, spec.heads(w) * spec.head_dim:] = 0
        if "ffn" in axes:
            layer.mlp.down_proj.weight[:, spec.ffn(w):] = 0
    assert torch.allclose(got, ref(ids).logits, atol=1e-5)


@torch.no_grad()
def test_layer_range_masking():
    """Layer-sensitivity diagnostic: narrowing only layer 1 == zeroing the inactive columns of layer 1 only."""
    m = tiny_qwen3()
    spec = WidthSpec.from_config(m.config)
    ctl = TokenWidthController(m)
    ctl.layers = range(1, 2)
    ids = torch.randint(0, 97, (2, 12), device=DEV)
    with ctl.width(torch.full(ids.shape, 0.5, device=DEV)):
        got = m(ids).logits
    ctl.remove()
    ref = tiny_qwen3()
    assert not torch.allclose(got, ref(ids).logits, atol=1e-3)
    layer = ref.model.layers[1]
    layer.self_attn.o_proj.weight[:, spec.heads(0.5) * spec.head_dim:] = 0
    layer.mlp.down_proj.weight[:, spec.ffn(0.5):] = 0
    assert torch.allclose(got, ref(ids).logits, atol=1e-5)
