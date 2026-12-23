"""CPU tests of nested.py on a tiny random Gemma 3n text model (seconds): python -m pytest -q test_nested.py"""
import copy
import os
import sys

import pytest
import torch
from transformers import Gemma3nTextConfig
from transformers.models.gemma3n.modeling_gemma3n import Gemma3nTextModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nested import CONFIGS, NestedCtl, decode_reads  # noqa: E402

L, SH = 8, 4                                                        # layers 4..7 share the KV of layers 2 / 3
TYPES = ["sliding_attention", "full_attention"] * 4
WIDE = [64] * L
NARROW = [32, 32, 32, 32, 0, 0, 32, 32]                             # half FFN, two skipped KV-sharing layers


def config(layers=L, shared=SH, ffn=WIDE, types=TYPES):
    return Gemma3nTextConfig(vocab_size=100, vocab_size_per_layer_input=100, hidden_size=32, hidden_size_per_layer_input=8,
                             intermediate_size=ffn, num_hidden_layers=layers, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=8, num_kv_shared_layers=shared, layer_types=types,
                             activation_sparsity_pattern=[0.5, 0.5] + [0.0] * (layers - 2), laurel_rank=4,
                             sliding_window=8, max_position_embeddings=128, attn_implementation="eager")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = Gemma3nTextModel(config()).double().eval()
    for p in m.parameters():                                        # some parameters start at zero; make all matter
        torch.nn.init.normal_(p, std=0.2)
    return m


def standalone(m, ffn):
    """A real sliced model, built the way Google's MatFormer Lab does it."""
    keep = [i for i, f in enumerate(ffn) if f]
    c = config(len(keep), SH - (L - len(keep)), [ffn[i] for i in keep], [TYPES[i] for i in keep])
    s = Gemma3nTextModel(c).double().eval()
    sd, H = {}, 8
    for k, v in m.state_dict().items():
        if k.startswith("layers."):
            _, i, rest = k.split(".", 2)
            if int(i) not in keep:
                continue
            f = ffn[int(i)]
            if rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
                v = v[:f]
            elif rest == "mlp.down_proj.weight":
                v = v[:, :f]
            k = f"layers.{keep.index(int(i))}.{rest}"
        elif k == "embed_tokens_per_layer.weight":
            v = torch.cat([v[:, i * H:(i + 1) * H] for i in keep], 1)
        elif k == "per_layer_model_projection.weight":
            v = torch.cat([v[i * H:(i + 1) * H] for i in keep], 0)
        sd[k] = v
    s.load_state_dict(sd, strict=True)
    return s


IDS = torch.randint(1, 100, (2, 20), generator=torch.Generator().manual_seed(1))


def run(m, ids, **kw):
    with torch.no_grad():
        return m(input_ids=ids, use_cache=True, **kw)


def test_wide_is_the_original_and_narrow_is_the_sliced_model(model):
    ref, small = run(model, IDS).last_hidden_state, run(standalone(model, NARROW), IDS).last_hidden_state
    m = copy.deepcopy(model)
    ctl = NestedCtl(m)
    assert torch.allclose(run(m, IDS).last_hidden_state, ref, atol=1e-10)
    ctl.set(NARROW)
    out = run(m, IDS).last_hidden_state
    assert torch.allclose(out, small, atol=1e-10) and not torch.allclose(out, ref, atol=1e-3)


@pytest.mark.parametrize("a,b", [(WIDE, NARROW), (NARROW, WIDE)])
def test_one_masked_pass_equals_prefill_then_decode(model, a, b):
    """Both directions: narrowing and widening after the prefill, on the same cache."""
    m = copy.deepcopy(model)
    ctl, P = NestedCtl(m), 11
    mask = torch.zeros_like(IDS, dtype=torch.bool)
    mask[:, P:] = True
    ctl.set(a, b, mask)
    one = run(m, IDS).last_hidden_state[:, P:]
    ctl.set(a)
    cache = run(m, IDS[:, :P]).past_key_values
    ctl.set(b)
    steps = [run(m, IDS[:, t:t + 1], past_key_values=cache).last_hidden_state for t in range(P, IDS.shape[1])]
    assert torch.allclose(torch.cat(steps, 1), one, atol=1e-8)


def test_kv_writing_layers_cannot_be_skipped(model):
    with pytest.raises(AssertionError):
        NestedCtl(copy.deepcopy(model)).set([0] + [32] * (L - 1))


def test_published_configs():
    assert CONFIGS["E4B"]["ffn"] == [16384] * 35 and CONFIGS["E2B"]["ffn"][20:25] == [0] * 5
    assert 0.53 < decode_reads(CONFIGS["E2B"]["ffn"]) / decode_reads(CONFIGS["E4B"]["ffn"]) < 0.55
