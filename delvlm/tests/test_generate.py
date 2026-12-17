"""generate.py: left-padded batches == batch 1, and cached phase-width decoding == an uncached reference.

The reference runs the whole sequence each step with no KV cache, prompt tokens at w_p and generated tokens at w_d
(the training rule, DelVLM.phase_widths), and takes the greedy token at the last position. A tiny random CLIP +
Qwen3 keeps it fast on CPU.
"""
import pytest
import torch
import torch.nn as nn
from transformers import CLIPVisionConfig, CLIPVisionModel, Qwen3Config, Qwen3ForCausalLM

from delvlm.elastic import TokenWidthController
from delvlm.generate import generate
from delvlm.model import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DelVLM

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V = 97


def tiny_vlm(n_q=8, n_kv=4):
    torch.manual_seed(0)
    m = DelVLM.__new__(DelVLM)
    nn.Module.__init__(m)
    m.cfg = dict(llm_name="tiny", vision_name="tiny", vision_select_layer=-2)
    m.vision = CLIPVisionModel(CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                num_attention_heads=2, image_size=336, patch_size=14))
    m.llm = Qwen3ForCausalLM(Qwen3Config(vocab_size=V, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                                         num_attention_heads=n_q, num_key_value_heads=n_kv, head_dim=16,
                                         max_position_embeddings=1024, tie_word_embeddings=True))
    m.projector = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 64))
    m.width_ctl = TokenWidthController(m.llm)
    m.config = m.llm.config
    m.ssa = None  # __init__ is bypassed: set what it sets
    return m.to(DEV, torch.float32).eval()


def prompts(B, seed=1):
    g = torch.Generator().manual_seed(seed)
    out = []
    for b in range(B):
        n = 5 + 3 * b  # different lengths -> real padding
        ids = torch.randint(1, V, (n,), generator=g)
        if b != 1:  # sample 1 is text-only
            ids[2] = IMAGE_TOKEN_INDEX
        out.append(ids)
    return out, torch.randn(B, 3, 336, 336, generator=g), torch.tensor([b != 1 for b in range(B)])


@torch.no_grad()
def reference(m, ids, pix, has, n_vis, wp, wd, steps):
    """No cache: re-run everything each step; prompt at wp, generated tokens at wd."""
    seq = ids.clone()
    out = []
    for _ in range(steps):
        x = seq[None].to(DEV)
        e, a, _ = m.build_inputs(x, torch.full_like(x, IGNORE_INDEX), pix[None].to(DEV), has[None].to(DEV), [n_vis])
        T = e.shape[1]
        w = torch.full((1, T), wp, device=DEV)
        w[:, T - (len(seq) - len(ids)):] = wd if len(seq) > len(ids) else wp
        with m.width_ctl.width(w):
            h = m.llm.model(inputs_embeds=e, attention_mask=a).last_hidden_state
        t = int(m.llm.lm_head(h[0, -1]).argmax())
        out.append(t)
        seq = torch.cat([seq, torch.tensor([t])])
    m.width_ctl.widths = None
    return out


@pytest.mark.parametrize("n_vis", [576, 36])
@pytest.mark.parametrize("wp,wd", [(1.0, 1.0), (1.0, 0.5), (0.75, 0.25)])
def test_cached_equals_reference(n_vis, wp, wd):
    m = tiny_vlm()
    ids, pix, has = prompts(3)
    for b in range(3):
        got = generate(m, [ids[b]], pix[b:b + 1], has[b:b + 1], n_vis, wp, wd, max_new_tokens=6)[0]
        assert got == reference(m, ids[b], pix[b], has[b], n_vis, wp, wd, 6), (b, n_vis, wp, wd)


@pytest.mark.parametrize("n_q,n_kv", [(8, 4), (4, 1)])
@pytest.mark.parametrize("wp,wd", [(1.0, 1.0), (1.0, 0.5)])
def test_left_padded_batch_equals_batch1(n_q, n_kv, wp, wd):
    m = tiny_vlm(n_q, n_kv)
    ids, pix, has = prompts(4)
    batched = generate(m, ids, pix, has, 144, wp, wd, max_new_tokens=8)
    single = [generate(m, [ids[b]], pix[b:b + 1], has[b:b + 1], 144, wp, wd, max_new_tokens=8)[0] for b in range(4)]
    assert batched == single


def test_stop_and_widening():
    m = tiny_vlm()
    ids, pix, has = prompts(1)
    free = generate(m, ids, pix, has, 9, max_new_tokens=5)[0]
    stopped = generate(m, ids, pix, has, 9, max_new_tokens=5, stop_ids=[free[2]])[0]
    assert stopped == free[: free.index(free[2])]
    with pytest.raises(ValueError):
        generate(m, ids, pix, has, 9, prefill_width=0.5, decode_width=1.0)
