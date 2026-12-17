"""Equivalence test of elastic_runtime.ElasticQwen3 against Hugging Face Qwen3 + delvlm's sliced reference.

Reference for a request (prefill width w_p, then decode widths w_1 >= w_2 >= ...): the HF model (or its
`sliced_copy` at w_p) runs the prompt into a DynamicCache; whenever the width narrows, `slice_kv_cache_` keeps the
first groups(w) KV heads and `sliced_copy(hf, w)` decodes. This is the path tests/test_width_equivalence.py ties to
the masked training forward, so passing here ties the runtime to training. fp32 on the GPU, small random config with
random norm weights; both weight layouts; then greedy CUDA-graph decoding == eager decoding.
Run: python test_runtime_equiv.py (from the directory that holds elastic_runtime.py and delvlm/elastic.py).
"""
import os, sys

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from delvlm.elastic import WidthSpec, slice_kv_cache_, sliced_copy  # noqa: E402
from elastic_runtime import ElasticQwen3  # noqa: E402

TOL = 2e-4


@torch.no_grad()
def reference(hf, embeds, w_p, toks, widths):
    spec = WidthSpec.from_config(hf.config)
    models = {1.0: hf}

    def m(w):
        if w not in models:
            models[w] = sliced_copy(hf, w)
        return models[w]
    cache = DynamicCache()
    out = [m(w_p)(inputs_embeds=embeds, past_key_values=cache, use_cache=True).logits[:, -1]]
    cur = w_p
    for t, w in zip(toks, widths):
        if w != cur:
            slice_kv_cache_(cache, w, spec)
            cur = w
        out.append(m(w)(input_ids=t.view(1, 1), past_key_values=cache, use_cache=True).logits[:, -1])
    return out


@torch.no_grad()
def runtime(rt, embeds, w_p, toks, widths, win):
    out = [rt.prefill_logits(embeds, w_p)]
    for t, w in zip(toks, widths):
        out.append(rt.decode_logits(t.view(1, 1), w, win))
    return out


@torch.no_grad()
def main():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=1000, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                      num_attention_heads=8, num_key_value_heads=4, head_dim=32, rms_norm_eps=1e-6,
                      rope_theta=1e6, tie_word_embeddings=True, max_position_embeddings=256)
    hf = Qwen3ForCausalLM(cfg).cuda().float().eval()
    hf.config._attn_implementation = "eager"
    for n, p in hf.named_parameters():
        if "norm" in n:
            p.uniform_(0.5, 1.5)
    T, win = 20, 40
    embeds = torch.randn(1, T, cfg.hidden_size, device="cuda") * 0.5
    cases = [(1.0, [1.0, 1.0, 0.5, 0.5, 0.25]),   # prefill wide, narrow mid-decode
             (0.5, [0.5, 0.5, 0.25]),             # uniform narrow (narrow prefill and KV)
             (1.0, [0.75, 0.75, 0.75]),
             (0.25, [0.25, 0.25])]
    worst = 0.0
    for layout in ("prefix", "hf"):
        rt = ElasticQwen3(cfg, max_len=64, dtype=torch.float32, layout=layout, init=False).load_hf(hf)
        for w_p, widths in cases:
            toks = torch.randint(0, cfg.vocab_size, (len(widths),), device="cuda")
            ref = reference(hf, embeds, w_p, toks, widths)
            got = runtime(rt, embeds, w_p, toks, widths, win)
            errs = [((a - b).abs().max() / b.abs().max()).item() for a, b in zip(got, ref)]
            worst = max(worst, max(errs))
            print(f"{layout:6s} w_p={w_p} decode={widths}: max rel err per step "
                  + " ".join(f"{e:.1e}" for e in errs), flush=True)
    # greedy decode through CUDA graphs == eager greedy decode (same runtime state machine)
    rt = ElasticQwen3(cfg, max_len=64, dtype=torch.float32, layout="prefix", init=False).load_hf(hf)
    seq = (1.0, 0.5, 0.5, 0.25)
    eager = [rt.prefill_logits(embeds, 1.0).argmax(-1, keepdim=True)]
    for w in seq:
        eager.append(rt.decode_logits(eager[-1], w, win).argmax(-1, keepdim=True))
    Ke, cur_e = rt.K.clone(), int(rt.cur)
    inp = embeds.clone()
    gp = rt.graph_prefill(inp, 1.0)
    gd = {w: rt.graph_decode(w, win) for w in (1.0, 0.5, 0.25)}
    rt.K.zero_(); rt.Vc.zero_()
    gp.replay(); graph = [rt.tok.clone()]
    for w in seq:
        gd[w].replay(); graph.append(rt.tok.clone())
    same = all(torch.equal(a, b) for a, b in zip(eager, graph)) and int(rt.cur) == cur_e
    # the KV each path wrote: prefill positions all groups, decode position T+j its own groups(w_j)
    spans = [(slice(0, T), rt.s.nkv)] + [(slice(T + j, T + j + 1), rt.s.groups(w)) for j, w in enumerate(seq)]
    kv_err = max((rt.K[:, :, :g, sl] - Ke[:, :, :g, sl]).abs().max().item() for sl, g in spans)
    same = same and kv_err < 1e-5
    print("graph tokens", [int(t) for t in graph], "eager", [int(t) for t in eager], f"cur {int(rt.cur)}/{cur_e}",
          f"KV max diff {kv_err:.1e}", "equal:", same)
    ok = worst < TOL and same
    print(f"RUNTIME EQUIVALENCE {'PASS' if ok else 'FAIL'} (worst rel err {worst:.1e}, tol {TOL})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
