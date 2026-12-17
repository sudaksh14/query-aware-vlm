"""Stage 0, task 2: does LLM width slicing turn into decode speed-up at batch 1? (plan Gate G0 systems criterion)

Random weights at the sliced shapes, built from the HF config (cost depends on shapes, not values). A width-w
model keeps round(w * n_q) query heads, KV heads scaled with them where GQA groups stay whole, and w * d_ff FFN
units; hidden size, embeddings, norms and LM head stay full (plan, Deliverable 2). This equals what a contiguous
slice view of the full weights computes.

Phase-asymmetric decode (prefill at w=1, decode at w_d) reads the first n_kv*w_d KV groups of a full-width cache,
so its per-token cost is the uniform width-w_d model with the same context length: one measurement serves both.

Measures per (model, width, N visual tokens):
  prefill_ms      : forward over N + prompt tokens (inputs_embeds), logits for the last position only
  decode_ms_eager : per-token decode, dynamic cache, no graphs (launch-bound reference)
  decode_ms_graph : per-token decode, static cache + torch.compile(reduce-overhead) = CUDA graphs, via generate()
plus the LM-head-only time per token and the CLIP ViT-L/14-336 encoder time (eager and CUDA graph).

Run on any CUDA device (A10/A40 now; Jetson Orin later with the same script):
  python width_microbench.py --out results.jsonl
"""
import argparse, copy, json, math, os, platform, statistics, sys, time, traceback

import torch
from transformers import AutoConfig, AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = True


def sync():
    torch.cuda.synchronize()


def timeit(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), sorted(ts)[max(0, int(math.ceil(0.95 * len(ts))) - 1)]


def text_cfg(name):
    c = AutoConfig.from_pretrained(name)
    return getattr(c, "text_config", c) if c.model_type in ("gemma3",) else c


def sliced_cfg(base, w):
    c = copy.deepcopy(base)
    nq, nkv = base.num_attention_heads, base.num_key_value_heads
    hd = getattr(base, "head_dim", None) or base.hidden_size // nq
    nq_w = max(1, round(nq * w))
    nkv_w = nkv * w
    if nkv_w >= 1 and abs(nkv_w - round(nkv_w)) < 1e-9 and nq_w % round(nkv_w) == 0:
        nkv_w = round(nkv_w)
    else:  # e.g. Gemma 3 1B has a single KV head: it cannot shrink, only the query heads do
        nkv_w = math.gcd(nq_w, nkv)
    c.num_attention_heads, c.num_key_value_heads, c.head_dim = nq_w, nkv_w, hd
    c.intermediate_size = int(round(base.intermediate_size * w / 64) * 64)
    return c


def param_bytes(model):
    tot = sum(p.numel() for p in model.parameters()) * 2
    emb = model.get_input_embeddings().weight.numel() * 2
    head = model.get_output_embeddings().weight
    tied = head.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    # bytes read per decode token ~ all weights except the embedding table (one row), LM head counted once
    per_tok = tot - emb + (head.numel() * 2 if tied else 0)
    return tot, per_tok


@torch.no_grad()
def bench_llm(name, widths, vis_list, prompt_len, n_dec, dtype, do_graph, log):
    base = text_cfg(name)
    for w in widths:
        cfg = sliced_cfg(base, w)
        torch.manual_seed(0)
        t0 = time.time()
        with torch.device("cuda"):
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype, attn_implementation="sdpa")
        model.eval()
        model.generation_config.pad_token_id = 0
        tot_b, tok_b = param_bytes(model)
        H = cfg.hidden_size
        # LM head alone, one token (CUDA graph so launch overhead does not hide it)
        x1 = torch.randn(1, 1, H, device="cuda", dtype=dtype)
        head = model.get_output_embeddings()
        g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): head(x1)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g): y = head(x1)
        lm_head_ms, _ = timeit(g.replay, 5, 50)
        common = dict(model=name, width=w, n_q=cfg.num_attention_heads, n_kv=cfg.num_key_value_heads,
                      d_ff=cfg.intermediate_size, params_gb=tot_b / 1e9, decode_weight_gb=tok_b / 1e9,
                      lm_head_ms=lm_head_ms, build_s=time.time() - t0)
        for N in vis_list:
            L = N + prompt_len
            emb = torch.randn(1, L, H, device="cuda", dtype=dtype) * 0.02
            rec = dict(common, N=N, context=L)
            try:
                rec["prefill_ms"], rec["prefill_p95_ms"] = timeit(
                    lambda: model(inputs_embeds=emb, use_cache=True, logits_to_keep=1), 3, 10)
                gen = lambda k, **kw: model.generate(inputs_embeds=emb, max_new_tokens=k, min_new_tokens=k,
                                                     do_sample=False, eos_token_id=None, **kw)
                t1, _ = timeit(lambda: gen(1), 1, 3)
                tk, _ = timeit(lambda: gen(n_dec + 1), 1, 3)
                rec["decode_ms_eager"] = (tk - t1) / n_dec
            except Exception as e:
                rec["eager_error"] = repr(e)[:300]
            if do_graph:
                try:
                    genc = lambda k: model.generate(inputs_embeds=emb, max_new_tokens=k, min_new_tokens=k, do_sample=False,
                                                    eos_token_id=None, cache_implementation="static")
                    t1, _ = timeit(lambda: genc(1), 2, 3)
                    tk, _ = timeit(lambda: genc(n_dec + 1), 2, 3)
                    rec["decode_ms_graph"] = (tk - t1) / n_dec
                except Exception as e:
                    rec["graph_error"] = repr(e)[:300]
            log(rec)
        del model; torch.cuda.empty_cache()


@torch.no_grad()
def bench_clip(dtype, log):
    from transformers import CLIPVisionConfig, CLIPVisionModel
    cfg = CLIPVisionConfig.from_pretrained("openai/clip-vit-large-patch14-336")
    with torch.device("cuda"):
        m = CLIPVisionModel(cfg).to(dtype).eval()
    px = torch.randn(1, 3, 336, 336, device="cuda", dtype=dtype)
    f = lambda: m(pixel_values=px, output_hidden_states=True)
    eager, _ = timeit(f, 3, 20)
    rec = dict(model="openai/clip-vit-large-patch14-336", encoder_ms_eager=eager)
    try:
        g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3): f()
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g): f()
        rec["encoder_ms_graph"], _ = timeit(g.replay, 3, 20)
    except Exception as e:
        rec["graph_error"] = repr(e)[:300]
    log(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "google/gemma-3-1b-it"])
    ap.add_argument("--widths", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--vis", nargs="+", type=int, default=[9, 36, 144, 576])
    ap.add_argument("--prompt", type=int, default=48)
    ap.add_argument("--decode", type=int, default=64)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
    dtype = getattr(torch, a.dtype)
    meta = dict(meta=True, device=torch.cuda.get_device_name(0), torch=torch.__version__,
                transformers=__import__("transformers").__version__, host=platform.node(), args=vars(a))
    fo = open(a.out, "a")

    def log(r):
        fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)

    log(meta)
    try:
        bench_clip(dtype, log)
    except Exception:
        traceback.print_exc()
    for m in a.models:
        try:
            bench_llm(m, a.widths, a.vis, a.prompt, a.decode, dtype, not a.no_graph, log)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
