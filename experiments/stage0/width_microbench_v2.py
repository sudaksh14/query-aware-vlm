"""Stage 0 microbenchmark v2: per-token decode as one raw CUDA-graph replay (no HF generate loop).

v1 (width_microbench.py) timed decode through `generate()` with a compiled static cache. That adds a fixed
~4-5 ms per token of Python work (logits processors, stopping criteria, bookkeeping) on A10/A40, which flattens
the width curve: Qwen3-0.6B at width 0.25 (0.53 GB of weights, < 1 ms at 600 GB/s) still took 5 ms per token.
The planned runtime (plan Stage 4) replays one CUDA graph per (N, w_d) and does greedy argmax on the GPU, so this
is the cost to report. Prefill is also captured as one graph per (N, w_p).

Per (model, width, N): decode_ms (graph replay of a 1-token forward + argmax, KV cache at context N + prompt),
prefill_ms (graph replay of the full prompt forward, last-position logits), and the same with --eager for reference.
Width semantics as in v1 / delvlm.elastic: whole GQA groups (single-KV models: query heads), FFN units; LM head full.
"""
import argparse, copy, json, math, platform, statistics, time, traceback

import torch
from transformers import AutoConfig, AutoModelForCausalLM, StaticCache

from width_microbench import sliced_cfg, text_cfg, param_bytes


def t_replay(g, warm=10, reps=100):
    for _ in range(warm):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts), sorted(ts)[int(0.95 * len(ts)) - 1]


def capture(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def make_cache(model, max_len, dtype):
    try:
        return StaticCache(config=model.config, max_batch_size=1, max_cache_len=max_len, device="cuda", dtype=dtype)
    except TypeError:
        return StaticCache(config=model.config, max_cache_len=max_len)


@torch.no_grad()
def bench(name, widths, vis, prompt, dtype, log):
    base = text_cfg(name)
    for w in widths:
        cfg = sliced_cfg(base, w)
        torch.manual_seed(0)
        with torch.device("cuda"):
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype, attn_implementation="sdpa").eval()
        tot_b, tok_b = param_bytes(model)
        H = cfg.hidden_size
        for N in vis:
            L = N + prompt
            rec = dict(model=name, width=w, n_q=cfg.num_attention_heads, n_kv=cfg.num_key_value_heads,
                       d_ff=cfg.intermediate_size, decode_weight_gb=tok_b / 1e9, N=N, context=L)
            try:
                cache = make_cache(model, L + 8, dtype)
                emb = torch.randn(1, L, H, device="cuda", dtype=dtype) * 0.02
                pos = torch.arange(L, device="cuda")

                def prefill():
                    o = model(inputs_embeds=emb, past_key_values=cache, cache_position=pos, use_cache=True,
                              logits_to_keep=1)
                    return o.logits.argmax(-1)
                g, _ = capture(prefill)
                rec["prefill_ms"], rec["prefill_p95_ms"] = t_replay(g, 3, 20)
                del g
                tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
                cpos = torch.tensor([L], device="cuda")

                def step():
                    o = model(input_ids=tok, past_key_values=cache, cache_position=cpos, use_cache=True)
                    return o.logits[:, -1].argmax(-1)
                try:
                    g, _ = capture(step)
                    rec["decode_ms"], rec["decode_p95_ms"] = t_replay(g)
                    rec["decode_mode"] = "cuda_graph"
                    del g
                except Exception as e:  # capture-unsafe op inside HF: compiled step, timed without generate()
                    torch.cuda.synchronize()
                    rec["capture_error"] = repr(e)[:200]
                    cstep = torch.compile(step, mode="reduce-overhead", fullgraph=False)
                    for _ in range(5):
                        cstep()
                    torch.cuda.synchronize()
                    ts = []
                    for _ in range(100):
                        s, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record(); cstep(); e2.record(); e2.synchronize(); ts.append(s.elapsed_time(e2))
                    rec["decode_ms"] = statistics.median(ts); rec["decode_mode"] = "compiled_step"
                del cache
            except Exception as e:
                rec["error"] = repr(e)[:400]
                traceback.print_exc()
            log(rec)
        del model; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "google/gemma-3-1b-it",
                                                    "google/gemma-3-270m"])
    ap.add_argument("--widths", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--vis", nargs="+", type=int, default=[9, 36, 144, 576])
    ap.add_argument("--prompt", type=int, default=48)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dtype = getattr(torch, a.dtype)
    fo = open(a.out, "a")

    def log(r):
        fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)

    log(dict(meta=True, version=2, device=torch.cuda.get_device_name(0), torch=torch.__version__,
             transformers=__import__("transformers").__version__, host=platform.node(), args=vars(a)))
    for m in a.models:
        try:
            bench(m, a.widths, a.vis, a.prompt, dtype, log)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
