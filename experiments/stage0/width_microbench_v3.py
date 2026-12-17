"""Stage 0 microbenchmark v3: v2 timing (one raw CUDA-graph replay per decode step and per prefill) plus the Gemma fix.

v2 failed on Gemma 3 1B (job 28674): the first decode capture (w=0.25, N=9) died with "operation failed due to a
previous error during capture", and every later Gemma point then failed with "Offset increment outside graph
capture": a failed capture leaves the process's CUDA RNG in capture state. Its "compiled_step" fallback (15 ms/token)
was therefore not a valid number. v3:
  1. runs every (model, width) in its own subprocess, so one failed capture cannot poison the next point;
  2. before capturing, runs one decode step eagerly under torch.cuda.set_sync_debug_mode("error") and records the
     first host-synchronising op ("sync_op"), the usual reason a step cannot be captured;
  3. for models with sliding-window layers (Gemma 3: 5 local layers per global one, window 512), tries the native
     layer types first; if the capture still fails it retries with every layer as full attention
     (attn_mode="all_full"), and records which mode produced the number. At our contexts (57 to 624 tokens) the
     window is either unused (N <= 441) or trims at most 112 keys, so all-full is an upper bound on latency
     that is tight to well under 1%.
No compiled fallback any more: a point that cannot be captured is reported as an error, not as a different metric.
"""
import argparse, json, os, platform, subprocess, sys, traceback

import torch
from transformers import AutoModelForCausalLM

from width_microbench import param_bytes, sliced_cfg, text_cfg
from width_microbench_v2 import capture, make_cache as make_static_cache, t_replay


def has_sliding(cfg):
    # transformers >= 4.53: layer_types; older (the Orin's 4.51): sliding_window_pattern (every n-th layer global)
    if any(t != "full_attention" for t in (getattr(cfg, "layer_types", None) or [])):
        return True
    return (getattr(cfg, "sliding_window_pattern", None) or 1) > 1


def all_full(cfg):
    # layer types only: the window value must stay set (Gemma 3 code reads it even when no layer uses it, job 28687)
    cfg.layer_types = ["full_attention"] * cfg.num_hidden_layers
    try:  # older transformers decide per layer from the pattern: 1 = every layer global
        cfg.sliding_window_pattern = 1
    except AttributeError:
        pass
    return cfg


def make_cache(model, max_len, dtype):
    """Sliding-window models (Gemma 3) need the hybrid layout: their sliding layers keep only `sliding_window` slots.
    transformers 4.51 (the Orin) builds the sliding layers' mask for that layout; with a plain StaticCache the keys
    have max_len slots and the mask breaks once the context passes the window (624-token prefill, N = 576:
    "expanded size 632 must match 624"). Newer transformers' StaticCache reads layer_types and builds the same
    layout itself, so HybridCache is only needed (and only used) where it exists and the model slides."""
    if has_sliding(model.config):
        try:
            from transformers import HybridCache
            try:
                return HybridCache(config=model.config, max_batch_size=1, max_cache_len=max_len, device="cuda",
                                   dtype=dtype)
            except TypeError:
                return HybridCache(config=model.config, max_cache_len=max_len)
        except ImportError:
            pass
    return make_static_cache(model, max_len, dtype)


def sync_probe(step):
    """Run step once with sync-debug errors on; return the first synchronising op's location, or None."""
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        step()
        return None
    except RuntimeError as e:
        tb = traceback.extract_tb(e.__traceback__)
        frames = [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in tb[-4:]]
        return f"{str(e).splitlines()[0][:120]} @ " + " <- ".join(reversed(frames))
    finally:
        torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()


@torch.no_grad()
def worker(name, w, vis, prompt, dtype, attn_mode):
    """One (model, width) in this process; prints one JSON record per N."""
    cfg = sliced_cfg(text_cfg(name), w)
    if attn_mode == "all_full":
        cfg = all_full(cfg)
    torch.manual_seed(0)
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype, attn_implementation="sdpa").eval()
    _, tok_b = param_bytes(model)
    H = cfg.hidden_size
    ok = True
    for N in vis:
        L = N + prompt
        rec = dict(model=name, width=w, n_q=cfg.num_attention_heads, n_kv=cfg.num_key_value_heads,
                   d_ff=cfg.intermediate_size, decode_weight_gb=tok_b / 1e9, N=N, context=L, attn_mode=attn_mode)
        try:
            cache = make_cache(model, L + 8, dtype)
            emb = torch.randn(1, L, H, device="cuda", dtype=dtype) * 0.02
            pos = torch.arange(L, device="cuda")

            def prefill():
                return model(inputs_embeds=emb, past_key_values=cache, cache_position=pos, use_cache=True,
                             logits_to_keep=1).logits.argmax(-1)
            g, _ = capture(prefill)
            rec["prefill_ms"], rec["prefill_p95_ms"] = t_replay(g, 3, 20)
            del g
            tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
            cpos = torch.tensor([L], device="cuda")

            def step():
                return model(input_ids=tok, past_key_values=cache, cache_position=cpos,
                             use_cache=True).logits[:, -1].argmax(-1)
            rec["sync_op"] = sync_probe(step)
            g, _ = capture(step)
            rec["decode_ms"], rec["decode_p95_ms"] = t_replay(g)
            rec["decode_mode"] = "cuda_graph"
            del g, cache
        except Exception as e:
            rec["error"] = repr(e)[:400]
            ok = False
        print("REC " + json.dumps(rec), flush=True)
        if not ok:  # the CUDA context may be poisoned now; the parent decides whether to retry
            sys.exit(3)


def run_point(a, m, w, attn_mode, log):
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--models", m, "--widths", str(w),
           "--vis", *map(str, a.vis), "--prompt", str(a.prompt), "--dtype", a.dtype, "--attn_mode", attn_mode,
           "--out", a.out]
    p = subprocess.run(cmd, capture_output=True, text=True)
    recs = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("REC ")]
    if p.returncode not in (0, 3):
        sys.stderr.write(p.stderr[-3000:])
        recs.append(dict(model=m, width=w, attn_mode=attn_mode, error=f"worker exit {p.returncode}",
                         stderr_tail=p.stderr[-600:]))
    for r in recs:
        log(r)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "google/gemma-3-1b-it"])
    ap.add_argument("--widths", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--vis", nargs="+", type=int, default=[9, 36, 144, 576])
    ap.add_argument("--prompt", type=int, default=48)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--attn_mode", default="native", choices=["native", "all_full"])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.worker:
        worker(a.models[0], a.widths[0], a.vis, a.prompt, getattr(torch, a.dtype), a.attn_mode)
        return
    fo = open(a.out, "a")

    def log(r):
        fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)

    log(dict(meta=True, version=3, device=torch.cuda.get_device_name(0), torch=torch.__version__,
             transformers=__import__("transformers").__version__, host=platform.node(), args=vars(a)))
    for m in a.models:
        sliding = has_sliding(text_cfg(m))
        for w in a.widths:
            if not run_point(a, m, w, a.attn_mode, log) and sliding and a.attn_mode == "native":
                print(f"[v3] {m} w={w}: native capture failed, retrying with all layers full attention", flush=True)
                run_point(a, m, w, "all_full", log)


if __name__ == "__main__":
    main()
