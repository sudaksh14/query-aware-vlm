"""G0 on the Orin: does the deployed VLM fit, and what are TTFT and decode with everything resident?

One process holds what the runtime will hold: CLIP-L/336 (fp16) with the SSA adapter merged and its base copy
(+0.61 GB, re-merge on budget change), the projector, Qwen3-1.7B (fp16, full width; narrower widths are views of the
same weights), and a static KV cache for N + prompt + answer. Weights are random (configs only): same kernels and
timings, no download. Every stage is one CUDA graph, as the planned runtime.
Per budget N in {576, 144, 36, 9}: TTFT = encoder + projector/pool + LLM prefill (graph replays), plus the SSA
re-merge cost when the budget changes. Decode: one graph replay per token at the largest context.
Also reports the memory picture (allocated, reserved, peak, free system memory: the Orin shares one 8 GB pool).

--ssa selects what the vision side keeps resident (run each in its own process):
  none       one CLIP, nothing else: frozen CLIP (M3) or an unfrozen/trained CLIP (identical memory and kernels)
  unmerged   CLIP + the LoRA factors, rank path run at inference (NestVLM-style; no base copy, slower encoder)
  merged     CLIP with the adapter merged + the fp16 base copy for re-merging (+0.61 GB)
  inplace    CLIP with the adapter merged, switched in place (W += delta_new - delta_old): no copy, slow drift
An out-of-memory (on this Jetson torch build also the CUDA allocator's NVML assert) is recorded as fit: false.
"""
import argparse, json, math, os, platform, statistics, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, CLIPVisionConfig, CLIPVisionModel, StaticCache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # deploy_orin.sh copies delvlm/ssa.py to HERE/delvlm/ssa.py
from delvlm.ssa import SSA  # noqa: E402

LEVELS, RANKS = [576, 144, 36, 9], [8, 16, 32, 64]


def ev(fn, warm=5, reps=30):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)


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


def mem(tag, log):
    free, total = torch.cuda.mem_get_info()
    log(dict(part="memory", at=tag, allocated_gb=torch.cuda.memory_allocated() / 1e9,
             reserved_gb=torch.cuda.memory_reserved() / 1e9, peak_gb=torch.cuda.max_memory_allocated() / 1e9,
             free_gb=free / 1e9, total_gb=total / 1e9))


def pool(x, n):
    b, L, c = x.shape
    side, k = math.isqrt(L), int(math.sqrt(L / n))
    if n == L:
        return x
    g = x.reshape(b, side, side, c).permute(0, 3, 1, 2)
    return F.avg_pool2d(g, k, k).permute(0, 2, 3, 1).reshape(b, n, c)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=os.path.join(HERE, "configs/Qwen3-1.7B"))
    ap.add_argument("--vision", default=os.path.join(HERE, "configs/clip-vit-large-patch14-336"))
    ap.add_argument("--prompt", type=int, default=48)
    ap.add_argument("--answer", type=int, default=128)
    ap.add_argument("--ssa", choices=["merged", "inplace", "unmerged", "none"], default="merged")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fo = open(a.out, "a")
    LOG["fo"] = fo

    def log(r):
        fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)
    dt = torch.float16
    log(dict(meta=True, script="g0_memfit", device=torch.cuda.get_device_name(0), torch=torch.__version__,
             transformers=__import__("transformers").__version__, host=platform.node(), args=vars(a)))
    torch.manual_seed(0)
    mem("start", log)
    vis = CLIPVisionModel(CLIPVisionConfig.from_pretrained(a.vision)).to("cuda", dt).eval()
    ssa = None
    if a.ssa != "none":
        ssa = SSA(vis, LEVELS, RANKS, n_layers=vis.config.num_hidden_layers - 1)
        for w in ssa.wrappers:
            w.lora_B.data.normal_(0, 0.02)
            w.lora_A.data, w.lora_B.data = w.lora_A.data.to("cuda", dt), w.lora_B.data.to("cuda", dt)
            w.lora_A.requires_grad_(False); w.lora_B.requires_grad_(False)
        ssa.set_budget(576)
        if a.ssa in ("merged", "inplace"):
            ssa.set_merged(True, base_copy=a.ssa == "merged")
    mem({"none": "clip", "unmerged": "clip + lora factors", "merged": "clip+ssa merged (with base copy)",
         "inplace": "clip+ssa merged in place (no copy)"}[a.ssa], log)
    cfg = AutoConfig.from_pretrained(a.llm)
    with torch.device("cuda"):
        llm = AutoModelForCausalLM.from_config(cfg, torch_dtype=dt, attn_implementation="sdpa").eval()
    H, V = cfg.hidden_size, vis.config.hidden_size
    proj = nn.Sequential(nn.Linear(V, H), nn.GELU(), nn.Linear(H, H)).to("cuda", dt)
    mem("+ llm + projector", log)
    Lmax = 576 + a.prompt + a.answer
    cache = StaticCache(config=cfg, max_batch_size=1, max_cache_len=Lmax, device="cuda", dtype=dt)
    mem("+ static kv cache", log)

    px = torch.randn(1, 3, 336, 336, device="cuda", dtype=dt)
    feats = {}

    def enc():
        f = vis(pixel_values=px, output_hidden_states=True).hidden_states[-2][:, 1:]
        feats["grid"] = proj(f)
        return feats["grid"]
    g_enc, _ = capture(enc)
    enc_ms = ev(g_enc.replay)
    rec = dict(part="ttft", ssa=a.ssa, encoder_graph_ms=enc_ms)
    if ssa is not None:  # merged: re-merge from the base copy; unmerged: only the rank changes (graph re-capture
        sw = []          # would be needed for a new rank's slice shapes; the encoder time at r=8 is reported)
        for n in LEVELS:
            t = time.perf_counter(); ssa.set_budget(n); torch.cuda.synchronize()
            sw.append(1e3 * (time.perf_counter() - t))
        rec["ssa_switch_ms_median"] = statistics.median(sw[1:] or sw)
        if a.ssa in ("merged", "inplace"):
            rec["encoder_graph_ms_after_switch"] = ev(g_enc.replay)  # in-place re-merge keeps the graph valid
    log(rec)
    prompt = torch.randn(1, a.prompt, H, device="cuda", dtype=dt) * 0.02
    for n in LEVELS:
        L = n + a.prompt
        emb = torch.zeros(1, L, H, device="cuda", dtype=dt)
        pos = torch.arange(L, device="cuda")

        def prefill():
            emb[:, :n] = pool(feats["grid"], n)
            emb[:, n:] = prompt
            return llm(inputs_embeds=emb, past_key_values=cache, cache_position=pos, use_cache=True,
                       logits_to_keep=1).logits.argmax(-1)
        g_pre, _ = capture(prefill)
        pre_ms = ev(g_pre.replay, 3, 20)
        del g_pre
        log(dict(part="ttft", ssa=a.ssa, N=n, prefill_graph_ms=pre_ms, encoder_graph_ms=enc_ms, ttft_ms=enc_ms + pre_ms))
    tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    cpos = torch.tensor([576 + a.prompt], device="cuda")

    def step():
        return llm(input_ids=tok, past_key_values=cache, cache_position=cpos, use_cache=True).logits[:, -1].argmax(-1)
    g_dec, _ = capture(step)
    log(dict(part="decode", ssa=a.ssa, width=1.0, context=576 + a.prompt, decode_graph_ms=ev(g_dec.replay, 10, 100)))
    mem("all graphs captured", log)
    log(dict(part="fit", ssa=a.ssa, ok=True))


LOG = {}


def _fail(e):
    r = dict(part="fit", ssa=next((sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--ssa"), "merged"),
             ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
    if LOG.get("fo"):
        mem("at failure", lambda x: LOG["fo"].write(json.dumps(x) + "\n"))
        LOG["fo"].write(json.dumps(r) + "\n"); LOG["fo"].flush()
    print(json.dumps(r), flush=True)
    sys.exit(3)


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError as e:
        _fail(e)
    except RuntimeError as e:  # this Jetson torch build raises the allocator's NVML assert instead of an OOM
        if "NVML_SUCCESS" in str(e) or "out of memory" in str(e).lower():
            _fail(e)
        raise
