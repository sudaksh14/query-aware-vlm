"""SSA cost study (E1.6 justification): inference cost of the budget-nested vision LoRA, unmerged vs merged, and
training cost of SSA vs frozen CLIP (M3's recipe) vs a fully fine-tuned CLIP. Real CLIP ViT-L/14-336 weights.

Inference (fp16, batch 1, penultimate-layer features as DelVLM uses them), eager and as one CUDA graph:
  base           frozen CLIP (M3; also what a merged SSA runs: identical kernels and shapes)
  unmerged r     base + the rank-r LoRA path in all 144 targeted Linears (NestVLM's deployment)
  merged         per-budget weights W + (alpha/r) (A_r B_r)^T: checked equal to unmerged, timed as base
  switch         budget change on a merged tower: in-place W += delta_new - delta_old over all Linears;
                 also the drift of 200 random in-place switches against a fresh merge
  memory         one CLIP copy, the LoRA factors, and 4 resident merged copies
Training (bf16 autocast, batch --train_batch, encoder only, the LLM part is identical across arms):
  m3_frozen      one no-grad encoder pass shared by the 4 budgets (delvlm without SSA)
  ssa            one encoder pass per budget with grad through the frozen CLIP into fp32 LoRA factors,
                 activation checkpointing on (delvlm with SSA)
  full_ft        one shared encoder pass, every CLIP weight trainable, checkpointing on, + AdamW step
                 (M3's published recipe, unfrozen CLIP, run efficiently: the budget losses share the features,
                 so the gradient equals the per-budget loop's)
  m3_orig        M3's published recipe as its code runs it (llava_llama.py loops over the scales and calls
                 encode_images inside the loop): every CLIP weight trainable, one encoder pass per budget
"""
import argparse, copy, json, platform, random, statistics, sys

import torch
from transformers import CLIPVisionConfig, CLIPVisionModel

sys.path.insert(0, sys.argv[sys.argv.index("--delvlm") + 1] if "--delvlm" in sys.argv else ".")
from delvlm.ssa import SSA  # noqa: E402

LEVELS, RANKS = [576, 144, 36, 9], [8, 16, 32, 64]
RANDOM_INIT = False


def ev_time(fn, warm=5, reps=30):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def graph_time(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return ev_time(g.replay, 10, 100)


def merged_delta(w, r):
    """(out, in) weight delta of the rank-r prefix."""
    return ((w.alpha / r) * (w.lora_A[:, :r].float() @ w.lora_B[:r].float())).t()


def load_clip(name, dt, random_init=False):
    """random_init: weights from the config only (no download; same kernels and timings, e.g. on the Orin)."""
    if random_init:
        torch.manual_seed(0)
        return CLIPVisionModel(CLIPVisionConfig.from_pretrained(name)).to(dt)
    return CLIPVisionModel.from_pretrained(name, torch_dtype=dt)


@torch.no_grad()
def inference(name, log, random_init=False):
    dt = torch.float16
    base = load_clip(name, dt, random_init).cuda().eval()
    x = torch.randn(1, 3, 336, 336, device="cuda", dtype=dt)
    f = lambda m: (lambda: m(pixel_values=x, output_hidden_states=True).hidden_states[-2])
    clip_bytes = sum(p.numel() for p in base.parameters()) * 2
    log(dict(part="inference", arm="base", eager_ms=ev_time(f(base)), graph_ms=graph_time(f(base)),
             weight_gb=clip_bytes / 1e9))
    ref_out = f(base)()

    lora = copy.deepcopy(base)
    ssa = SSA(lora, LEVELS, RANKS, alpha=1.0, n_layers=23)  # as DelVLM: layers feeding hidden_states[-2]
    torch.manual_seed(0)
    for w in ssa.wrappers:  # trained-like factors, stored fp16 as deployed (no per-call casts)
        w.lora_B.data.normal_(0, 0.02)
        w.lora_A.data, w.lora_B.data = w.lora_A.data.to(dt), w.lora_B.data.to(dt)
    lora_bytes = sum(p.numel() for p in ssa.parameters()) * 2
    lora32 = copy.deepcopy(lora).float()  # same factor values, fp32 compute: the numerical reference
    ssa32 = [m for m in lora32.modules() if hasattr(m, "lora_A")]
    x32 = x.float()
    for n, r in zip(LEVELS, RANKS):
        ssa.set_budget(n)
        for w in ssa32:
            w.rank = r
        ref32 = lora32(pixel_values=x32, output_hidden_states=True).hidden_states[-2]
        err = lambda o: float((o.float() - ref32).norm() / ref32.norm())
        un = f(lora)()
        # merged copy for this budget
        merged = copy.deepcopy(base)
        mods = dict(merged.named_modules())
        for (qn, m) in lora.named_modules():
            if hasattr(m, "lora_A"):
                mods[qn].weight.copy_((mods[qn].weight.float() + merged_delta(m, r)).to(dt))  # one rounding
        mo = f(merged)()
        rel = float((mo.float() - un.float()).norm() / un.float().norm())
        log(dict(part="numerics", budget=n, rank=r, unmerged_fp16_vs_fp32=err(un), merged_fp16_vs_fp32=err(mo),
                 merged_vs_unmerged_fp16=rel))
        shift = float((un.float() - ref_out.float()).norm() / ref_out.float().norm())
        log(dict(part="inference", arm="unmerged", budget=n, rank=r, eager_ms=ev_time(f(lora)),
                 graph_ms=graph_time(f(lora)), merged_vs_unmerged_rel_err=rel, lora_vs_base_rel_shift=shift))
        del merged
    log(dict(part="inference", arm="merged", note="identical kernels to base: latency = base",
             eager_ms=None, graph_ms=None))
    # the deployed path: SSA.set_merged keeps a base copy; each budget change re-merges from it (one rounding)
    for p in ssa.parameters():
        p.requires_grad_(False)
    ssa.set_budget(LEVELS[0]); ssa.set_merged(True)
    cyc = iter([LEVELS[k % 4] for k in range(1, 10 ** 6)])
    log(dict(part="inference", arm="switch_ssa_remerge", ms=ev_time(lambda: ssa.set_budget(next(cyc)), 4, 40),
             merged_graph_ms=graph_time(f(lora)), extra_memory_gb=clip_bytes / 1e9))
    ssa.set_merged(False)

    # budget switches on one merged tower
    merged = copy.deepcopy(base)
    mods = dict(merged.named_modules())
    pairs = [(mods[qn], m) for qn, m in lora.named_modules() if hasattr(m, "lora_A")]
    cur = 0
    for W, m in pairs:
        W.weight.add_(merged_delta(m, RANKS[cur]).to(dt))

    def switch(i, j):
        for W, m in pairs:
            ri, rj = RANKS[i], RANKS[j]
            a = torch.cat([m.lora_A[:, :rj] * (m.alpha / rj), -m.lora_A[:, :ri] * (m.alpha / ri)], 1)
            b = torch.cat([m.lora_B[:rj], m.lora_B[:ri]], 0)
            W.weight.add_((a @ b).t())
    seq = iter([(k % 4, (k + 1) % 4) for k in range(10 ** 6)])
    sw_ms = ev_time(lambda: switch(*next(seq)), warm=4, reps=40)  # 44 calls: ends on level 0
    log(dict(part="inference", arm="switch_inplace", ms=sw_ms, linears=len(pairs)))
    bm = dict(base.named_modules())  # pure frozen weights (a resident fp16 copy in this deployment option)
    base_copy = [bm[qn].weight.detach().clone() for qn, m in lora.named_modules() if hasattr(m, "lora_A")]

    def remerge(j):
        for (W, m), w0 in zip(pairs, base_copy):
            W.weight.copy_(w0).add_(merged_delta(m, RANKS[j]).to(dt))
    log(dict(part="inference", arm="switch_from_base_copy", ms=ev_time(lambda: remerge(random.randrange(4)), 4, 40),
             extra_memory_gb=clip_bytes / 1e9))
    # drift: 200 random in-place switches, then compare with a fresh merge of the final level
    fresh = copy.deepcopy(base)
    fm = dict(fresh.named_modules())
    remerge(0)
    random.seed(0)
    cur = 0
    for _ in range(200):
        nxt = random.choice([k for k in range(4) if k != cur])
        switch(cur, nxt); cur = nxt
    for qn, m in lora.named_modules():
        if hasattr(m, "lora_A"):
            fm[qn].weight.add_(merged_delta(m, RANKS[cur]).to(dt))
    a, b = f(merged)(), f(fresh)()
    log(dict(part="inference", arm="switch_drift_200", out_rel_err=float((a.float() - b.float()).norm() /
                                                                       b.float().norm())))
    log(dict(part="memory", clip_fp16_gb=clip_bytes / 1e9, lora_factors_fp16_gb=lora_bytes / 1e9,
             four_merged_copies_gb=4 * clip_bytes / 1e9))


def training(name, bs, log):
    x = torch.randn(bs, 3, 336, 336, device="cuda", dtype=torch.bfloat16)

    def run(arm):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        v = load_clip(name, torch.bfloat16, RANDOM_INIT).cuda()
        v.requires_grad_(False)
        opt, ssa = None, None
        if arm == "ssa":
            ssa = SSA(v, LEVELS, RANKS, n_layers=23)
            for p in ssa.parameters():
                p.data = p.data.cuda(); p.requires_grad_(True)
            v.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
                "use_reentrant": False, "context_fn": ssa.checkpoint_context}); v.train()
            params = list(ssa.parameters())
        elif arm in ("full_ft", "m3_orig"):
            v.requires_grad_(True)
            v.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); v.train()
            params = list(v.parameters())
        else:
            v.eval(); params = []
        if params:
            opt = torch.optim.AdamW(params, lr=2e-5)

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if arm == "m3_frozen":
                    with torch.no_grad():
                        return v(pixel_values=x, output_hidden_states=True).hidden_states[-2]
                if arm == "full_ft":
                    loss = v(pixel_values=x, output_hidden_states=True).hidden_states[-2].float().pow(2).mean()
                else:
                    loss = 0
                    for n in LEVELS:
                        if ssa is not None:
                            ssa.set_budget(n)
                        loss = loss + v(pixel_values=x, output_hidden_states=True).hidden_states[-2].float().pow(2).mean()
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        ms = ev_time(step, warm=2, reps=8)
        log(dict(part="training", arm=arm, batch=bs, ms_per_step=ms, ms_per_sample=ms / bs,
                 trainable_params=sum(p.numel() for p in params), peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9))
        del v, opt, ssa
    for arm in ("m3_frozen", "ssa", "full_ft", "m3_orig"):
        try:
            run(arm)
        except torch.OutOfMemoryError as e:
            log(dict(part="training", arm=arm, batch=bs, error="OOM " + str(e)[:120]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision", default="openai/clip-vit-large-patch14-336")
    ap.add_argument("--train_batch", type=int, default=16)
    ap.add_argument("--delvlm", default=".")
    ap.add_argument("--train_only", action="store_true")
    ap.add_argument("--infer_only", action="store_true")
    ap.add_argument("--random_init", action="store_true", help="CLIP from its config (a dir or hub name), no weights")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fo = open(a.out, "a")

    def log(r):
        fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)
    log(dict(meta=True, device=torch.cuda.get_device_name(0), torch=torch.__version__, host=platform.node(),
             args=vars(a)))
    global RANDOM_INIT
    RANDOM_INIT = a.random_init
    if not a.train_only:
        inference(a.vision, log, a.random_init)
    if not a.infer_only:
        training(a.vision, a.train_batch, log)


if __name__ == "__main__":
    main()
