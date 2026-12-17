"""Vision encoder latency: CLIP ViT-L/14-336 (DelVLM's default) vs MobileNetV5-300M (Gemma 3n) at 256/512/768 px.

Batch 1, eager and as one CUDA graph, frozen inference. Random weights from configs (no download; the kernels and
timings equal the trained encoders'). For MobileNetV5 it times both:
  native   timm forward_features: MSFA pooled to 16 x 16 = 256 tokens (what Gemma 3n uses)
  fused    the MSFA fused map before its pooling (what DelVLM pools per budget, delvlm/vision.py); budgets then cost
           one avg-pool + RMSNorm each (timed separately, 'pool_ms' per budget)
Also parameters, GMACs (torch FlopCounterMode / 2) and peak memory.

  python vision_encoder_bench.py --clip_config ../orin/configs/clip-vit-large-patch14-336 --out x.jsonl
"""
import argparse, json, math, platform, statistics

import torch
import torch.nn.functional as F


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


def gmacs(fn):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 2e9


def mnv5_fused(m, x):
    inter, idx = [], 0
    x = m.conv_stem(x)
    if idx in m.msfa_indices:
        inter.append(x)
    for blk in m.blocks:
        idx += 1
        x = blk(x)
        if idx in m.msfa_indices:
            inter.append(x)
    hi = inter[0].shape[-2:]
    inter = [F.interpolate(t, size=hi, mode=m.msfa.interpolation_mode) if t.shape[-2] < hi[0] else t for t in inter]
    return m.msfa.ffn(torch.cat(inter, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip_config", default="openai/clip-vit-large-patch14-336")
    ap.add_argument("--mnv5", default="mobilenetv5_300m")
    ap.add_argument("--res", default="256,512,768")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--no_clip", action="store_true")
    ap.add_argument("--channels_last", action="store_true", help="MobileNetV5 in NHWC (tensor-core friendly convs)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    fo = open(a.out, "a")

    def log(r):
        fo.write(json.dumps(r) + "\n"); fo.flush(); print(json.dumps(r), flush=True)

    import timm
    log(dict(meta=True, device=torch.cuda.get_device_name(0), torch=torch.__version__, timm=timm.__version__,
             host=platform.node(), args=vars(a)))
    torch.manual_seed(0)
    with torch.no_grad():
        if not a.no_clip:
            from transformers import CLIPVisionConfig, CLIPVisionModel
            clip = CLIPVisionModel(CLIPVisionConfig.from_pretrained(a.clip_config)).to("cuda", dt).eval()
            x = torch.randn(1, 3, 336, 336, device="cuda", dtype=dt)
            f = lambda: clip(pixel_values=x, output_hidden_states=True).hidden_states[-2]  # noqa: E731
            torch.cuda.reset_peak_memory_stats()
            log(dict(enc="clip_l14_336", res=336, tokens=576, eager_ms=ev_time(f), graph_ms=graph_time(f),
                     gmacs=gmacs(f), params_m=sum(p.numel() for p in clip.parameters()) / 1e6,
                     peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9))
            del clip; torch.cuda.empty_cache()
        m = timm.create_model(a.mnv5, pretrained=False, num_classes=0).to("cuda", dt).eval()
        mf = torch.channels_last if a.channels_last else torch.contiguous_format
        m = m.to(memory_format=mf)
        pm = sum(p.numel() for p in m.parameters()) / 1e6
        for res in [int(r) for r in a.res.split(",")]:
            x = torch.randn(1, 3, res, res, device="cuda", dtype=dt).contiguous(memory_format=mf)
            torch.cuda.reset_peak_memory_stats()
            nat = lambda: m.forward_features(x)  # noqa: E731
            fus = lambda: mnv5_fused(m, x)  # noqa: E731
            g = fus()
            side = g.shape[-1]
            pools = {}
            for s in [d for d in range(1, side + 1) if side % d == 0 and d >= 3]:
                fp = lambda s=s: m.msfa.norm(F.avg_pool2d(g, side // s, side // s) if s != side else g)  # noqa: E731
                pools[s * s] = round(graph_time(fp), 4)
            log(dict(enc="mobilenetv5_300m", res=res, channels_last=a.channels_last, native_tokens=256, fused_grid=side * side,
                     native_eager_ms=ev_time(nat), native_graph_ms=graph_time(nat),
                     fused_eager_ms=ev_time(fus), fused_graph_ms=graph_time(fus), pool_ms=pools,
                     gmacs=gmacs(nat), params_m=pm, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9))


if __name__ == "__main__":
    main()
