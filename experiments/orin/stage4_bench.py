"""Stage 4 on the Orin with random weights (everything here is independent of trained values), through the planned
runtime (elastic_runtime.ElasticQwen3: one weight copy, width = views, full static KV cache, CUDA graphs).

Subcommands (one process each; run_stage4_orin.sh drives them):
  lut     prefill ms per (N, w_p) and decode ms/token per (N, w_d) for one backbone and weight layout, plus graph
          capture time/memory and achieved bandwidth. Decode is timed per replay (median, p95) and as a burst of
          back-to-back replays (the generation loop: no host sync between tokens).
  e2e     the resident VLM (CLIP-L/336 + projector + Qwen3-1.7B + KV, every point's graphs captured), parts:
            breakdown  E4.1: encoder / prefill / decode time per request at (N, w_d) and n = 1/16/64/256 answer tokens;
                       E2.11: the same with uniform-narrow prefill (w_p = w_d) for TTFT
            switch     E4.2: switching between points, narrowing mid-decode, the re-prefill a widening would need
            lutval     E4.4: 200 held-out random requests (random N, w_d, n, 25% narrowed mid-decode) against the
                       lookup-table model T = T_enc + T_pre(N, w_p) + sum T_dec(N, w)
            energy     back-to-back requests (n = 64) for --energy_s seconds per point; windows for tegrastats
  batch   E4.3: decode at batch B (B prompts at the same point), with CLIP resident; OOM -> fit false
  altmem  memory fit of deployment alternatives next to ours: OverFill-style second 50%-width decoder (shared or own
          embeddings), two separate models (1.7B + dense 0.6B), one copy per width (TensorRT-style engines)
"""
import argparse, json, math, os, platform, random, statistics, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, CLIPVisionConfig, CLIPVisionModel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from elastic_runtime import ElasticQwen3, Spec  # noqa: E402

DT = torch.float16
OUT = {}


def log(r):
    OUT["fo"].write(json.dumps(r) + "\n"); OUT["fo"].flush(); print(json.dumps(r), flush=True)


def memrec(tag):
    free, total = torch.cuda.mem_get_info()
    return dict(part="memory", at=tag, allocated_gb=torch.cuda.memory_allocated() / 1e9,
                reserved_gb=torch.cuda.memory_reserved() / 1e9, peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                free_gb=free / 1e9, total_gb=total / 1e9)


def ev_time(fn, warm=3, reps=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort()
    return statistics.median(ts), ts[max(0, math.ceil(0.95 * len(ts)) - 1)]


def timed_capture(make):
    torch.cuda.synchronize()
    r0, t0 = torch.cuda.memory_reserved(), time.perf_counter()
    g = make()
    torch.cuda.synchronize()
    return g, dict(capture_s=time.perf_counter() - t0, graph_reserved_mb=(torch.cuda.memory_reserved() - r0) / 1e6)


def decode_timing(rt, g, T, reps=100, burst=64):
    """Per-replay median/p95 (cur reset to T every 50 steps, outside the timing) and a burst of back-to-back replays."""
    ts = []
    for c in range(0, reps + 10, 50):
        rt.cur.fill_(T)
        for i in range(min(50, reps + 10 - c)):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); g.replay(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    ts = sorted(ts[10:])
    rt.cur.fill_(T)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(burst):
        g.replay()
    e.record(); e.synchronize()
    rt.cur.fill_(T)
    return statistics.median(ts), ts[math.ceil(0.95 * len(ts)) - 1], s.elapsed_time(e) / burst


def sliced(cfg, w):
    import copy
    s, c = Spec(cfg), copy.deepcopy(cfg)
    c.num_attention_heads, c.num_key_value_heads, c.intermediate_size = s.heads(w), s.groups(w), s.ffn(w)
    c.head_dim = s.hd
    return c


# ---------------------------------------------------------------------------------------------------- lut
@torch.no_grad()
def cmd_lut(a):
    cfg = AutoConfig.from_pretrained(a.llm)
    s = Spec(cfg)
    P, A = a.prompt, a.answer
    rt = ElasticQwen3(cfg, max_len=max(a.vis) + P + A + 8, layout=a.layout)
    log(dict(part="lut_meta", model=os.path.basename(a.llm), layout=a.layout, weight_gb=rt.weight_bytes() / 1e9,
             prompt=P, answer_window=A, **{k: v for k, v in memrec("weights + kv").items() if k != "part"}))
    for N in a.vis:
        T, win = N + P, N + P + A
        inp = torch.randn(1, T, s.H, device="cuda", dtype=DT) * 0.02
        for w in a.widths:
            g, cap = timed_capture(lambda: rt.graph_prefill(inp, w, private=True))
            ms, p95 = ev_time(g.replay)
            log(dict(part="prefill", model=os.path.basename(a.llm), layout=a.layout, N=N, T=T, w_p=w, ms=ms,
                     p95_ms=p95, **cap))
            del g
        g = rt.graph_prefill(inp, 1.0, private=True); g.replay(); del g          # cache filled at full width, cur = T
        for w in a.widths:
            g, cap = timed_capture(lambda: rt.graph_decode(w, win, private=True))
            med, p95, burst = decode_timing(rt, g, T)
            b = s.decode_bytes(w, ctx=win)
            log(dict(part="decode", model=os.path.basename(a.llm), layout=a.layout, N=N, win=win, w_d=w, ms=med,
                     p95_ms=p95, burst_ms=burst, bytes_gb=b / 1e9, weights_gb=s.decode_bytes(w) / 1e9,
                     achieved_gbps=b / 1e6 / burst, **cap))
            del g
    log(memrec("end"))


# ---------------------------------------------------------------------------------------------------- e2e
def pool(x, n):
    b, L, c = x.shape
    side, k = math.isqrt(L), int(math.sqrt(L / n))
    if n == L:
        return x
    g = x.reshape(b, side, side, c).permute(0, 3, 1, 2)
    return F.avg_pool2d(g, k, k).permute(0, 2, 3, 1).reshape(b, n, c)


class VLM:
    """CLIP + projector + runtime, every point captured: encoder (1), prefill per (N, w_p), decode per (N, w_d)."""

    def __init__(self, a, batch=1, prefill_widths=None, extra=None):
        self.a, self.P, self.A = a, a.prompt, a.answer
        cfg = AutoConfig.from_pretrained(a.llm)
        self.s = Spec(cfg)
        self.vis = CLIPVisionModel(CLIPVisionConfig.from_pretrained(a.vision)).to("cuda", DT).eval()
        H, V = cfg.hidden_size, self.vis.config.hidden_size
        self.proj = nn.Sequential(nn.Linear(V, H), nn.GELU(), nn.Linear(H, H)).to("cuda", DT)
        self.rt = ElasticQwen3(cfg, max_len=max(a.vis) + self.P + self.A + 8, batch=batch, layout=a.layout)
        self.extra = extra(self) if extra else None
        log(memrec("weights + kv resident"))
        self.px = torch.randn(batch, 3, 336, 336, device="cuda", dtype=DT)
        self.feats = torch.zeros(batch, 576, H, device="cuda", dtype=DT)
        self.prompt = torch.randn(batch, self.P, H, device="cuda", dtype=DT) * 0.02
        self.caps = []

        def enc():
            self.feats.copy_(self.proj(self.vis(pixel_values=self.px, output_hidden_states=True).hidden_states[-2][:, 1:]))
        self.g_enc, cap = timed_capture(lambda: self.rt._capture(enc))
        self.caps.append(dict(kind="encoder", **cap))
        self.g_enc.replay()
        self.inp, self.g_pre, self.g_dec = {}, {}, {}
        for N in a.vis:
            self.inp[N] = torch.zeros(batch, N + self.P, H, device="cuda", dtype=DT)
            for w in (prefill_widths or a.widths):
                self.g_pre[(N, w)], cap = timed_capture(lambda: self.rt._capture(lambda: self._prefill(N, w)))
                self.caps.append(dict(kind="prefill", N=N, w=w, **cap))
            for w in a.widths:
                self.g_dec[(N, w)], cap = timed_capture(lambda: self.rt.graph_decode(w, N + self.P + self.A))
                self.caps.append(dict(kind="decode", N=N, w=w, **cap))
        log(memrec(f"all graphs captured ({len(self.caps)})"))

    def _prefill(self, N, w):
        inp = self.inp[N]
        inp[:, :N] = pool(self.feats, N)
        inp[:, N:] = self.prompt
        self.rt.tok.copy_(self.rt.prefill_logits(inp, w).argmax(-1, keepdim=True))

    def request(self, N, w_p, sched):
        """sched: [(w, steps)], widths non-increasing. Returns (enc, prefill, decode) ms of one request."""
        e = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        e[0].record(); self.g_enc.replay(); e[1].record(); self.g_pre[(N, w_p)].replay(); e[2].record()
        for w, k in sched:
            g = self.g_dec[(N, w)]
            for _ in range(k):
                g.replay()
        e[3].record(); e[3].synchronize()
        return e[0].elapsed_time(e[1]), e[1].elapsed_time(e[2]), e[2].elapsed_time(e[3])


def reps_for(n):
    return 3 if n >= 256 else 5 if n >= 64 else 10


@torch.no_grad()
def cmd_e2e(a):
    parts = a.parts.split(",")
    # resident: encoder + prefill at w_p = 1 per N + decode per (N, w_d). All 16 (N, w_p) prefill graphs on top do not
    # fit next to CLIP + 1.7B on 8 GB (OOM at 4.86 GB reserved, run 20261210_140806); uniform-narrow prefill graphs
    # are captured one at a time below (private pool, deleted after use).
    m = VLM(a, prefill_widths=[1.0])
    for c in m.caps:
        log(dict(part="capture", **c))
    W, Ns = sorted(a.widths, reverse=True), a.vis
    lut = {}
    if "breakdown" in parts or "lutval" in parts:
        for N in Ns:
            for w in W:
                for n in a.answers:
                    m.request(N, 1.0, [(w, n - 1)])            # warm
                    rs = [m.request(N, 1.0, [(w, n - 1)]) for _ in range(reps_for(n))]
                    enc, pre, dec = (statistics.median(x) for x in zip(*rs))
                    tot = sorted(sum(r) for r in rs)
                    log(dict(part="request", N=N, w_p=1.0, w_d=w, n=n, enc_ms=enc, prefill_ms=pre, decode_ms=dec,
                             total_ms=statistics.median(tot), total_max_ms=tot[-1], reps=len(rs),
                             dec_per_tok_ms=dec / (n - 1) if n > 1 else None))
                    if n == max(a.answers):
                        lut[("dec", N, w)] = dec / (n - 1)
                        lut[("enc",)] = enc
                    if n == min(a.answers):
                        lut[("pre", N, 1.0)] = pre
            if "breakdown" in parts:   # E2.11: uniform-narrow prefill (w_p = w_d < 1): TTFT and a 64-token request
                for w in W[1:]:
                    gp, cap = timed_capture(lambda: m.rt._capture(lambda: m._prefill(N, w), private=True))
                    m.g_pre[(N, w)] = gp
                    log(dict(part="capture", kind="prefill_uniform", N=N, w=w, **cap))
                    for n in (1, 64):
                        m.request(N, w, [(w, n - 1)])
                        rs = [m.request(N, w, [(w, n - 1)]) for _ in range(reps_for(n))]
                        enc, pre, dec = (statistics.median(x) for x in zip(*rs))
                        log(dict(part="request", N=N, w_p=w, w_d=w, n=n, enc_ms=enc, prefill_ms=pre, decode_ms=dec,
                                 total_ms=enc + pre + dec, reps=len(rs)))
                    del m.g_pre[(N, w)], gp
    if "switch" in parts:
        n = 16
        for N in (Ns[0], Ns[-1]):  # same point repeated vs alternating between two widths (and two budgets)
            same = [sum(m.request(N, 1.0, [(1.0, n - 1)])) for _ in range(20)]
            alt = []
            for i in range(20):
                alt.append(sum(m.request(N, 1.0, [(1.0 if i % 2 else 0.25, n - 1)])))
            alt_full = [x for i, x in enumerate(alt) if i % 2]
            log(dict(part="switch_between", N=N, same_point_ms=statistics.median(same),
                     after_switch_ms=statistics.median(alt_full), n=n))
        t0 = time.perf_counter()
        for _ in range(10000):
            _ = m.g_dec[(Ns[0], W[-1])]
        log(dict(part="switch_select_us", us=(time.perf_counter() - t0) / 10000 * 1e6))
        for N in Ns:   # narrow mid-decode: 64 tokens at 1.0 then 64 at 0.5 (predicted from per-point burst rates)
            for w2 in W[1:]:
                rs = [m.request(N, 1.0, [(1.0, 63), (w2, 64)]) for _ in range(4)][1:]
                one = [m.request(N, 1.0, [(1.0, 63)]) for _ in range(4)][1:]
                two = [m.request(N, 1.0, [(w2, 64)]) for _ in range(4)][1:]
                meas = statistics.median(r[2] for r in rs)
                pred = statistics.median(r[2] for r in one) + statistics.median(r[2] for r in two)
                log(dict(part="narrow_mid_decode", N=N, w_from=1.0, w_to=w2, steps=(63, 64), decode_ms=meas,
                         sum_of_parts_ms=pred, overhead_ms=meas - pred))
        # widening: the request must re-run prefill over prompt + generated tokens at the wider width
        for N in (Ns[0], Ns[-1]):
            for k in (16, 64, 256):
                T2 = N + a.prompt + k
                if T2 + 8 > m.rt.max_len:
                    continue
                inp = torch.randn(1, T2, m.s.H, device="cuda", dtype=DT) * 0.02
                g = m.rt.graph_prefill(inp, 1.0, private=True)
                ms, p95 = ev_time(g.replay, 2, 10)
                log(dict(part="widen_reprefill", N=N, generated=k, T=T2, reprefill_ms=ms,
                         decode_ms_per_tok_w1=lut.get(("dec", N, 1.0))))
                del g
    if "lutval" in parts and lut:
        rng = random.Random(0)
        errs = []
        for i in range(a.lutval_n):
            N, w0 = rng.choice(Ns), rng.choice(W)
            n = max(1, min(a.answer, round(math.exp(rng.uniform(0, math.log(a.answer))))))
            sched = [(w0, n - 1)]
            lower = [w for w in W if w < w0]
            if lower and n > 2 and rng.random() < 0.25:
                k = rng.randint(1, n - 2)
                sched = [(w0, k), (rng.choice(lower), n - 1 - k)]
            pred = lut[("enc",)] + lut[("pre", N, 1.0)] + sum(lut[("dec", N, w)] * k for w, k in sched)
            enc, pre, dec = m.request(N, 1.0, sched)
            meas = enc + pre + dec
            errs.append(abs(meas - pred) / meas)
            log(dict(part="lutval", i=i, N=N, sched=sched, n=n, measured_ms=meas, predicted_ms=pred,
                     rel_err=(pred - meas) / meas))
        errs.sort()
        log(dict(part="lutval_summary", n=len(errs), median_abs_err=statistics.median(errs),
                 p95_abs_err=errs[math.ceil(0.95 * len(errs)) - 1], max_abs_err=errs[-1]))
    if "energy" in parts:
        n = 64
        for N in Ns:
            for w in W:
                for _ in range(2):
                    m.request(N, 1.0, [(w, n - 1)])
                torch.cuda.synchronize()
                t0, k = time.time(), 0
                while time.time() - t0 < a.energy_s:
                    m.request(N, 1.0, [(w, n - 1)]); k += 1
                t1 = time.time()
                log(dict(part="energy_window", N=N, w_d=w, n=n, start=t0, end=t1, requests=k,
                         ms_per_request=1e3 * (t1 - t0) / k))
                time.sleep(2)
    log(memrec("end"))


# ---------------------------------------------------------------------------------------------------- batch
@torch.no_grad()
def cmd_batch(a):
    m = VLM(a, batch=a.batch, prefill_widths=[1.0])
    s = m.s
    for N in a.vis:
        T, win = N + a.prompt, N + a.prompt + a.answer
        pre = ev_time(m.g_pre[(N, 1.0)].replay, 2, 5)[0]
        for w in sorted(a.widths, reverse=True):
            _, _, burst = decode_timing(m.rt, m.g_dec[(N, w)], T, reps=20, burst=32)
            log(dict(part="batch", layout=a.layout, B=a.batch, N=N, w_d=w, prefill_ms=pre, decode_ms_per_step=burst,
                     tokens_per_s=a.batch * 1e3 / burst, kv_gb=s.kv_bytes(win, 1.0, a.batch) / 1e9,
                     kv_gb_at_wd=s.kv_bytes(win, w, a.batch) / 1e9))
    log(dict(part="fit", variant=f"batch{a.batch}", ok=True, **{k: v for k, v in memrec("end").items() if k != "part"}))


# ---------------------------------------------------------------------------------------------------- altmem
@torch.no_grad()
def cmd_altmem(a):
    cfg = AutoConfig.from_pretrained(a.llm)
    L = max(a.vis) + a.prompt + a.answer + 8
    v = a.variant

    def extra(m):
        if v == "ours":
            return []
        if v == "overfill_shared":   # separate 50%-width decoder, embeddings/LM head shared with the full model
            return [ElasticQwen3(sliced(cfg, 0.5), max_len=L, emb=m.rt.emb, seed=1)]
        if v == "overfill_own":
            return [ElasticQwen3(sliced(cfg, 0.5), max_len=L, seed=1)]
        if v == "two_models":        # independently trained dense 0.6B VLM next to the 1.7B (E3.2 deployment)
            return [ElasticQwen3(AutoConfig.from_pretrained(a.small), max_len=L, seed=1)]
        if v == "copy_per_width":    # one standalone copy per width (TensorRT-style engine per width)
            return [ElasticQwen3(sliced(cfg, w), max_len=L, seed=i) for i, w in enumerate((0.75, 0.5, 0.25))]
        raise ValueError(v)
    a.vis, a.widths = [576], [1.0, 0.5]
    m = VLM(a, prefill_widths=[1.0], extra=extra)
    rec = dict(part="altmem", variant=v, extra_weight_gb=sum(x.weight_bytes() for x in m.extra) / 1e9
               - (m.rt.emb.numel() * 2 / 1e9 if v == "overfill_shared" else 0))
    m.request(576, 1.0, [(1.0, 63)])
    rec["request_ms_n64_w1"] = sum(m.request(576, 1.0, [(1.0, 63)]))
    for i, x in enumerate(m.extra):   # the extra decoder's own decode step, to show it is resident and runs
        T = 576 + a.prompt
        x.cur.fill_(T)
        g = x.graph_decode(1.0, T + a.answer, private=True)
        rec[f"extra{i}_decode_ms"] = decode_timing(x, g, T, reps=20, burst=16)[2]
        del g
    log(rec)
    log(dict(part="fit", variant=v, ok=True, **{k: v_ for k, v_ in memrec("end").items() if k != "part"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lut", "e2e", "batch", "altmem"])
    ap.add_argument("--llm", default=os.path.join(HERE, "configs/Qwen3-1.7B"))
    ap.add_argument("--small", default=os.path.join(HERE, "configs/Qwen3-0.6B"))
    ap.add_argument("--vision", default=os.path.join(HERE, "configs/clip-vit-large-patch14-336"))
    ap.add_argument("--layout", default="prefix", choices=["prefix", "hf"])
    ap.add_argument("--vis", nargs="+", type=int, default=[576, 144, 36, 9])
    ap.add_argument("--widths", nargs="+", type=float, default=[1.0, 0.75, 0.5, 0.25])
    ap.add_argument("--answers", nargs="+", type=int, default=[1, 16, 64, 256])
    ap.add_argument("--prompt", type=int, default=48)
    ap.add_argument("--answer", type=int, default=256, help="decode window: attention reads N + prompt + this")
    ap.add_argument("--parts", default="breakdown,switch,lutval,energy")
    ap.add_argument("--lutval_n", type=int, default=200)
    ap.add_argument("--energy_s", type=float, default=20)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--variant", default="ours")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    OUT["fo"] = open(a.out, "a")
    log(dict(meta=True, script="stage4_bench", cmd=a.cmd, device=torch.cuda.get_device_name(0),
             torch=torch.__version__, transformers=__import__("transformers").__version__, host=platform.node(),
             args=vars(a)))
    torch.manual_seed(0)
    try:
        dict(lut=cmd_lut, e2e=cmd_e2e, batch=cmd_batch, altmem=cmd_altmem)[a.cmd](a)
    except (torch.OutOfMemoryError, RuntimeError) as e:  # this Jetson torch build: OOM shows as the NVML assert
        if isinstance(e, torch.OutOfMemoryError) or "NVML_SUCCESS" in str(e) or "out of memory" in str(e).lower():
            try:
                mr = memrec("at failure")
            except Exception:
                mr = {}
            log(dict(part="fit", variant=a.variant if a.cmd == "altmem" else f"{a.cmd}{a.batch}", ok=False,
                     error=f"{type(e).__name__}: {str(e)[:200]}", **{k: v for k, v in mr.items() if k != "part"}))
            sys.exit(3)
        raise


if __name__ == "__main__":
    main()
