"""Summarise one run_stage4_orin.sh results dir: python summarize_stage4.py results/<stamp> [g0_microbench.jsonl]

Tables: runtime decode/prefill LUT (and its ratio to the G0 standalone-model numbers when a G0 microbench file is
given), weight layout, achieved bandwidth, E4.1 request breakdown and the encoder share (G0 swap rule at N = 36,
w = 0.5), E2.11 uniform-narrow TTFT, E4.2 switching, E4.4 LUT error, energy per request, E4.3 batching, memory fit
of the deployment alternatives, and the G2 latency check (1.7B at w = 0.25 vs dense 0.6B).
"""
import glob, json, os, re, sys
from collections import defaultdict
from datetime import datetime


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip() and l.startswith("{")] if os.path.exists(p) else []


def tegra(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, errors="ignore"):
        m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)", line)
        p = re.search(r"VDD_IN (\d+)mW", line)
        if m and p:
            out.append((datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").timestamp(), int(p.group(1))))
    return out


def mean_w(samples, t0, t1):
    v = [p for t, p in samples if t0 + 1 <= t <= t1 - 1]  # 1 s timestamps: trim one second at each edge
    return (sum(v) / len(v) / 1e3, len(v)) if v else (None, 0)


def main(d, g0=None):
    phases = jl(os.path.join(d, "phases.jsonl"))
    modes = [m for m in ("MAXN_SUPER", "25W", "15W", "7W") if any(p["mode"] == m for p in phases)]
    print(f"Stage 4 (no checkpoints) summary: {d}\n")
    for p in phases:
        if p["rc"] != 0:
            print(f"  phase {p['mode']}/{p['phase']} exited {p['rc']}")
    for mode in modes:
        print(f"\n=================== power mode {mode}")
        lut = [r for r in jl(os.path.join(d, f"lut_{mode}.jsonl")) if not r.get("meta")]
        g0d = {}
        if g0:
            for r in jl(g0.replace("{mode}", mode)):
                if r.get("decode_ms") and r.get("attn_mode", "native") == "native":
                    g0d[(os.path.basename(r["model"]), r["width"], r["N"])] = r
        for model in sorted({r["model"] for r in lut if "model" in r}):
            for layout in ("prefix", "hf"):
                dec = {(r["N"], r["w_d"]): r for r in lut if r.get("part") == "decode" and r["model"] == model
                       and r["layout"] == layout}
                pre = {(r["N"], r["w_p"]): r for r in lut if r.get("part") == "prefill" and r["model"] == model
                       and r["layout"] == layout}
                if not dec:
                    continue
                Ns = sorted({k[0] for k in dec}, reverse=True)
                Ws = sorted({k[1] for k in dec}, reverse=True)
                print(f"\n{model}, layout {layout}: decode ms/token (burst; ratio to w=1) [GB/s achieved]"
                      + ("  {G0 standalone ms}" if g0d else ""))
                for N in Ns:
                    full = dec[(N, 1.0)]["burst_ms"] if (N, 1.0) in dec else None
                    cells = []
                    for w in Ws:
                        r = dec.get((N, w))
                        if not r:
                            cells.append("-"); continue
                        c = f"{r['burst_ms']:.1f} ({r['burst_ms'] / full:.2f}) [{r['achieved_gbps']:.0f}]"
                        gr = g0d.get((model, w, N))
                        if gr:
                            c += f" {{{gr['decode_ms']:.1f}}}"
                        cells.append(c)
                    print(f"  N={N:4d}: " + " | ".join(f"w={w}: {c}" for w, c in zip(Ws, cells)))
                print(f"{model}, layout {layout}: prefill ms (graph) by w_p")
                for N in Ns:
                    print(f"  N={N:4d}: " + " | ".join(f"w_p={w}: {pre[(N, w)]['ms']:.1f}" for w in Ws if (N, w) in pre))
                caps = [r for r in dec.values()] + [r for r in pre.values()]
                print(f"  graph capture: decode {sum(r['capture_s'] for r in dec.values()) / len(dec):.2f} s, "
                      f"{sum(r['graph_reserved_mb'] for r in dec.values()) / len(dec):.1f} MB each; prefill "
                      f"{sum(r['capture_s'] for r in pre.values()) / max(1, len(pre)):.2f} s, "
                      f"{sum(r['graph_reserved_mb'] for r in pre.values()) / max(1, len(pre)):.1f} MB each")

        e2e = jl(os.path.join(d, f"e2e_{mode}.jsonl"))
        if e2e:
            req = [r for r in e2e if r.get("part") == "request"]
            print("\nE4.1 request breakdown, prefill wide (w_p = 1): total ms = enc + prefill + decode; decode share")
            for r in req:
                if r["w_p"] != 1.0:
                    continue
                tot = r["enc_ms"] + r["prefill_ms"] + r["decode_ms"]
                print(f"  N={r['N']:3d} w_d={r['w_d']:.2f} n={r['n']:3d}: {tot:8.1f} = {r['enc_ms']:.1f} + "
                      f"{r['prefill_ms']:.1f} + {r['decode_ms']:.1f}  (enc {r['enc_ms'] / tot:.0%}, dec "
                      f"{r['decode_ms'] / tot:.0%})")
            sw = [r for r in req if r["w_p"] == 1.0 and r["N"] == 36 and abs(r["w_d"] - 0.5) < 1e-9]
            if sw:
                print("  G0 encoder-swap rule (CLIP > 35% of end-to-end at N=36, w=0.5): "
                      + ", ".join(f"n={r['n']}: {r['enc_ms'] / (r['enc_ms'] + r['prefill_ms'] + r['decode_ms']):.0%}"
                                  for r in sw))
            uni = {(r["N"], r["w_d"], r["n"]): r for r in req if r["w_p"] == r["w_d"] and r["w_p"] < 1}
            wide = {(r["N"], r["w_d"], r["n"]): r for r in req if r["w_p"] == 1.0}
            if uni:
                print("\nE2.11 uniform-narrow (w_p = w_d) vs prefill-wide: prefill ms, request total ms (n = 64)")
                for (N, w, n), r in sorted(uni.items(), key=lambda x: (-x[0][0], -x[0][1], x[0][2])):
                    if n != 64 or (N, w, n) not in wide:
                        continue
                    q = wide[(N, w, n)]
                    qt = q["enc_ms"] + q["prefill_ms"] + q["decode_ms"]
                    print(f"  N={N:3d} w={w:.2f}: prefill {r['prefill_ms']:.1f} vs {q['prefill_ms']:.1f} "
                          f"({r['prefill_ms'] / q['prefill_ms']:.2f}x); total {r['total_ms']:.0f} vs {qt:.0f} "
                          f"({r['total_ms'] / qt:.2f}x)")
            for r in e2e:
                if r.get("part") in ("switch_between", "switch_select_us", "narrow_mid_decode", "widen_reprefill",
                                     "lutval_summary"):
                    print("  " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
            mem = [r for r in e2e if r.get("part") == "memory"]
            for r in mem:
                print(f"  memory {r['at']}: allocated {r['allocated_gb']:.2f} GB, reserved {r['reserved_gb']:.2f}, "
                      f"free {r['free_gb']:.2f}")
            caps = [r for r in e2e if r.get("part") == "capture"]
            if caps:
                print(f"  {len(caps)} graphs captured in {sum(r['capture_s'] for r in caps):.1f} s, "
                      f"{sum(r['graph_reserved_mb'] for r in caps):.0f} MB reserved by capture")
            ts = tegra(os.path.join(d, f"tegrastats_{mode}.log"))
            idle = [p for p in phases if p["mode"] == mode and p["phase"] == "idle"]
            p_idle = mean_w(ts, idle[0]["start"], idle[0]["end"])[0] if idle and ts else None
            wins = [r for r in e2e if r.get("part") == "energy_window"]
            if wins and p_idle:
                print(f"\nEnergy per request (n = 64), VDD_IN minus idle {p_idle:.2f} W (approximate)")
                for r in wins:
                    pw, k = mean_w(ts, r["start"], r["end"])
                    if pw is None:
                        continue
                    j = (pw - p_idle) * r["ms_per_request"] / 1e3
                    print(f"  N={r['N']:3d} w_d={r['w_d']:.2f}: {r['ms_per_request']:.0f} ms/request, "
                          f"{pw - p_idle:.2f} W net, {j:.2f} J/request net ({pw * r['ms_per_request'] / 1e3:.2f} J gross)"
                          f" [{k} samples]")
        bat = [r for r in jl(os.path.join(d, f"batch_{mode}.jsonl")) if r.get("part") in ("batch", "fit")]
        if bat:
            print("\nE4.3 batched decode: ms/step, tokens/s, KV GB (window N+304)")
            for r in bat:
                if r["part"] == "batch":
                    print(f"  {r.get('layout', 'prefix'):6s} B={r['B']:2d} N={r['N']:3d} w_d={r['w_d']:.2f}: {r['decode_ms_per_step']:.1f} ms/step, "
                          f"{r['tokens_per_s']:.0f} tok/s, KV {r['kv_gb']:.2f} GB")
                else:
                    print(f"  fit {r['variant']}: {r['ok']}  free {r.get('free_gb', float('nan')):.2f} GB "
                          f"{r.get('error', '')[:80]}")
        alt = jl(os.path.join(d, f"altmem_{mode}.jsonl"))
        if alt:
            print("\nDeployment alternatives (CLIP + 1.7B + KV + graphs resident, plus the extra weights)")
            for r in alt:
                if r.get("part") == "altmem":
                    print("  " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
                if r.get("part") == "fit":
                    print(f"  fit {r['variant']}: {r['ok']}  free {r.get('free_gb', float('nan')):.2f} GB, peak "
                          f"{r.get('peak_gb', float('nan')):.2f} GB {r.get('error', '')[:80]}")
        # G2 latency half: 1.7B at w=0.25 vs dense 0.6B at full width, N = 576
        d17 = {r["w_d"]: r for r in lut if r.get("part") == "decode" and r["model"] == "Qwen3-1.7B"
               and r["layout"] == "prefix" and r["N"] == 576}
        d06 = {r["w_d"]: r for r in lut if r.get("part") == "decode" and r["model"] == "Qwen3-0.6B" and r["N"] == 576}
        if 0.25 in d17 and 1.0 in d06:
            print(f"\nG2 latency: 1.7B w=0.25 {d17[0.25]['burst_ms']:.1f} ms/token vs dense 0.6B "
                  f"{d06[1.0]['burst_ms']:.1f}; 1.7B w=0.5 {d17[0.5]['burst_ms']:.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
