"""Summarise one run_g0_orin.sh results dir: python summarize_g0.py results/<stamp>

G0 (decode): Qwen3-1.7B at w = 0.5 must take <= 0.70x the full-width time per token (N = 576 context), per power
mode. Also: width curves of all backbones, prefill per budget, CLIP frozen / SSA unmerged / merged and switch cost,
memory fit and TTFT of the resident VLM, and mean VDD_IN power per phase (tegrastats, idle floor subtracted).
"""
import glob, json, os, re, sys
from datetime import datetime

G0 = 0.70


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def tegra_power(path):
    """[(epoch, VDD_IN mW)] from a tegrastats log; lines start with 'MM-DD-YYYY HH:MM:SS' on JetPack 6."""
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, errors="ignore"):
        m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)", line)
        p = re.search(r"VDD_IN (\d+)mW", line)
        if m and p:
            out.append((datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").timestamp(), int(p.group(1))))
    return out


def main(d):
    phases = jl(os.path.join(d, "phases.jsonl"))
    modes = sorted({p["mode"] for p in phases}, key=lambda m: ["MAXN_SUPER", "25W", "15W", "7W"].index(m)
                   if m in ("MAXN_SUPER", "25W", "15W", "7W") else 9)
    print(f"G0 summary: {d}\n")
    verdict = {}
    for mode in modes:
        print(f"=== power mode {mode}")
        rows = [r for r in jl(os.path.join(d, f"microbench_{mode}.jsonl")) if not r.get("meta")]
        best = {}
        for r in rows:  # prefer the native attention point; all_full where native could not be captured
            if r.get("decode_ms") is None:
                continue
            k = (os.path.basename(r["model"]), r["width"], r["N"])
            if k not in best or best[k].get("attn_mode") != "native":
                best[k] = r
        for model in sorted({k[0] for k in best}):
            Ns = sorted({k[2] for k in best if k[0] == model})
            Nd = max(Ns)
            full = best.get((model, 1.0, Nd))
            print(f"  {model}: decode ms/token at N={Nd} (ratio to w=1), prefill ms at N={Ns}")
            for w in sorted({k[1] for k in best if k[0] == model}, reverse=True):
                r = best.get((model, w, Nd))
                if r is None:
                    continue
                ratio = r["decode_ms"] / full["decode_ms"] if full else float("nan")
                pre = " ".join(f"{best[(model, w, n)]['prefill_ms']:.1f}" if (model, w, n) in best else "-" for n in Ns)
                flag = ""
                if model == "Qwen3-1.7B" and abs(w - 0.5) < 1e-9:
                    verdict[mode] = ratio
                    flag = "  <- G0 " + ("PASS" if ratio <= G0 else "FAIL") + f" (<= {G0})"
                print(f"    w={w:<4} decode {r['decode_ms']:6.2f} ({ratio:.2f})  {r['decode_weight_gb']:.2f} GB  "
                      f"prefill {pre}  [{r.get('attn_mode')}]{flag}")
        errs = [r for r in rows if r.get("error")]
        if errs:
            print(f"  ({len(errs)} points with errors, e.g. {errs[0].get('model')} w={errs[0].get('width')}: "
                  f"{str(errs[0].get('error'))[:90]})")
        s = [r for r in jl(os.path.join(d, f"ssa_{mode}.jsonl")) if r.get("part") == "inference"]
        if s:
            base = next((r for r in s if r["arm"] == "base"), {})
            un = [r for r in s if r["arm"] == "unmerged"]
            sw = next((r for r in s if r["arm"] == "switch_ssa_remerge"), {})
            print(f"  CLIP-L/336: frozen = merged SSA {base.get('graph_ms', 0):.1f} ms graph / "
                  f"{base.get('eager_ms', 0):.1f} eager; unmerged SSA graph "
                  + ", ".join(f"r{r['rank']} {r['graph_ms']:.1f}" for r in un)
                  + f"; budget switch (re-merge from base copy) {sw.get('ms', float('nan')):.1f} ms")
        labels = {"none": "1.7B + CLIP (frozen or trained) + KV", "unmerged": "1.7B + CLIP + LoRA factors (unmerged) + KV",
                  "merged": "1.7B + CLIP + merged SSA + base copy + KV",
                  "inplace": "1.7B + CLIP + merged SSA, in-place switch (no copy) + KV", "": "1.7B + CLIP + merged SSA + base copy + KV"}
        for v in ("none", "unmerged", "merged", "inplace", ""):  # "" = the older single-variant file
            m = jl(os.path.join(d, f"memfit_{mode}_{v}.jsonl" if v else f"memfit_{mode}.jsonl"))
            if not m:
                continue
            fit = next((r for r in m if r.get("part") == "fit"), None)
            peak = max((r.get("peak_gb", 0) for r in m if r.get("part") == "memory"), default=0)
            free = min((r.get("free_gb", 99) for r in m if r.get("part") == "memory"), default=0)
            ttft = [r for r in m if r.get("part") == "ttft" and "N" in r]
            dec = next((r for r in m if r.get("part") == "decode"), {})
            enc = next((r for r in m if r.get("part") == "ttft" and "encoder_graph_ms" in r and "N" not in r), {})
            status = "FITS" if fit and fit.get("ok") else ("OOM" if fit else "incomplete (no fit record)")
            print(f"  resident {labels[v]}: {status}; peak {peak:.2f} GB, min free {free:.2f} GB; encoder "
                  f"{enc.get('encoder_graph_ms', float('nan')):.1f} ms; decode {dec.get('decode_graph_ms', float('nan')):.1f} "
                  f"ms/token; switch {enc.get('ssa_switch_ms_median', float('nan')):.1f} ms")
            if ttft:
                print("    TTFT (encoder + prefill) per N: " + ", ".join(f"{r['N']}: {r['ttft_ms']:.0f} ms" for r in ttft))
        ve = [r for r in jl(os.path.join(d, f"venc_{mode}.jsonl")) if r.get("enc")]
        if ve:
            clip = next((r for r in ve if r["enc"].startswith("clip")), {})
            cg = clip.get("graph_ms", float("nan"))
            print(f"  vision encoders (graph ms, x CLIP): CLIP-336 {cg:.1f}; " + ", ".join(
                f"MNv5@{r['res']} {r['native_graph_ms']:.1f} ({r['native_graph_ms'] / cg:.2f}x)"
                for r in ve if r["enc"].startswith("mobilenet")))
        pw = tegra_power(os.path.join(d, f"tegrastats_{mode}.log"))
        if pw:
            def avg(ph):
                v = [p for t, p in pw if ph["start"] <= t <= ph["end"]]
                return sum(v) / len(v) if v else float("nan")
            ps = {p["phase"]: p for p in phases if p["mode"] == mode}
            idle = avg(ps["idle"]) if "idle" in ps else float("nan")
            print(f"  VDD_IN mean power: idle {idle:.0f} mW; " +
                  ", ".join(f"{k} {avg(v):.0f} mW (net {avg(v) - idle:.0f})" for k, v in ps.items() if k != "idle"))
        print()
    for mode, r in verdict.items():
        print(f"G0 decode [{mode}]: Qwen3-1.7B w=0.5 / w=1 = {r:.2f} -> {'PASS' if r <= G0 else 'FAIL'}")
    if not verdict:
        print("G0 decode: no Qwen3-1.7B w=0.5 point found")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/*"))[-1])
