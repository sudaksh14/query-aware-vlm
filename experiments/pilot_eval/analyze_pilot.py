"""Tabulate the 0.6B pilot evaluation (short-answer sweep + width fidelity) from results/pilot_eval/.
Short-answer average = mean of GQA, POPE F1, SQA-img, TextVQA (all %) and MME perception / 20 (% of 2000).
  python experiments/pilot_eval/analyze_pilot.py [results/pilot_eval]
"""
import glob
import json
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/pilot_eval"
COLS = ["gqa", "mme_p", "mme_c", "pope_f1", "sqa", "textvqa", "avg", "gen"]


def read(path):
    r = json.load(open(path, encoding="utf-8"))["results"]
    v = {"gqa": 100 * r["gqa"]["exact_match,none"], "mme_p": r["mme"]["mme_percetion_score,none"],
         "mme_c": r["mme"]["mme_cognition_score,none"], "pope_f1": 100 * r["pope"]["pope_f1_score,none"],
         "sqa": 100 * r["scienceqa_img"]["exact_match,none"], "textvqa": 100 * r["textvqa_val"]["exact_match,none"]}
    v["avg"] = (v["gqa"] + v["pope_f1"] + v["sqa"] + v["textvqa"] + v["mme_p"] / 20) / 5
    v["gen"] = {t: r[t].get("mean_gen_len,efficiency") for t in r}
    return v


rows = {}
for p in glob.glob(f"{ROOT}/q06-*/N*/*/results.json"):
    ck = p.replace("\\", "/").split("/")[-4]
    m = re.match(r"N(\d+)_wp([\d.]+)_wd([\d.]+)_bs1", p.replace("\\", "/").split("/")[-3])
    rows[(ck, int(m.group(1)), float(m.group(2)), float(m.group(3)))] = read(p)


def show(title, keys, ref=None):
    print(f"\n### {title}\n")
    print("| model | N | w_p/w_d | GQA | MME-P | MME-C | POPE F1 | SQA-I | TextVQA | **avg** | d avg |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        if k not in rows:
            continue
        v = rows[k]
        d = "" if ref is None or ref(k) not in rows else f"{v['avg'] - rows[ref(k)]['avg']:+.2f}"
        print(f"| {k[0].replace('q06-', '')} | {k[1]} | {k[2]:g}/{k[3]:g} | {v['gqa']:.1f} | {v['mme_p']:.0f} | "
              f"{v['mme_c']:.0f} | {v['pope_f1']:.1f} | {v['sqa']:.1f} | {v['textvqa']:.1f} | **{v['avg']:.2f}** | {d} |")


NS = [576, 144, 36, 9]
ref576 = lambda k: ("q06-sft-dense576", 576, 1.0, 1.0)
# G1 / E1.3 control: token-only models vs the dense reference at 576 (and the dense model pooled zero-shot)
show("Stage 1: token axis (delta vs dense576 at 576)",
     [(c, n, 1.0, 1.0) for c in ["q06-sft-dense576", "q06-sft-m3", "q06-sft-m3full", "q06-sft-m3ssa", "q06-sft-m3one"]
      for n in NS], ref576)
# G1 gate: per N vs the reference at 576: within 1 / 2 / 5 points at 576 / 144 / 36
print("\n### G1 gate (avg vs dense576@576; limits 1 / 2 / 5 points at 576 / 144 / 36)\n")
base = rows[ref576(None)]["avg"]
for c in ["q06-sft-m3", "q06-sft-m3full", "q06-sft-m3ssa", "q06-sft-m3one", "q06-sft-dense576"]:
    cells = []
    for n, lim in [(576, 1), (144, 2), (36, 5), (9, None)]:
        k = (c, n, 1.0, 1.0)
        if k in rows:
            d = rows[k]["avg"] - base
            cells.append(f"N{n}: {d:+.2f}" + ("" if lim is None else (" ok" if d >= -lim else " FAIL")))
    print(f"- {c}: " + "; ".join(cells))
# elastic runs: full point across N, and the uniform half-width subnet
EL = ["q06-el-nemotron", "q06-el-hydra", "q06-el-hydra-r2", "q06-el-sandwich", "q06-el-nemotron-noreorder"]
show("Stage 2: elastic runs (delta vs the M3 init q06-sft-m3 at the same N)",
     [(c, n, 1.0, 1.0) for c in EL for n in [576, 144, 36]] + [(c, 576, 0.5, 0.5) for c in EL],
     lambda k: ("q06-sft-m3", k[1], 1.0, 1.0))
print("\n### Mean answer length (tokens) per task, selected points\n")
for k in [("q06-sft-m3", 576, 1.0, 1.0), ("q06-el-nemotron", 576, 1.0, 1.0), ("q06-el-nemotron", 576, 0.5, 0.5),
          ("q06-el-hydra", 576, 0.5, 0.5), ("q06-el-sandwich", 576, 0.5, 0.5), ("q06-el-nemotron-noreorder", 576, 0.5, 0.5)]:
    if k in rows:
        print(f"- {k[0]} {k[1]} {k[2]:g}/{k[3]:g}: " + ", ".join(f"{t} {g:.1f}" for t, g in rows[k]["gen"].items()))

# fidelity
for p in sorted(glob.glob(f"{ROOT}/*/fidelity/N*/summary.json")):
    s = json.load(open(p, encoding="utf-8"))
    print(f"\n### Fidelity {os.path.basename(s['ckpt'])} N={s['n_vis']} ({s['n_images']} images; reference mean "
          f"{s['reference']['mean_len']:.0f} tokens, {100 * s['reference']['capped']:.1f}% capped)\n")
    print("| point (w_p/w_d) | KL | top-1 agree | ROUGE-L | length | capped |")
    print("|---|---|---|---|---|---|")
    for name, r in s["points"].items():
        kl = f"{r['kl']:.3f} ± {r['kl_se']:.3f}" if "kl" in r else "-"
        t1 = f"{100 * r['top1']:.1f}" if "top1" in r else "-"
        print(f"| {name} | {kl} | {t1} | {r['rouge_l']:.3f} | {r['len']:.0f} | {100 * r['capped']:.1f}% |")
