r"""Decode fidelity of the width axis: does narrowing hurt long answers, and is full-width prefill + narrow decode
closer to the full model than narrow prefill + narrow decode? (Plan, evaluation protocol: the fidelity set; it
replaces the CoT probe, see EXPERIMENT_LOG 2026-12-16.)

One checkpoint, one token budget N. Images: a fixed sample of COCO val2017 (not in LLaVA-665K), one prompt asking for
a detailed description, so answers are long and nearly every answer token comes from the decode phase.

  reference  : the same checkpoint at (N, w_p = 1, w_d = 1), greedy, batched.
  points     : (w_p, w_d) pairs, by default 1/0.75, 1/0.5, 1/0.25 (full-width prefill, narrow decode: the adopted
               pipeline) and 0.75/0.75, 0.5/0.5, 0.25/0.25 (narrow in both phases).
  floor      : the reference regenerated at another batch size: free-run divergence from bf16 numerics alone.

Per point:
  * teacher-forced, on the reference's own tokens (+ its stop token), with the training forward's phase split
    (prompt and image at w_p, answer tokens at w_d; the first answer token is predicted by the last prompt position,
    as in generate()): mean per-token KL(p_ref || p_point) and top-1 agreement. Deterministic, no compounding.
  * free run: the point's own greedy description; ROUGE-L F1 against the reference text, length, share that hit the
    max_new_tokens cap (no stop token).

  python -m delvlm.fidelity --ckpt <dir> --n_vis 576 --out <dir> [--n_images 1000] [--bs 8]
Attribution diagnostic: a point may carry an axes suffix, "1.0/0.5:ffn" (only the FFN narrows, all heads stay) or
"1.0/0.5:attn" (only the heads narrow), or a layer range, "1.0/0.5@0-3" (only layers 0 to 3 narrow); --tf_only skips the free runs (reference + teacher-forced pass only).
Writes <out>/samples.jsonl (per image, every point) and <out>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

PROMPT = "Describe this image in detail."
DEFAULT_POINTS = "1.0/0.75,1.0/0.5,1.0/0.25,0.75/0.75,0.5/0.5,0.25/0.25"


# ---------------------------------------------------------------- metrics (pure, unit-tested)
def rouge_l(cand: str, ref: str) -> float:
    """ROUGE-L F1 over lower-cased whitespace tokens (LCS based)."""
    a, b = cand.lower().split(), ref.lower().split()
    if not a or not b:
        return float(a == b)
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def token_kl(ref_logits: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per position KL(softmax(ref) || softmax(logits)) and top-1 agreement, both (T,)."""
    lr, lc = F.log_softmax(ref_logits.float(), -1), F.log_softmax(logits.float(), -1)
    kl = (lr.exp() * (lr - lc)).sum(-1).clamp(min=0)
    return kl, (ref_logits.argmax(-1) == logits.argmax(-1)).float()


def _mean_se(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    se = (sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1) / len(xs)) ** 0.5
    return m, se


AXES = ("attn", "ffn")


def parse_points(s: str):
    """'1.0/0.5,1.0/0.5:ffn,1.0/0.5@0-3' -> [(1.0, 0.5, ('attn', 'ffn'), None), (1.0, 0.5, ('ffn',), None),
    (1.0, 0.5, ('attn', 'ffn'), range(0, 4))]: (w_p, w_d, narrowed axes, narrowed layers or None = all)"""
    pts = []
    for tok in s.split(","):
        tok, _, lay = tok.partition("@")
        layers = range(int(lay.split("-")[0]), int(lay.split("-")[1]) + 1) if lay else None
        wpd, _, ax = tok.partition(":")
        wp, wd = (float(x) for x in wpd.split("/"))
        if wd > wp + 1e-6:
            raise ValueError(f"{tok}: decode wider than prefill needs a re-prefill")
        axes = tuple(sorted(ax.split("+"))) if ax else AXES
        if not set(axes) <= set(AXES):
            raise ValueError(f"{tok}: axes must be among {AXES}")
        pts.append((wp, wd, axes, layers))
    return pts


def key(wp: float, wd: float, axes=AXES, layers=None) -> str:
    return f"{wp:g}/{wd:g}" + ("" if tuple(axes) == AXES else ":" + "+".join(axes)) + \
        (f"@{layers[0]}-{layers[-1]}" if layers else "")


# ---------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_vis", type=int, default=576)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_images", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", default=DEFAULT_POINTS)
    ap.add_argument("--max_new", type=int, default=384)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--floor_bs", type=int, default=5, help="batch size of the noise-floor regeneration; 0 = skip")
    ap.add_argument("--tf_only", action="store_true", help="skip the free runs: reference + teacher-forced only")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--dataset", default="lmms-lab/COCO-Caption2017")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    from .data import expand2square
    from .generate import chat_prompt, encode_prompt, generate
    from .model import IGNORE_INDEX, DelVLM
    from .vision import make_image_processor

    os.makedirs(a.out, exist_ok=True)
    points = parse_points(a.points)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DelVLM.from_checkpoint(a.ckpt, dtype=getattr(torch, a.dtype)).to(dev).eval()
    if model.ssa is not None:
        model.ssa.set_budget(a.n_vis)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    proc = make_image_processor(model.cfg["vision_name"], model.cfg.get("vision_res"))
    bg = tuple(int(x * 255) for x in proc.image_mean)
    stop_ids = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} - {None})
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else stop_ids[0]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    ds = load_dataset(a.dataset, split=a.split, token=True)
    idx = sorted(random.Random(a.seed).sample(range(len(ds)), min(a.n_images, len(ds))))
    prompt_ids = encode_prompt(tok, chat_prompt(a.prompt, True))
    pix_cache = {}

    def pixels(i):
        if i not in pix_cache:
            img = expand2square(ds[i]["image"].convert("RGB"), bg)
            pix_cache[i] = proc(img, return_tensors="pt")["pixel_values"][0]
        return pix_cache[i]

    def run_gen(wp, wd, bs):
        out, t0 = {}, time.time()
        for s in range(0, len(idx), bs):
            chunk = idx[s:s + bs]
            ids = generate(model, [prompt_ids] * len(chunk), torch.stack([pixels(i) for i in chunk]),
                           torch.ones(len(chunk), dtype=torch.bool), n_vis=a.n_vis, prefill_width=wp,
                           decode_width=wd, max_new_tokens=a.max_new, stop_ids=stop_ids, pad_id=pad_id)
            out.update(zip(chunk, ids))
        return out, time.time() - t0

    print(f"[fidelity] {a.ckpt} N={a.n_vis} images={len(idx)} points={a.points} bs={a.bs} dtype={a.dtype}", flush=True)
    ref, t_ref = run_gen(1.0, 1.0, a.bs)
    ref_txt = {i: tok.decode(v, skip_special_tokens=True).strip() for i, v in ref.items()}
    print(f"[fidelity] reference: mean {sum(map(len, ref.values())) / len(ref):.1f} tokens, {t_ref:.0f} s", flush=True)

    rec = {i: {"index": i, "ref": ref_txt[i], "ref_len": len(ref[i]), "ref_capped": len(ref[i]) >= a.max_new,
               "points": {}} for i in idx}
    timing = {"reference": t_ref}

    # free run
    runs = [("floor", 1.0, 1.0, a.floor_bs, AXES, None)] if a.floor_bs and not a.tf_only else []
    runs += [] if a.tf_only else [(key(*p), p[0], p[1], a.bs, p[2], p[3]) for p in points]
    for name, wp, wd, bs, ax, lay in runs:
        model.width_ctl.axes, model.width_ctl.layers = frozenset(ax), lay
        gen, dt = run_gen(wp, wd, bs)
        model.width_ctl.axes, model.width_ctl.layers = frozenset(AXES), None
        timing[name] = dt
        for i, v in gen.items():
            txt = tok.decode(v, skip_special_tokens=True).strip()
            rec[i]["points"].setdefault(name, {}).update(
                text=txt, len=len(v), capped=len(v) >= a.max_new, rouge_l=rouge_l(txt, ref_txt[i]))
        print(f"[fidelity] free run {name}: {dt:.0f} s", flush=True)

    # teacher forced on the reference tokens
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, len(idx), a.bs):
            chunk = idx[s:s + a.bs]
            seqs = [torch.cat([prompt_ids, torch.tensor(ref[i] + [im_end])]) for i in chunk]
            T = max(len(x) for x in seqs)
            ids = torch.full((len(chunk), T), -1, dtype=torch.long)
            lab = torch.full((len(chunk), T), IGNORE_INDEX, dtype=torch.long)
            for b, x in enumerate(seqs):
                ids[b, :len(x)] = x
                lab[b, len(prompt_ids):len(x)] = x[len(prompt_ids):]
            ids, lab = ids.to(dev), lab.to(dev)
            pix = torch.stack([pixels(i) for i in chunk]).to(dev)
            has = torch.ones(len(chunk), dtype=torch.bool, device=dev)
            n = [a.n_vis] * len(chunk)
            fas = torch.full((len(chunk),), len(prompt_ids), dtype=torch.long)
            r = model(ids, lab, pix, has, n_vis=n, return_logits=True)
            counts = r["select"].sum(1).tolist()
            ref_l = torch.split(r["logits"], counts)
            for wp, wd, ax, lay in points:
                model.width_ctl.axes, model.width_ctl.layers = frozenset(ax), lay
                c = model(ids, lab, pix, has, n_vis=n, return_logits=True, prefill_width=[wp] * len(chunk),
                          decode_width=[wd] * len(chunk), final_answer_start=fas)
                model.width_ctl.axes, model.width_ctl.layers = frozenset(AXES), None
                for b, (lr, lc) in enumerate(zip(ref_l, torch.split(c["logits"], counts))):
                    kl, top1 = token_kl(lr, lc)
                    rec[chunk[b]]["points"].setdefault(key(wp, wd, ax, lay), {}).update(
                        kl=float(kl.mean()), top1=float(top1.mean()))
            model.width_ctl.widths = None
    timing["teacher_forced"] = time.time() - t0

    with open(os.path.join(a.out, "samples.jsonl"), "w") as f:
        for i in idx:
            f.write(json.dumps(rec[i]) + "\n")
    summ = {"ckpt": a.ckpt, "n_vis": a.n_vis, "n_images": len(idx), "prompt": a.prompt, "dataset": f"{a.dataset}:{a.split}",
            "seed": a.seed, "max_new": a.max_new, "bs": a.bs, "floor_bs": a.floor_bs, "dtype": a.dtype,
            "tf_only": a.tf_only, "timing_s": timing,
            "reference": {"mean_len": _mean_se([r["ref_len"] for r in rec.values()])[0],
                          "capped": _mean_se([float(r["ref_capped"]) for r in rec.values()])[0]},
            "points": {}}
    names = [r[0] for r in runs] + [key(*p) for p in points if key(*p) not in [r[0] for r in runs]]
    for name in names:
        vals = [rec[i]["points"][name] for i in idx]
        row = {}
        for m in ("kl", "top1", "rouge_l", "len"):
            mean, se = _mean_se([v.get(m) for v in vals])
            if mean is not None:
                row[m], row[m + "_se"] = mean, se
        if "capped" in vals[0]:
            row["capped"] = _mean_se([float(v["capped"]) for v in vals])[0]
        summ["points"][name] = row
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ["points"], indent=1))
    print(f"[fidelity] done -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
