"""Phase-asymmetric width on a model pretrained to be nested: Gemma 3n E4B and its MatFormer slices, no training.

Same protocol as delvlm/fidelity.py --tf_only: 1000 COCO val2017 images (same seed, same images), "Describe this image
in detail.", E4B greedy reference, then teacher-forced per-token KL(E4B || point) and top-1 agreement on the reference
tokens. A point P/A runs the prompt (image included) at slice P and the answer at slice A.
  E4B/E2B  full prefill, narrow decode (our deployed pipeline)      E2B/E2B  narrow in both phases (= Gemma 3n E2B)
  E2B/E4B  narrow prefill, wide decode: widening without a re-prefill, possible only because all slices share one KV
--verify also loads the released E2B and compares it with the in-place E2B slice (weights, then KL / top-1).
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nested import CONFIGS, NestedCtl, decode_reads  # noqa: E402

PROMPT = "Describe this image in detail."


def mean_se(x):
    m = sum(x) / len(x)
    return m, (sum((v - m) ** 2 for v in x) / max(len(x) - 1, 1) / len(x)) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3n-E4B-it"); ap.add_argument("--small", default="google/gemma-3n-E2B-it")
    ap.add_argument("--out", required=True); ap.add_argument("--n_images", type=int, default=1000)
    ap.add_argument("--points", default="E4B/E2B,E2B/E2B,E2B/E4B,E4B/E2.49B-block,E4B/E2.98B-block,E4B/E3.39B-layer")
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoProcessor, Gemma3nForConditionalGeneration

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    points = [tuple(p.split("/")) for p in a.points.split(",")]
    proc = AutoProcessor.from_pretrained(a.model)
    model = Gemma3nForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16).to(dev).eval()
    ctl = NestedCtl(model.model.language_model)
    F_ = {n: c["ffn"] for n, c in CONFIGS.items()}
    cap = model.config.get_text_config().final_logit_softcapping
    stop = {proc.tokenizer.convert_tokens_to_ids("<end_of_turn>"), proc.tokenizer.eos_token_id}
    end = proc.tokenizer.convert_tokens_to_ids("<end_of_turn>")

    ds = load_dataset("lmms-lab/COCO-Caption2017", split="val", token=True)
    idx = sorted(random.Random(a.seed).sample(range(len(ds)), min(a.n_images, len(ds))))   # = delvlm/fidelity.py

    def inputs(chunk):
        msgs = [[{"role": "user", "content": [{"type": "image", "image": ds[i]["image"].convert("RGB")},
                                              {"type": "text", "text": PROMPT}]}] for i in chunk]
        x = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        assert bool(x["attention_mask"].all()), "prompts differ in length"
        return x["input_ids"].to(dev), x["pixel_values"].to(dev, torch.bfloat16)

    def head(m, h):
        z = m.lm_head(h).float()
        return torch.tanh(z / cap) * cap

    @torch.inference_mode()
    def greedy(ids, pix, slice_):
        ctl.set(slice_)
        o = model.model(input_ids=ids, pixel_values=pix, use_cache=True)
        nxt, out, done = head(model, o.last_hidden_state[:, -1]).argmax(-1), [[] for _ in ids], [False] * len(ids)
        for step in range(a.max_new):
            for b, t in enumerate(nxt.tolist()):
                done[b] = done[b] or t in stop
                if not done[b]:
                    out[b].append(t)
            if all(done) or step == a.max_new - 1:
                return out
            o = model.model(input_ids=nxt[:, None], past_key_values=o.past_key_values, use_cache=True)
            nxt = head(model, o.last_hidden_state[:, -1]).argmax(-1)

    @torch.inference_mode()
    def forced(m, ids, pix, sel):
        # use_cache=True: transformers applies Gemma 3n's KV sharing only when a cache is passed
        h = m.model(input_ids=ids, pixel_values=pix, use_cache=True).last_hidden_state
        return head(m, h[:, :-1][sel])

    def compare(lr, lc, counts):
        p, q = F.log_softmax(lr, -1), F.log_softmax(lc, -1)
        kl, top = (p.exp() * (p - q)).sum(-1).clamp(min=0), (lr.argmax(-1) == lc.argmax(-1)).float()
        return [(float(k.mean()), float(t.mean())) for k, t in zip(kl.split(counts), top.split(counts))]

    small = None
    if a.verify:
        small = Gemma3nForConditionalGeneration.from_pretrained(a.small, dtype=torch.bfloat16).to(dev).eval()
        big_sd, keep = model.model.language_model.state_dict(), [i for i, f in enumerate(F_["E2B"]) if f]
        same = tot = 0
        for k, v in small.model.language_model.state_dict().items():
            if not k.startswith("layers."):
                continue
            _, i, rest = k.split(".", 2)
            w = big_sd[f"layers.{keep[int(i)]}.{rest}"]
            w = w[tuple(slice(n) for n in v.shape)]
            same, tot = same + int(torch.equal(v, w)), tot + 1
        print(f"[verify] released E2B layer tensors identical to the E4B slice: {same}/{tot}", flush=True)

    rec, t0, ver = {}, time.time(), []
    for s in range(0, len(idx), a.bs):
        chunk = idx[s:s + a.bs]
        ids, pix = inputs(chunk)
        P = ids.shape[1]
        ref = greedy(ids, pix, F_["E4B"])
        T = max(map(len, ref)) + 1
        full = torch.zeros(len(chunk), P + T, dtype=torch.long, device=dev)
        full[:, :P] = ids
        ans = torch.zeros_like(full, dtype=torch.bool)
        for b, r in enumerate(ref):
            r = r + [end]
            full[b, P:P + len(r)] = torch.tensor(r, device=dev)
            ans[b, P:P + len(r)] = True
        sel, counts = ans[:, 1:], ans.sum(1).tolist()
        phase = torch.zeros_like(ans)
        phase[:, P:] = True                                         # the first answer token is predicted by the prompt
        ctl.set(F_["E4B"])
        lr = forced(model, full, pix, sel)
        for i, r in zip(chunk, ref):
            rec[i] = {"index": i, "ref": proc.tokenizer.decode(r), "ref_len": len(r), "ref_capped": len(r) >= a.max_new, "points": {}}
        for p, q in points:
            ctl.set(F_[p], F_[q], phase)
            for i, (k, t) in zip(chunk, compare(lr, forced(model, full, pix, sel), counts)):
                rec[i]["points"][f"{p}/{q}"] = {"kl": k, "top1": t}
        if small is not None and len(ver) < 32:
            ctl.set(F_["E2B"])
            ver += compare(forced(small, full, pix, sel), forced(model, full, pix, sel), counts)
        if s == 0 or (s // a.bs) % 10 == 0:
            print(f"[g3n] {len(rec)}/{len(idx)} images, {time.time() - t0:.0f} s, first ref: {rec[idx[0]]['ref'][:160]!r}", flush=True)
    base = decode_reads(F_["E4B"])
    summ = {"model": a.model, "n_images": len(idx), "max_new": a.max_new, "seed": a.seed, "time_s": time.time() - t0,
            "reference": {"mean_len": mean_se([r["ref_len"] for r in rec.values()])[0],
                          "capped": mean_se([float(r["ref_capped"]) for r in rec.values()])[0]},
            "points": {}}
    for p, q in points:
        v = [r["points"][f"{p}/{q}"] for r in rec.values()]
        (k, ks), (t, ts) = mean_se([x["kl"] for x in v]), mean_se([x["top1"] for x in v])
        summ["points"][f"{p}/{q}"] = {"kl": k, "kl_se": ks, "top1": t, "top1_se": ts,
                                      "decode_read_ratio": decode_reads(F_[q]) / base}
    if ver:
        summ["verify_vs_released_E2B"] = {"tensors_identical": f"{same}/{tot}", "kl": mean_se([x[0] for x in ver])[0],
                                          "top1": mean_se([x[1] for x in ver])[0]}
    with open(os.path.join(a.out, "samples.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rec.values())
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
