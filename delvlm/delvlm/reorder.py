"""Importance reordering so that width w = the first w-fraction of heads / FFN units (Nemotron Elastic §importance).

Scores are activation-based and forward-only over a calibration set of multimodal samples (Nemotron uses 1024):
  * FFN unit j of a layer : sum over tokens of |act_fn(gate(x)) * up(x)|_j   (input of down_proj)
  * query head h          : sum over tokens of the L2 norm of head h's attention output (input of o_proj)
    GQA group g           : sum of its query heads' scores (groups move as a whole; the KV heads move with them)
Nemotron scores heads from query-projection activations; the o_proj input is used here because it is what masking
removes, and the variant is selectable (`--head_score q_proj`). HydraLLM's `cett_normalized` is ablation E2.7.

Permutation is function-preserving at full width (tested in tests/test_reorder.py):
  q_proj rows (per head), k_proj / v_proj rows (per KV head), o_proj columns (per head), gate/up rows, down columns.
Qwen3's q_norm / k_norm are shared across heads (per head_dim), so they need no permutation.
"""
from __future__ import annotations

import argparse
from typing import Dict

import torch
import torch.nn as nn

from .elastic import WidthSpec, _decoder_layers


@torch.no_grad()
def collect_scores(llm: nn.Module, run_batches, head_score: str = "o_input") -> Dict[int, Dict[str, torch.Tensor]]:
    spec = WidthSpec.from_config(llm.config)
    layers = _decoder_layers(llm)
    scores = {i: {"ffn": torch.zeros(spec.d_ff, dtype=torch.float64),
                  "head": torch.zeros(spec.n_q, dtype=torch.float64)} for i in range(len(layers))}
    hooks = []

    def ffn_hook(i):
        def f(mod, args):
            x = args[0].detach().float()
            scores[i]["ffn"] += x.abs().reshape(-1, x.shape[-1]).sum(0).double().cpu()
        return f

    def head_hook(i):
        def f(mod, args, out=None):
            x = (args[0] if head_score == "o_input" else out).detach().float()
            x = x.reshape(-1, spec.n_q, spec.head_dim)
            scores[i]["head"] += x.norm(dim=-1).sum(0).double().cpu()
        return f

    for i, layer in enumerate(layers):
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(ffn_hook(i)))
        if head_score == "o_input":
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(head_hook(i)))
        else:
            hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda m, a, o, i=i: head_hook(i)(m, a, o)))
    try:
        run_batches()
    finally:
        for h in hooks:
            h.remove()
    return scores


@torch.no_grad()
def apply_permutation(llm: nn.Module, scores) -> Dict[int, Dict[str, list]]:
    spec = WidthSpec.from_config(llm.config)
    hd, qpk = spec.head_dim, spec.q_per_kv
    perms = {}
    for i, layer in enumerate(_decoder_layers(llm)):
        a, m = layer.self_attn, layer.mlp
        # FFN units, most important first
        pf = torch.argsort(scores[i]["ffn"], descending=True)
        m.gate_proj.weight.copy_(m.gate_proj.weight[pf]); m.up_proj.weight.copy_(m.up_proj.weight[pf])
        m.down_proj.weight.copy_(m.down_proj.weight[:, pf])
        # GQA groups by summed query-head score; heads inside a group by their own score
        hs = scores[i]["head"]
        if spec.n_kv > 1:
            pg = torch.argsort(hs.reshape(spec.n_kv, qpk).sum(-1), descending=True)
            ph = torch.cat([g * qpk + torch.argsort(hs[g * qpk:(g + 1) * qpk], descending=True) for g in pg])
        else:  # single KV head: query heads move freely
            pg = torch.zeros(1, dtype=torch.long)
            ph = torch.argsort(hs, descending=True)
        qi = (ph[:, None] * hd + torch.arange(hd)[None]).flatten()
        ki = (pg[:, None] * hd + torch.arange(hd)[None]).flatten()
        a.q_proj.weight.copy_(a.q_proj.weight[qi])
        if a.q_proj.bias is not None:
            a.q_proj.bias.copy_(a.q_proj.bias[qi])
        for p in (a.k_proj, a.v_proj):
            p.weight.copy_(p.weight[ki])
            if p.bias is not None:
                p.bias.copy_(p.bias[ki])
        a.o_proj.weight.copy_(a.o_proj.weight[:, qi])
        perms[i] = {"ffn": pf.tolist(), "heads": ph.tolist(), "groups": pg.tolist()}
    return perms


def main():
    """Reorder a DelVLM checkpoint in place-copy: --ckpt in, --out out (calibration on LLaVA-665K)."""
    import json, os, random
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoTokenizer
    from .data import LlavaJsonDataset, collate
    from .model import DelVLM

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--data_json", required=True); ap.add_argument("--image_root", required=True)
    ap.add_argument("--n_calib", type=int, default=1024); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--head_score", choices=["o_input", "q_proj"], default="o_input")
    a = ap.parse_args()
    model = DelVLM.from_checkpoint(a.ckpt).cuda().eval()
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    ds = LlavaJsonDataset(a.data_json, a.image_root, tok, template="qwen3", limit=a.n_calib, seed=1234,
                          vision_name=model.cfg["vision_name"], vision_res=model.cfg.get("vision_res"))
    dl = DataLoader(ds, batch_size=a.batch, collate_fn=collate, num_workers=4)

    def run():
        for b in dl:
            b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(**b)

    scores = collect_scores(model.llm, run, a.head_score)
    perms = apply_permutation(model.llm, scores)
    model.save_components(a.out, save_llm=True)
    tok.save_pretrained(a.out)
    json.dump({"source": a.ckpt, "n_calib": a.n_calib, "head_score": a.head_score, "perms": perms},
              open(os.path.join(a.out, "reorder.json"), "w"))
    print("reordered ->", a.out)


if __name__ == "__main__":
    main()
