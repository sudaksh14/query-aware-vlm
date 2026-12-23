"""Joint token x width elastic training (plan Stages 2 and 3), recipe per the 8 Dec revision (§2):

Default = Nemotron Elastic, adapted to two axes
  * frozen teacher: the dense reference VLM at (576 tokens, width 1); loss = forward KL(teacher || student) on answer
    tokens at temperature T (default 2, HydraLLM's value; Nemotron does not state one) [+ optional CE, default 0]
  * budget schedule: stage A (first --stage_a_frac of steps) samples operating points uniformly; stage B puts
    --p_full (0.5, Nemotron) on the full point (576, 1, 1) and spreads the rest uniformly. Every sample in a batch
    draws its own point.
  * operating point c = (N, w_p, w_d): w_p = 1 (phase-asymmetric) with prob 1 - --p_uniform_narrow, else w_p = w_d
    (uniform narrow, needed for E2.1/E2.11 and as the optional third knob).
Ablations (E2.5): --sampler hydra   one (N, w) per step for the whole batch, CE + 0.2 KD (HydraLLM defaults)
                  --sampler sandwich largest + smallest + 2 random points per step, losses averaged (our old plan)
Width masks apply to the final answer of each conversation (decode phase); earlier turns are context (prefill).
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Trainer, TrainingArguments

from .data import LlavaJsonDataset, collate
from .model import DelVLM


def _kd_chunk(s_logits, t_logits, T):
    s = F.log_softmax(s_logits.float() / T, -1)
    t = F.softmax(t_logits.float() / T, -1)
    return F.kl_div(s, t, reduction="sum")


def kd_loss(s_logits, t_logits, T, chunk=512):
    """Forward KL(teacher || student), mean over answer positions, x T^2 (= HydraLLM's compute_kd_loss, batchmean).
    Chunked and checkpointed: fp32 softmaxes over a 152k vocabulary for thousands of answer tokens would otherwise
    hold several GB per tensor."""
    from torch.utils.checkpoint import checkpoint
    n = s_logits.shape[0]
    total = sum(checkpoint(_kd_chunk, s_logits[i:i + chunk], t_logits[i:i + chunk], T, use_reentrant=False)
                for i in range(0, n, chunk))
    return total / max(n, 1) * T * T


class ElasticTrainer(Trainer):
    def __init__(self, *a, teacher=None, ecfg=None, **kw):
        super().__init__(*a, **kw)
        self.model_accepts_loss_kwargs = False
        self.teacher, self.e = teacher, ecfg
        self.grid = [(n, w) for n in ecfg["levels"] for w in ecfg["widths"]]
        self.full = (max(ecfg["levels"]), max(ecfg["widths"]))
        self._moved = False
        self._by_point = {}

    # ---------------------------------------------------------------- sampling
    def _wp(self, wd):
        return wd if random.random() < self.e["p_uniform_narrow"] else 1.0

    def _point(self):
        stage_b = self.state.global_step >= self.e["stage_a_frac"] * self.state.max_steps
        if stage_b and random.random() < self.e["p_full"]:
            return self.full
        return random.choice(self.grid)

    def _points(self, B):
        """Operating points for one step, as a list of k*B points; the batch is repeated k times (k = 4 for the
        sandwich) and run as ONE forward, because widths are per sample anyway and one forward per backward keeps
        activation checkpointing consistent."""
        s = self.e["sampler"]
        if s == "nemotron":
            return [self._point() for _ in range(B)]
        if s == "hydra":
            return [random.choice(self.grid)] * B
        if s == "sandwich":
            small = (min(self.e["levels"]), min(self.e["widths"]))
            pts = [self.full, small, random.choice(self.grid), random.choice(self.grid)]
            return [p for p in pts for _ in range(B)]
        raise ValueError(s)

    # ---------------------------------------------------------------- loss
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not self._moved:
            self.teacher.to(inputs["input_ids"].device); self._moved = True
        B = inputs["input_ids"].shape[0]
        with torch.no_grad():
            t = self.teacher(n_vis=[self.full[0]] * B, return_logits=True, **inputs)["logits"]
        pts = self._points(B)
        k = len(pts) // B
        if k > 1:
            inputs = {key: (v.repeat(k, *[1] * (v.dim() - 1)) if torch.is_tensor(v) else v) for key, v in inputs.items()}
            t = t.repeat(k, 1)  # answer positions are identical per copy, in batch-major order
        n_vis = [p[0] for p in pts]
        wd = [p[1] for p in pts]
        wp = [self._wp(w) for w in wd]
        out = model(n_vis=n_vis, prefill_width=wp, decode_width=wd, return_logits=True, **inputs)
        kd = kd_loss(out["logits"], t, self.e["T"]) if out["logits"].numel() else out["loss"] * 0
        loss = self.e["kd_weight"] * kd + self.e["ce_weight"] * out["loss"]
        logs = {"kd": kd.item(), "ce": out["loss"].item()}
        if self.model.training:
            self._record(pts, logs["ce"], logs["kd"])
        if self.state.global_step % self.args.logging_steps == 0 and self.model.training:
            self._last = logs
        return (loss, None) if return_outputs else loss

    def _record(self, pts, ce, kd):
        """Add one micro-batch to the running loss of its operating point. Only where the whole micro-batch shares one
        point (hydra sampler): the other samplers mix points inside one loss, which cannot be split afterwards."""
        if len(set(pts)) == 1:
            s = self._by_point.setdefault(pts[0], [0.0, 0.0, 0])
            s[0] += ce; s[1] += kd; s[2] += 1

    def _point_logs(self):
        """Mean CE and KD per decode width (ce_w0.5, kd_w0.5, n_w0.5) and per token level (ce_N36, ...) since the last
        call; n = micro-batches of this rank. Widths and levels not drawn in the window are absent."""
        out = {}
        for axis, name in ((1, "w"), (0, "N")):
            for v in sorted({p[axis] for p in self._by_point}):
                rows = [s for p, s in self._by_point.items() if p[axis] == v]
                n = sum(s[2] for s in rows)
                out[f"ce_{name}{v}"] = round(sum(s[0] for s in rows) / n, 4)
                out[f"kd_{name}{v}"] = round(sum(s[1] for s in rows) / n, 4)
                out[f"n_{name}{v}"] = n
        self._by_point = {}
        return out

    def log(self, logs, *a, **kw):
        if "loss" in logs:
            logs = dict(logs, **self._point_logs())
        if getattr(self, "_last", None):
            logs = dict(logs, **self._last)
        super().log(logs, *a, **kw)

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        m = self.accelerator.unwrap_model(self.model)
        m.save_components(output_dir, save_llm=True)
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        json.dump(self.e, open(os.path.join(output_dir, "elastic_config.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="student start: reordered token-elastic (M3) checkpoint")
    ap.add_argument("--teacher", required=True, help="frozen dense reference checkpoint (576 tokens, width 1)")
    ap.add_argument("--data_json", required=True); ap.add_argument("--image_root", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--levels", default="576,144,36,9"); ap.add_argument("--widths", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--sampler", choices=["nemotron", "hydra", "sandwich"], default="nemotron")
    ap.add_argument("--stage_a_frac", type=float, default=0.5)
    ap.add_argument("--p_full", type=float, default=0.5)
    ap.add_argument("--p_uniform_narrow", type=float, default=0.25)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--kd_weight", type=float, default=None)
    ap.add_argument("--ce_weight", type=float, default=None)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--global_batch", type=int, default=128)
    ap.add_argument("--per_device_batch", type=int, default=8); ap.add_argument("--epochs", type=float, default=0.5)
    ap.add_argument("--max_steps", type=int, default=-1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--save_steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    # defaults per sampler: Nemotron frozen-teacher = KD only; HydraLLM = CE + 0.2 KD; sandwich (our plan) = CE + 0.5 KD
    kd_w = a.kd_weight if a.kd_weight is not None else {"nemotron": 1.0, "hydra": 0.2, "sandwich": 0.5}[a.sampler]
    ce_w = a.ce_weight if a.ce_weight is not None else {"nemotron": 0.0, "hydra": 1.0, "sandwich": 1.0}[a.sampler]
    ecfg = dict(levels=[int(x) for x in a.levels.split(",")], widths=[float(x) for x in a.widths.split(",")],
                sampler=a.sampler, stage_a_frac=a.stage_a_frac, p_full=a.p_full, p_uniform_narrow=a.p_uniform_narrow,
                T=a.T, kd_weight=kd_w, ce_weight=ce_w, init=a.init, teacher=a.teacher)
    random.seed(a.seed + int(os.environ.get("RANK", 0)))
    world = int(os.environ.get("WORLD_SIZE", 1))
    accum = max(1, a.global_batch // (a.per_device_batch * world))
    tok = AutoTokenizer.from_pretrained(a.init)
    model = DelVLM.from_checkpoint(a.init)
    model.vision.requires_grad_(False)
    for p in model.ssa_parameters():  # an M3+SSA init keeps training its vision LoRA (no-op without SSA)
        p.requires_grad_(True)
    teacher = DelVLM.from_checkpoint(a.teacher).eval()
    teacher.requires_grad_(False)
    assert (teacher.cfg["vision_name"], teacher.cfg.get("vision_res")) == (model.cfg["vision_name"],
            model.cfg.get("vision_res")), "teacher and student must share the vision backend (same pixel inputs)"
    ds = LlavaJsonDataset(a.data_json, a.image_root, tok, template="qwen3", limit=a.limit, seed=a.seed,
                          vision_name=model.cfg["vision_name"], vision_res=model.cfg.get("vision_res"))
    args = TrainingArguments(
        output_dir=a.output_dir, per_device_train_batch_size=a.per_device_batch, gradient_accumulation_steps=accum,
        learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps, lr_scheduler_type="cosine",
        warmup_ratio=0.03, bf16=True, logging_steps=10, save_strategy="steps", save_steps=a.save_steps,
        save_total_limit=1, save_only_model=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, dataloader_num_workers=a.workers,
        remove_unused_columns=False, report_to="none", seed=a.seed, ddp_find_unused_parameters=False,
        save_safetensors=False)
    tr = ElasticTrainer(model=model, args=args, train_dataset=ds, data_collator=collate, processing_class=tok,
                        teacher=teacher, ecfg=ecfg)
    if int(os.environ.get("RANK", 0)) == 0:
        print(json.dumps(dict(ecfg, lr=a.lr, global_batch=a.global_batch, accum=accum, samples=len(ds))), flush=True)
    tr.train()
    tr.save_model(a.output_dir)


if __name__ == "__main__":
    main()
