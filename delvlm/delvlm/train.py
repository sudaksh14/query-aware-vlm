"""Training entry point for the reference VLM and the token-elastic (M3) model.

Stages (LLaVA-1.5 recipe, the plan's Stage 0 and Stage 1):
  align : projector only, LCS-558K, "plain" template, 576 tokens, LR 1e-3, global batch 256, 1 epoch.
  sft   : projector + LLM, LLaVA-665K, Qwen3 template, LR 2e-5, global batch 128, 1 epoch.
          --token_levels 576                 -> dense reference (the frozen teacher of later stages)
          --token_levels 576,144,36,9 --token_sampling all  -> M3 exact recipe: every scale on every
             sample, CE averaged (M3 llava_llama.py:155-175)
          --token_sampling one               -> one random scale per sample (cheaper ablation, E1.2)
          --unfreeze_vision                  -> M3's published recipe also trains CLIP (--unfreeze_mm_vision_tower,
                                                vision LR 2e-5 = the SFT LR); one shared encoder pass, which gives the
                                                same gradient as M3's per-scale re-encoding at 1/levels of the cost
          --ssa [--ssa_ranks 8,16,32,64]     -> M3 + SSA (E1.6): budget-nested LoRA on CLIP, ranks in --token_levels
                                                order (FlexLLaVA v8: the smallest budget gets the largest rank)
The width-elastic stage (Nemotron Elastic schedule + frozen-teacher KD) is train_elastic.py.

Launch (2 GPUs on one node): torchrun --nproc_per_node 2 -m delvlm.train --stage align ...
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch
from transformers import AutoTokenizer, Trainer, TrainingArguments

from .data import LlavaJsonDataset, collate
from .model import DelVLM


class DelVLMTrainer(Trainer):
    def __init__(self, *a, token_levels=(576,), token_sampling="all", save_llm=True, **kw):
        super().__init__(*a, **kw)
        # our forward takes **kwargs, so Trainer would assume it normalises over gradient accumulation itself
        # and skip the division (loss and gradients x accum). Our loss is a per-micro-batch mean: let Trainer divide.
        self.model_accepts_loss_kwargs = False
        self.token_levels, self.token_sampling, self.save_llm = list(token_levels), token_sampling, save_llm

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        B = inputs["input_ids"].shape[0]
        if self.token_sampling == "all" or len(self.token_levels) == 1:
            loss = model(levels=self.token_levels, **inputs)["loss"]  # one encoder pass, all scales
        else:  # one random level per sample
            loss = model(n_vis=[random.choice(self.token_levels) for _ in range(B)], **inputs)["loss"]
        return (loss, None) if return_outputs else loss

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        m = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
        m.save_components(output_dir, save_llm=self.save_llm)
        self.processing_class.save_pretrained(output_dir) if self.processing_class is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["align", "sft"], required=True)
    ap.add_argument("--llm", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--init", default=None, help="checkpoint dir to start from (projector [+ llm])")
    ap.add_argument("--data_json", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--token_levels", default="576")
    ap.add_argument("--token_sampling", choices=["all", "one"], default="all")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--global_batch", type=int, default=None)
    ap.add_argument("--per_device_batch", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N samples")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save_steps", type=int, default=1000)
    ap.add_argument("--deepspeed", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report_to", default="none")
    ap.add_argument("--ssa", action="store_true", help="E1.6: rank-nested vision LoRA tied to the budget (sft only)")
    ap.add_argument("--ssa_ranks", default="8,16,32,64", help="one rank per --token_levels entry, same order")
    ap.add_argument("--ssa_alpha", type=float, default=1.0)
    ap.add_argument("--vision", default="openai/clip-vit-large-patch14-336",
                    help="vision backend for a new model (align): CLIP, or timm/mobilenetv5_300m.gemma3n (frozen)")
    ap.add_argument("--vision_res", type=int, default=None, help="MobileNetV5 input size (256/512/768; default 768)")
    ap.add_argument("--unfreeze_vision", action="store_true", help="M3 published recipe: train CLIP (sft only)")
    a = ap.parse_args()

    align = a.stage == "align"
    lr = a.lr or (1e-3 if align else 2e-5)
    gb = a.global_batch or (256 if align else 128)
    world = int(os.environ.get("WORLD_SIZE", 1))
    accum = max(1, gb // (a.per_device_batch * world))

    tok = AutoTokenizer.from_pretrained(a.llm if a.init is None else a.llm)
    if a.init:
        model = DelVLM.from_checkpoint(a.init)
    else:
        model = DelVLM(a.llm, a.vision, vision_res=a.vision_res)
    if align:
        model.llm.requires_grad_(False)
        model.projector.requires_grad_(True)
    else:
        model.llm.requires_grad_(True)
        model.projector.requires_grad_(True)
    model.vision.requires_grad_(False)
    if a.ssa:
        assert not align, "SSA is an SFT-stage ablation (alignment trains the projector only)"
        if model.ssa is None:
            model.enable_ssa([int(x) for x in a.token_levels.split(",")], [int(x) for x in a.ssa_ranks.split(",")],
                             a.ssa_alpha)
    for p in model.ssa_parameters():  # SSA (new or inherited from --init) trains with the model
        p.requires_grad_(True)
    if a.unfreeze_vision:
        assert not align and not a.ssa, "--unfreeze_vision is an SFT recipe, exclusive with --ssa"
        model.unfreeze_vision()

    ds = LlavaJsonDataset(a.data_json, a.image_root, tok, template="plain" if align else "qwen3",
                          max_len=a.max_len, limit=a.limit, seed=a.seed, vision_name=model.cfg["vision_name"],
                          vision_res=model.cfg.get("vision_res"))
    args = TrainingArguments(
        output_dir=a.output_dir, per_device_train_batch_size=a.per_device_batch,
        gradient_accumulation_steps=accum, learning_rate=lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0, bf16=True,
        logging_steps=10, save_strategy="steps", save_steps=a.save_steps, save_total_limit=1,
        save_only_model=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, dataloader_num_workers=a.workers,
        remove_unused_columns=False, report_to=a.report_to, seed=a.seed, deepspeed=a.deepspeed,
        ddp_find_unused_parameters=False, save_safetensors=False,
    )
    trainer = DelVLMTrainer(model=model, args=args, train_dataset=ds, data_collator=collate,
                            processing_class=tok, token_levels=[int(x) for x in a.token_levels.split(",")],
                            token_sampling=a.token_sampling, save_llm=not align)
    if int(os.environ.get("RANK", 0)) == 0:
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(json.dumps(dict(vars(a), lr=lr, global_batch=gb, grad_accum=accum, world=world,
                              trainable_params=n_tr, samples=len(ds))), flush=True)
    trainer.train()
    trainer.save_model(a.output_dir)


if __name__ == "__main__":
    main()
