"""DelVLM: LLaVA-1.5-style VLM with M3 visual-token budgets and per-token LLM width.

Image -> CLIP ViT-L/14-336 (frozen; penultimate layer, CLS dropped: 24x24 = 576 patch features)
      -> mlp2x_gelu projector -> M3 average pooling of the *projected* grid to N in {576, 144, 36, 9}
      -> spliced into the prompt at the IMAGE_TOKEN_INDEX sentinel -> Qwen3 decoder.

Choices and where they come from:
  * Project first, then pool: M3's order. In FlexLLaVA, project-then-pool was 2.6 to 7 TextVQA points above
    pool-then-project at the same budgets (Collaborative VLM memo 2026-11-06, run 3 vs run 1).
  * Pooling = hydram3.adapters.m3.matryoshka_pool semantics (parity-tested against upstream M3), re-implemented
    inline so this package has no dependency on the old `llava` stack.
  * Width = elastic.TokenWidthController (per-token masks; exact slice semantics).
  * Optional SSA (ablation E1.6, ssa.py): rank-nested LoRA on CLIP, rank tied to the budget. Then the encoder output
    depends on N, so there is one encoder pass per budget instead of one shared pass. Without SSA nothing changes.
  * Optional vision backend MobileNetV5-300M (Gemma 3n, timm; vision.py), frozen: its MSFA fused map (48 x 48 at
    768 px) is pooled per budget and RMS-normed by MSFA's own norm, then projected (pool then project: the encoder's
    own pooling sits before its norm). Same budgets as CLIP (576/144/36/9) plus its native 256.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, CLIPVisionModel

from .elastic import TokenWidthController
from .ssa import SSA
from .vision import MNv5Tower, is_mnv5, load_mnv5

IMAGE_TOKEN_INDEX = -200
IGNORE_INDEX = -100


def m3_pool(x: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """(B, L, C) square raster grid -> (B, n_tokens, C) by M3 average pooling (kernel = stride)."""
    b, L, c = x.shape
    side = math.isqrt(L)
    if n_tokens == L:
        return x
    k = int(math.sqrt(L / n_tokens))
    assert side % k == 0 and (side // k) ** 2 == n_tokens, f"{n_tokens} is not a nested M3 point of {L}"
    g = x.reshape(b, side, side, c).permute(0, 3, 1, 2)
    return F.avg_pool2d(g, kernel_size=k, stride=k).permute(0, 2, 3, 1).reshape(b, n_tokens, c)


class DelVLM(nn.Module):
    def __init__(self, llm_name: str, vision_name: str = "openai/clip-vit-large-patch14-336",
                 dtype=torch.bfloat16, attn_impl: str = "sdpa", vision_select_layer: int = -2,
                 vision_res: Optional[int] = None):
        super().__init__()
        self.cfg = dict(llm_name=llm_name, vision_name=vision_name, vision_select_layer=vision_select_layer)
        if is_mnv5(vision_name):
            self.vision = MNv5Tower(load_mnv5(vision_name), vision_res or 768).to(dtype)
            self.cfg["vision_res"] = self.vision.image_size
        else:
            self.vision = CLIPVisionModel.from_pretrained(vision_name, torch_dtype=dtype)
        self.vision.requires_grad_(False)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_name, torch_dtype=dtype, attn_implementation=attn_impl)
        H, V = self.llm.config.hidden_size, self.vision_dim
        self.projector = nn.Sequential(nn.Linear(V, H), nn.GELU(), nn.Linear(H, H)).to(dtype)
        self.width_ctl = TokenWidthController(self.llm)
        self.config = self.llm.config  # for HF Trainer utilities
        self.ssa: Optional[SSA] = None

    def enable_ssa(self, levels, ranks, alpha: float = 1.0, n_layers=None, **_):
        """Inject the budget-nested vision LoRA (B = 0, so the model's outputs are unchanged until it trains), only
        in the encoder layers the selected features depend on (hidden_states[k] is the output of layer k)."""
        assert self.ssa is None, "SSA already enabled"
        assert not self.is_mnv5, "SSA is implemented for CLIP"
        if n_layers is None:
            n_layers = self._n_feature_layers()
        self.ssa = SSA(self.vision, levels, ranks, alpha, n_layers=n_layers)
        self.cfg["ssa"] = self.ssa.cfg
        return self.ssa

    @property
    def is_mnv5(self) -> bool:
        return isinstance(self.vision, MNv5Tower)

    @property
    def vision_dim(self) -> int:
        return self.vision.hidden_size if self.is_mnv5 else self.vision.config.hidden_size

    @property
    def image_size(self) -> int:
        return self.vision.image_size if self.is_mnv5 else self.vision.config.image_size

    def _n_feature_layers(self):
        L = self.vision.config.num_hidden_layers
        sel = self.cfg["vision_select_layer"]
        return sel if sel >= 0 else L + 1 + sel

    def unfreeze_vision(self):
        """M3's published recipe (--unfreeze_mm_vision_tower): train CLIP itself. Only the weights the selected
        features depend on (embeddings, pre-LN, the first n layers): the last layer and post-LN get no gradient and
        would trip DDP's unused-parameter check."""
        assert self.ssa is None, "unfrozen CLIP and SSA are alternative recipes"
        assert not self.is_mnv5, "unfreeze_vision is implemented for CLIP"
        self.vision.requires_grad_(False)
        vm = self.vision.vision_model
        vm.embeddings.requires_grad_(True)
        vm.pre_layrnorm.requires_grad_(True)
        for layer in vm.encoder.layers[: self._n_feature_layers()]:
            layer.requires_grad_(True)
        self.cfg["vision_trained"] = True
        return [p for p in self.vision.parameters() if p.requires_grad]

    def vision_trains(self) -> bool:
        return any(p.requires_grad for p in self.vision.parameters())

    def ssa_parameters(self):
        return list(self.ssa.parameters()) if self.ssa is not None else []

    # ------------------------------------------------------------------ io
    def save_components(self, out_dir: str, save_llm: bool = True):
        os.makedirs(out_dir, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in self.projector.state_dict().items()},
                   os.path.join(out_dir, "projector.bin"))
        if save_llm:
            self.llm.save_pretrained(os.path.join(out_dir, "llm"), safe_serialization=True)
        if self.cfg.get("vision_trained"):
            self.vision.save_pretrained(os.path.join(out_dir, "vision"), safe_serialization=True)
        if self.ssa is not None:
            torch.save({k: v.detach().cpu() for k, v in self.vision.state_dict().items() if ".lora_" in k},
                       os.path.join(out_dir, "ssa.bin"))
        with open(os.path.join(out_dir, "delvlm_config.json"), "w") as f:
            json.dump(dict(self.cfg, llm_saved=save_llm), f, indent=1)

    def load_projector(self, path: str):
        sd = torch.load(path if path.endswith(".bin") else os.path.join(path, "projector.bin"), map_location="cpu")
        self.projector.load_state_dict(sd)

    @classmethod
    def from_checkpoint(cls, ckpt_dir: str, dtype=torch.bfloat16, attn_impl: str = "sdpa"):
        cfg = json.load(open(os.path.join(ckpt_dir, "delvlm_config.json")))
        llm = os.path.join(ckpt_dir, "llm") if cfg.get("llm_saved") else cfg["llm_name"]
        vis = os.path.join(ckpt_dir, "vision") if cfg.get("vision_trained") else cfg["vision_name"]
        m = cls(llm, vis, dtype, attn_impl, cfg.get("vision_select_layer", -2), cfg.get("vision_res"))
        m.cfg["llm_name"], m.cfg["vision_name"] = cfg["llm_name"], cfg["vision_name"]
        if cfg.get("vision_trained"):
            m.cfg["vision_trained"] = True  # keep saving the trained CLIP in later stages
        m.load_projector(ckpt_dir)
        if cfg.get("ssa"):
            m.enable_ssa(**cfg["ssa"])
            m.load_ssa(ckpt_dir)
        return m

    def load_ssa(self, ckpt_dir: str):
        sd = torch.load(os.path.join(ckpt_dir, "ssa.bin"), map_location="cpu")
        missing, unexpected = self.vision.load_state_dict(sd, strict=False)
        lora_missing = [k for k in missing if ".lora_" in k]
        assert not unexpected and not lora_missing, (unexpected, lora_missing)

    # ------------------------------------------------------------------ vision
    def encode_images(self, pixel_values: torch.Tensor, n_vis: Optional[int] = None) -> torch.Tensor:
        """CLIP: (B, 3, 336, 336) -> projected 576-token grid (B, 576, H). MobileNetV5: (B, 3, S, S) -> MSFA fused map
        before pooling, (B, (S/16)^2, 2048), not projected (see _tokens). With SSA the encoder runs at the LoRA rank of
        budget n_vis (required then), with gradients when the LoRA trains."""
        if self.ssa is not None:
            assert n_vis is not None, "SSA encodes per budget: pass n_vis"
            self.ssa.set_budget(n_vis)
        train_enc = torch.is_grad_enabled() and self.vision_trains()  # SSA factors or unfrozen CLIP
        with contextlib.nullcontext() if train_enc else torch.no_grad():
            if self.is_mnv5:
                return self.vision.fused(pixel_values.to(self.vision.dtype))
            out = self.vision(pixel_values=pixel_values.to(self.vision.dtype), output_hidden_states=True)
            feats = out.hidden_states[self.cfg["vision_select_layer"]][:, 1:]
        return self.projector(feats.to(self.projector[0].weight.dtype))

    def _tokens(self, grid: torch.Tensor, n: int) -> torch.Tensor:
        """One image's base grid (1, L, .) -> its n visual tokens (1, n, H)."""
        if self.is_mnv5:
            return self.projector(self.vision.pooled(grid, n).to(self.projector[0].weight.dtype))
        return m3_pool(grid, n)

    # ------------------------------------------------------------------ splice
    def build_inputs(self, input_ids, labels, pixel_values, has_image, n_vis: Sequence[int], grid=None):
        """Replace the IMAGE_TOKEN_INDEX sentinel of each sample by its pooled visual tokens.
        Returns right-padded inputs_embeds, attention_mask, labels, position of the first non-prompt token."""
        emb_layer = self.llm.get_input_embeddings()
        B = input_ids.shape[0]
        img_feats = None
        if has_image.any():
            img_feats = [None] * B
            if grid is None and self.ssa is not None:  # encoder output depends on the budget: one pass per budget
                for n in sorted({int(n_vis[b]) for b in range(B) if has_image[b]}):
                    idx = [b for b in range(B) if has_image[b] and int(n_vis[b]) == n]
                    g = self.encode_images(pixel_values[idx], n)
                    for j, b in enumerate(idx):
                        img_feats[b] = self._tokens(g[j:j + 1], n)[0]
            else:
                if grid is None:
                    grid = self.encode_images(pixel_values[has_image])
                j = 0
                for b in range(B):
                    if has_image[b]:
                        img_feats[b] = self._tokens(grid[j:j + 1], int(n_vis[b]))[0]
                        j += 1
        seqs, labs = [], []
        for b in range(B):
            ids, lab = input_ids[b], labels[b]
            keep = ids != -1  # -1 = collate padding
            ids, lab = ids[keep], lab[keep]
            pos = (ids == IMAGE_TOKEN_INDEX).nonzero().flatten()
            if len(pos) == 0:
                e = emb_layer(ids)
                seqs.append(e); labs.append(lab)
                continue
            p = int(pos[0])
            v = img_feats[b].to(emb_layer.weight.dtype)
            e = torch.cat([emb_layer(ids[:p]), v, emb_layer(ids[p + 1:])], 0)
            l = torch.cat([lab[:p], lab.new_full((v.shape[0],), IGNORE_INDEX), lab[p + 1:]], 0)
            seqs.append(e); labs.append(l)
        T = max(s.shape[0] for s in seqs)
        H = seqs[0].shape[1]
        embeds = seqs[0].new_zeros(B, T, H)
        attn = torch.zeros(B, T, dtype=torch.long, device=embeds.device)
        out_lab = torch.full((B, T), IGNORE_INDEX, dtype=torch.long, device=embeds.device)
        for b, (s, l) in enumerate(zip(seqs, labs)):
            embeds[b, : s.shape[0]] = s
            attn[b, : s.shape[0]] = 1
            out_lab[b, : l.shape[0]] = l
        # keep the projector in the graph for text-only batches (DDP unused-parameter error otherwise)
        if img_feats is None and self.training:
            dummy = self.projector(embeds.new_zeros(1, self.vision_dim, dtype=self.projector[0].weight.dtype))
            embeds = embeds + 0.0 * dummy.sum()
            vis = [p for p in self.vision.parameters() if p.requires_grad]  # SSA factors / unfrozen CLIP
            if vis:
                embeds = embeds + 0.0 * sum(p.sum() for p in vis).to(embeds.dtype)
        return embeds, attn, out_lab

    # ------------------------------------------------------------------ forward
    def forward(self, input_ids, labels, pixel_values=None, has_image=None, n_vis=None, levels=None,
                token_widths: Optional[torch.Tensor] = None, return_logits: bool = False,
                prefill_width=None, decode_width=None, final_answer_start=None, **_):
        """n_vis: per-sample token budget. levels: list of budgets -> CE averaged over all of them with one
        encoder pass (M3's all-scales loss)."""
        B = input_ids.shape[0]
        if has_image is None:
            has_image = torch.zeros(B, dtype=torch.bool, device=input_ids.device)
        shared = has_image.any() and self.ssa is None  # SSA: the grid depends on the budget
        grid = self.encode_images(pixel_values[has_image]) if shared else None
        if levels is not None:
            losses = []
            for n in levels:
                g = grid if self.ssa is None or not has_image.any() else self.encode_images(pixel_values[has_image], n)
                losses.append(self._lm_loss(input_ids, labels, pixel_values, has_image, [n] * B, g,
                                            token_widths)["loss"])
            return {"loss": torch.stack(losses).mean()}
        phase = None
        if decode_width is not None:
            phase = (prefill_width, decode_width, final_answer_start)
        return self._lm_loss(input_ids, labels, pixel_values, has_image, n_vis or [576] * B, grid, token_widths,
                             return_logits, phase)

    @staticmethod
    def phase_widths(T, n_vis, has_image, prefill_width, decode_width, final_answer_start, device):
        """[B, T] widths in spliced coordinates: prompt (incl. image and earlier turns) at w_p, the final answer
        and everything after it at w_d. The image sits in the first user turn, i.e. before the final answer."""
        B = len(n_vis)
        n = torch.as_tensor(list(n_vis), device=device)
        start = final_answer_start.to(device) + (n - 1) * has_image.to(device).long()
        pos = torch.arange(T, device=device)[None, :]
        wp = torch.as_tensor(prefill_width, device=device, dtype=torch.float32).reshape(B, 1)
        wd = torch.as_tensor(decode_width, device=device, dtype=torch.float32).reshape(B, 1)
        return torch.where(pos >= start[:, None], wd, wp)

    def _lm_loss(self, input_ids, labels, pixel_values, has_image, n_vis, grid, token_widths, return_logits=False,
                 phase=None):
        embeds, attn, lab = self.build_inputs(input_ids, labels, pixel_values, has_image, n_vis, grid)
        if phase is not None:
            wp, wd, fas = phase
            token_widths = self.phase_widths(embeds.shape[1], n_vis, has_image, wp if wp is not None else
                                             [1.0] * len(n_vis), wd, fas, embeds.device)
        with self.width_ctl.width(token_widths):
            h = self.llm.model(inputs_embeds=embeds, attention_mask=attn, use_cache=False).last_hidden_state
        # LM head and CE only where a label exists (answers are a small share of an image-heavy sequence;
        # full 152k-vocabulary logits over all ~650 positions cost ~3 GB per micro-batch for nothing)
        tgt = lab[:, 1:]
        sel = tgt != IGNORE_INDEX
        logits = self.llm.lm_head(h[:, :-1][sel])
        loss = F.cross_entropy(logits.float(), tgt[sel]) if sel.any() else logits.sum() * 0.0
        res = {"loss": loss}
        if return_logits:  # logits of the selected (answer) positions only, in batch-major order
            res.update(logits=logits, select=sel, labels=lab, attention_mask=attn)
        return res

    def gradient_checkpointing_enable(self, **kw):
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.llm.enable_input_require_grads()
        if self.ssa is not None:  # CLIP-L activations at every budget would not fit otherwise
            self.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={
                "use_reentrant": False, "context_fn": self.ssa.checkpoint_context})
        elif self.vision_trains():
            self.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
