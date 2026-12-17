"""SSA: rank-nested LoRA on the frozen CLIP encoder, rank tied to the visual-token budget (ablation E1.6).

Port of FlexLLaVA llava/model/elastic/nested_lora.py (the "v8" ladder of the Collaborative VLM run 2 vs run 3
comparison): one pair of factors A (in x r_max), B (r_max x out) per targeted Linear; budget k uses the prefix
    delta_k(x) = (alpha / r_k) * (x @ A[:, :r_k]) @ B[:r_k, :]
so every budget's adapter is a sub-adapter of the largest. FlexLLaVA settings kept as defaults: targets
q/k/v/out_proj + fc1/fc2 of every CLIP layer, alpha = 1, ranks ascending as the budget shrinks
(576 -> 8, 144 -> 16, 36 -> 32, 9 -> 64), B = 0 at init (the encoder starts exactly frozen-CLIP), LR = the global LR.
One change: A and B are fp32 master weights (DelVLM otherwise trains in pure bf16, where 2e-5 updates to O(0.1)
factors round away); the product runs in the activation dtype.

Inference can run merged (set_merged): W' = W + (alpha/r) (A_r B_r)^T, computed in fp32 and rounded to W's dtype
once, so the encoder runs plain-CLIP kernels (no per-image LoRA cost). A copy of the frozen W is kept (+1 encoder copy,
0.61 GB fp16 for CLIP-L), and every budget change re-merges from it: no drift however often the budget switches.
set_merged(True, base_copy=False) is the in-place variant (a deployment option kept for the final comparison): no
copy (same memory as plain CLIP), a switch does W += delta_new - delta_old in fp32 with one rounding. Each switch adds a
rounding of W, so the weights drift slowly from a fresh merge (fp16 CLIP-L: ~2% relative output error after 200
switches, experiments/stage0/ssa_overhead.py); turning merged mode off subtracts the delta (not bit-exact either).
"""
from __future__ import annotations

import contextlib
import time
from typing import Dict, List, Sequence

import torch
import torch.nn as nn

CLIP_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


def _encoder_layers(vision: nn.Module):
    vm = getattr(vision, "vision_model", vision)
    return vm.encoder.layers


class NestedLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, max_rank: int, alpha: float = 1.0):
        super().__init__()
        self.base = base
        self.alpha = float(alpha)
        self.rank = max_rank
        self.merged = False  # True: base.weight holds W + delta(rank), the LoRA path is skipped
        self.lora_A = nn.Parameter(torch.zeros(base.in_features, max_rank, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(max_rank, base.out_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)  # as FlexLLaVA (fan computed on the (in, r) tensor)

    @torch.no_grad()
    def delta(self, r: int) -> torch.Tensor:
        """(out, in) fp32 weight update of the rank-r prefix."""
        return ((self.alpha / r) * (self.lora_A[:, :r].float() @ self.lora_B[:r].float())).t()

    @torch.no_grad()
    def delta_switch(self, r_old, r_new: int) -> torch.Tensor:
        """delta(r_new) - delta(r_old) as ONE product: the ranks are prefixes of the same factors, so the difference
        is A[:, :r_hi] diag(c) B[:r_hi] with c_i = alpha/r_new [i < r_new] - alpha/r_old [i < r_old]
        (same cost as one merge; r_old None = first merge)."""
        if r_old is None:
            return self.delta(r_new)
        r_hi = max(r_old, r_new)
        i = torch.arange(r_hi, device=self.lora_A.device)
        c = (self.alpha / r_new) * (i < r_new).float() - (self.alpha / r_old) * (i < r_old).float()
        return ((self.lora_A[:, :r_hi].float() * c) @ self.lora_B[:r_hi].float()).t()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base(x)
        r = self.rank
        a, b = self.lora_A[:, :r].to(x.dtype), self.lora_B[:r].to(x.dtype)
        return self.base(x) + (self.alpha / r) * ((x @ a) @ b)


class SSA:
    """Injects NestedLoRALinear into a vision encoder and maps a token budget to its rank."""

    def __init__(self, vision: nn.Module, levels: Sequence[int], ranks: Sequence[int], alpha: float = 1.0,
                 targets: Sequence[str] = CLIP_LORA_TARGETS, n_layers: int = None):
        """n_layers: inject only into the first n encoder layers, the ones the selected features depend on.
        DelVLM uses hidden_states[-2], so CLIP's last layer feeds nothing: adapters there never get a gradient
        (DDP "unused parameters" error, job 28696) and would only cost time. None = every layer."""
        assert len(levels) == len(ranks) and all(int(r) > 0 for r in ranks), (levels, ranks)
        self.rank_of: Dict[int, int] = {int(n): int(r) for n, r in zip(levels, ranks)}
        self.cfg = dict(levels=[int(n) for n in levels], ranks=[int(r) for r in ranks], alpha=float(alpha),
                        targets=list(targets))
        self.wrappers: List[NestedLoRALinear] = []
        self._base_w = None       # frozen W copies while merged (base_copy mode)
        self.merge_mode = None    # None (LoRA path) | "copy" (re-merge from the base copy) | "inplace" (delta switch)
        self.merged_budget = None
        self.n_merges, self.merge_ms = 0, 0.0
        self.cfg["n_layers"] = n_layers
        roots = [vision]
        if n_layers is not None:
            roots = list(_encoder_layers(vision))[:n_layers]
        for root in roots:
            self._inject(root, set(targets), max(self.rank_of.values()), alpha)
        assert self.wrappers, "no SSA target Linear found in the vision encoder"

    def _inject(self, module: nn.Module, targets, r_max, alpha):
        for name, child in module.named_children():
            if isinstance(child, nn.Linear) and name in targets:
                w = NestedLoRALinear(child, r_max, alpha)
                setattr(module, name, w)
                self.wrappers.append(w)
            else:
                self._inject(child, targets, r_max, alpha)

    def set_budget(self, n_vis: int):
        if int(n_vis) not in self.rank_of:
            raise KeyError(f"SSA has no rank for budget {n_vis} (trained budgets: {sorted(self.rank_of)})")
        r = self.rank_of[int(n_vis)]
        for w in self.wrappers:
            w.rank = r
        if self.merge_mode is not None and self.merged_budget != int(n_vis):
            self._merge(int(n_vis))

    @torch.no_grad()
    def _merge(self, n_vis: int):
        t = time.perf_counter()
        r = self.rank_of[n_vis]
        if self.merge_mode == "copy":
            for w, w0 in zip(self.wrappers, self._base_w):
                w.base.weight.copy_((w0.float() + w.delta(r)).to(w0.dtype))  # one rounding
                w.merged = True
        else:  # in place: W + delta_new - delta_old, one rounding per switch (accumulates)
            r_old = self.rank_of[self.merged_budget] if self.merged_budget is not None else None
            for w in self.wrappers:
                w.base.weight.copy_((w.base.weight.float() + w.delta_switch(r_old, r)).to(w.base.weight.dtype))
                w.merged = True
        if self.wrappers[0].base.weight.is_cuda:
            torch.cuda.synchronize()
        self.merged_budget = n_vis
        self.n_merges += 1
        self.merge_ms += 1e3 * (time.perf_counter() - t)

    @torch.no_grad()
    def set_merged(self, on: bool = True, base_copy: bool = True):
        """Inference only. On: merge the current budget's adapter into W. base_copy=True keeps a copy of the frozen W
        and re-merges from it on every budget change (exact, +1 encoder copy); base_copy=False switches in place
        (no copy, slow rounding drift). Off: restore W (exactly with the copy, by subtracting the delta without)."""
        if on and self.merge_mode is None:
            assert not any(p.requires_grad for p in self.parameters()), "merged mode is for inference (freeze SSA)"
            self.merge_mode = "copy" if base_copy else "inplace"
            if base_copy:
                self._base_w = [w.base.weight.detach().clone() for w in self.wrappers]
            r = self.wrappers[0].rank
            self._merge(next(n for n, rr in self.rank_of.items() if rr == r))
        elif on:
            assert self.merge_mode == ("copy" if base_copy else "inplace"), f"already merged ({self.merge_mode})"
        elif not on and self.merge_mode is not None:
            if self.merge_mode == "copy":
                for w, w0 in zip(self.wrappers, self._base_w):
                    w.base.weight.copy_(w0)
                    w.merged = False
            else:
                r = self.rank_of[self.merged_budget]
                for w in self.wrappers:
                    w.base.weight.copy_((w.base.weight.float() - w.delta(r)).to(w.base.weight.dtype))
                    w.merged = False
            self._base_w, self.merged_budget, self.merge_mode = None, None, None

    @contextlib.contextmanager
    def _at_rank(self, r: int):
        old = self.wrappers[0].rank
        for w in self.wrappers:
            w.rank = r
        try:
            yield
        finally:
            for w in self.wrappers:
                w.rank = old

    def checkpoint_context(self):
        """context_fn for non-reentrant activation checkpointing. The rank is module state and the M3 loss runs all
        budgets' forwards before one backward, so a recomputed layer would otherwise see the LAST budget's rank
        (CheckpointError, job 28690). Called at each checkpointed forward: it captures the rank in use and restores
        it around that layer's recomputation."""
        return contextlib.nullcontext(), self._at_rank(self.wrappers[0].rank)

    def parameters(self):
        for w in self.wrappers:
            yield w.lora_A
            yield w.lora_B
