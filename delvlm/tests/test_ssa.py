"""SSA (ssa.py + DelVLM integration): identity at init, nesting, per-budget encoding, gradients, save/load."""
import os

import torch

from delvlm.model import IGNORE_INDEX
from delvlm.ssa import NestedLoRALinear
from test_generate import DEV, prompts, tiny_vlm

LEVELS, RANKS = [576, 144, 36, 9], [2, 4, 6, 8]


def batch(B=3):
    ids, pix, has = prompts(B)
    T = max(len(x) for x in ids)
    x = torch.full((B, T), -1, dtype=torch.long)
    for b, i in enumerate(ids):
        x[b, : len(i)] = i
    lab = torch.where(x >= 0, x, torch.full_like(x, IGNORE_INDEX))
    lab[:, :4] = IGNORE_INDEX
    return dict(input_ids=x.to(DEV), labels=lab.to(DEV), pixel_values=pix.to(DEV), has_image=has.to(DEV))


def randomise(m, seed=3):
    g = torch.Generator().manual_seed(seed)
    for w in m.ssa.wrappers:
        w.lora_B.data = (torch.randn(w.lora_B.shape, generator=g) * 0.5).to(w.lora_B.device)


@torch.no_grad()
def test_zero_init_is_identity():
    m = tiny_vlm()
    inp = batch()
    ref = m(levels=LEVELS, **inp)["loss"]
    m.enable_ssa(LEVELS, RANKS)
    # 2 CLIP layers, features = hidden_states[-2] = output of layer 1: only layer 1 gets (q, k, v, out_proj, fc1, fc2)
    assert len(m.ssa.wrappers) == 6 and m.ssa.cfg["n_layers"] == 1
    torch.testing.assert_close(m(levels=LEVELS, **inp)["loss"], ref)


@torch.no_grad()
def test_prefix_nesting():
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 5)
    w = NestedLoRALinear(lin, 6, alpha=2.0)
    w.lora_B.data.normal_()
    x = torch.randn(3, 8)
    for r in (1, 3, 6):
        w.rank = r
        torch.testing.assert_close(w(x), lin(x) + (2.0 / r) * (x @ w.lora_A[:, :r]) @ w.lora_B[:r])


@torch.no_grad()
def test_per_sample_budgets_match_levels():
    m = tiny_vlm()
    m.enable_ssa(LEVELS, RANKS)
    randomise(m)
    inp = batch()
    per_level = [m(n_vis=[n] * 3, **inp)["loss"] for n in LEVELS]
    torch.testing.assert_close(m(levels=LEVELS, **inp)["loss"], torch.stack(per_level).mean())
    # budgets really differ once the LoRA is non-zero
    assert len({round(float(l), 5) for l in per_level}) == len(LEVELS)
    # a mixed-budget batch encodes each sample at its own rank
    mixed = [576, 144, 9]
    e_mix, _, _ = m.build_inputs(inp["input_ids"], inp["labels"], inp["pixel_values"], inp["has_image"], mixed)
    for b, n in enumerate(mixed):
        e_one, _, _ = m.build_inputs(inp["input_ids"][b:b + 1], inp["labels"][b:b + 1], inp["pixel_values"][b:b + 1],
                                     inp["has_image"][b:b + 1], [n])
        torch.testing.assert_close(e_mix[b, : e_one.shape[1]], e_one[0])


def test_gradients_reach_used_rank_only():
    m = tiny_vlm()
    m.enable_ssa(LEVELS, RANKS)
    m.requires_grad_(False)
    for p in m.ssa_parameters():
        p.requires_grad_(True)
    m.train()
    m(n_vis=[576] * 3, **batch())["loss"].backward()  # budget 576 -> rank 2
    w = m.ssa.wrappers[0]
    assert w.lora_B.grad[:2].abs().sum() > 0 and w.lora_A.grad[:, :2].abs().sum() == 0  # B=0: dA = 0 at step 0
    assert w.lora_B.grad[2:].abs().sum() == 0
    assert w.lora_A.dtype == torch.float32


@torch.no_grad()
def test_save_load_roundtrip(tmp_path):
    m = tiny_vlm()
    m.enable_ssa(LEVELS, RANKS)
    randomise(m)
    m.save_components(str(tmp_path), save_llm=False)
    assert os.path.exists(tmp_path / "ssa.bin")
    m2 = tiny_vlm()
    m2.enable_ssa(**m.cfg["ssa"])
    m2.load_ssa(str(tmp_path))
    inp = batch()
    torch.testing.assert_close(m2(levels=LEVELS, **inp)["loss"], m(levels=LEVELS, **inp)["loss"])


def test_checkpointed_grads_match_plain():
    """All budgets' forwards, then one backward, with CLIP activation checkpointing: the recomputation must use each
    budget's own rank (the CheckpointError of job 28690) and give the same gradients as no checkpointing."""
    grads = []
    for ckpt in (False, True):
        m = tiny_vlm()
        m.enable_ssa(LEVELS, RANKS)
        randomise(m)
        m.requires_grad_(False)
        for p in m.ssa_parameters():
            p.requires_grad_(True)
        if ckpt:
            m.gradient_checkpointing_enable()
        m.train()
        m(levels=LEVELS, **batch())["loss"].backward()
        grads.append(torch.cat([p.grad.flatten() for p in m.ssa_parameters()]))  # every adapter is used now
    assert grads[0].abs().sum() > 0
    torch.testing.assert_close(grads[1], grads[0])


@torch.no_grad()
def test_merged_matches_unmerged_and_switches_cleanly():
    """fp32: merged == unmerged at every budget; re-merging from the base copy after many switches is bitwise
    equal to a first merge (no drift); unmerging restores the frozen W bitwise."""
    m = tiny_vlm()
    m.enable_ssa(LEVELS, RANKS)
    randomise(m)
    for p in m.ssa_parameters():
        p.requires_grad_(False)
    inp = batch()
    w0 = [w.base.weight.clone() for w in m.ssa.wrappers]
    ref = {n: m(n_vis=[n] * 3, **inp)["loss"] for n in LEVELS}
    m.ssa.set_budget(144)
    m.ssa.set_merged(True)
    assert m.ssa.merged_budget == 144
    first = {}
    for k in range(3):
        for n in LEVELS:
            loss = m(n_vis=[n] * 3, **inp)["loss"]
            torch.testing.assert_close(loss, ref[n], atol=1e-5, rtol=1e-5)
            weights = [w.base.weight.clone() for w in m.ssa.wrappers]
            if k == 0:
                first[n] = weights
            else:
                assert all(torch.equal(a, b) for a, b in zip(weights, first[n]))
    assert m.ssa.n_merges == 1 + 3 * len(LEVELS)  # set_merged (144), then every budget change (576 != 144 first)
    m.ssa.set_merged(False)
    assert all(torch.equal(w.base.weight, a) for w, a in zip(m.ssa.wrappers, w0))
    torch.testing.assert_close(m(n_vis=[9] * 3, **inp)["loss"], ref[9])


def test_inplace_merge_no_copy_small_drift():
    """In-place merged switching (no base copy): the first merge equals the copy mode's bitwise; after many switches
    the outputs stay equal to unmerged within fp32 rounding (drift is a rounding effect, visible in fp16 only);
    turning it off restores W up to that rounding."""
    m = tiny_vlm()
    m.enable_ssa(LEVELS, RANKS)
    randomise(m)
    for p in m.ssa_parameters():
        p.requires_grad_(False)
    inp = batch()
    w0 = [w.base.weight.clone() for w in m.ssa.wrappers]
    ref = {n: m(n_vis=[n] * 3, **inp)["loss"] for n in LEVELS}
    m.ssa.set_budget(144)
    m.ssa.set_merged(True, base_copy=False)
    assert m.ssa.merge_mode == "inplace" and m.ssa._base_w is None
    copy_w = [(a.float() + w.delta(4)).to(a.dtype) for w, a in zip(m.ssa.wrappers, w0)]  # 144 -> rank 4
    assert all(torch.equal(w.base.weight, c) for w, c in zip(m.ssa.wrappers, copy_w))
    for _ in range(5):
        for n in LEVELS:
            torch.testing.assert_close(m(n_vis=[n] * 3, **inp)["loss"], ref[n], atol=1e-5, rtol=1e-5)
    assert m.ssa.n_merges == 1 + 5 * len(LEVELS)
    m.ssa.set_merged(False)
    assert m.ssa.merge_mode is None
    for w, a in zip(m.ssa.wrappers, w0):
        torch.testing.assert_close(w.base.weight, a, atol=1e-5, rtol=0)


@torch.no_grad()
def test_delta_switch_is_one_product_of_the_difference():
    torch.manual_seed(0)
    w = NestedLoRALinear(torch.nn.Linear(12, 7), 8, alpha=1.5)
    w.lora_B.data.normal_()
    for r_old, r_new in [(2, 8), (8, 2), (4, 6), (6, 4), (3, 3)]:
        torch.testing.assert_close(w.delta_switch(r_old, r_new), w.delta(r_new) - w.delta(r_old), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(w.delta_switch(None, 5), w.delta(5))
