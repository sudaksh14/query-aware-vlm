"""MobileNetV5 backend (vision.py): the split MSFA reproduces timm exactly at its native 16 x 16 output, and DelVLM
runs M3 budgets over the fused grid. Uses timm's small mobilenetv5_base with random weights (no download)."""
import pytest
import torch
from PIL import Image

timm = pytest.importorskip("timm")

from delvlm.vision import MNv5ImageProcessor, MNv5Tower  # noqa: E402
from test_generate import DEV, tiny_vlm  # noqa: E402
from test_ssa import batch  # noqa: E402


def base_tower(res):
    torch.manual_seed(0)
    m = timm.create_model("mobilenetv5_base", pretrained=False, num_classes=0).eval()
    return MNv5Tower(m, res).to(DEV)


@pytest.mark.parametrize("res", [256, 512])
@torch.no_grad()
def test_native_256_matches_timm(res):
    t = base_tower(res)
    x = torch.rand(2, 3, res, res, device=DEV)
    ref = t.m.forward_features(x)  # (B, 2048, 16, 16): MSFA pool (512: 2x2) + norm
    grid = t.fused(x)
    assert grid.shape == (2, (res // 16) ** 2, 2048)
    torch.testing.assert_close(t.pooled(grid, 256), ref.flatten(2).transpose(1, 2))


@torch.no_grad()
def test_budgets_are_pools_of_one_grid():
    t = base_tower(512)
    grid = t.fused(torch.rand(1, 3, 512, 512, device=DEV))  # 32 x 32
    for n in (1024, 256, 64, 16, 4, 1):
        assert t.pooled(grid, n).shape == (1, n, 2048)
    with pytest.raises(AssertionError):
        t.pooled(grid, 576)  # 24 does not divide 32 (576 needs 768 px: 48 x 48)


def mnv5_vlm(res=512):
    m = tiny_vlm()
    m.vision = base_tower(res)
    m.vision.requires_grad_(False)
    m.projector = torch.nn.Sequential(torch.nn.Linear(2048, 64), torch.nn.GELU(), torch.nn.Linear(64, 64)).to(DEV)
    return m


def mnv5_batch(res=512):
    b = batch()
    b["pixel_values"] = torch.rand(b["pixel_values"].shape[0], 3, res, res, device=DEV)
    return b


@torch.no_grad()
def test_delvlm_mixed_budgets_match_single():
    m = mnv5_vlm()
    assert m.is_mnv5 and m.vision_dim == 2048 and m.image_size == 512
    inp = mnv5_batch()
    mixed = [256, 64, 16]
    e_mix, _, _ = m.build_inputs(inp["input_ids"], inp["labels"], inp["pixel_values"], inp["has_image"], mixed)
    for b, n in enumerate(mixed):
        e_one, _, _ = m.build_inputs(inp["input_ids"][b:b + 1], inp["labels"][b:b + 1], inp["pixel_values"][b:b + 1],
                                     inp["has_image"][b:b + 1], [n])
        torch.testing.assert_close(e_mix[b, : e_one.shape[1]], e_one[0])
    levels = [256, 64, 16, 4]
    per = [m(n_vis=[n] * 3, **inp)["loss"] for n in levels]
    torch.testing.assert_close(m(levels=levels, **inp)["loss"], torch.stack(per).mean())


def test_frozen_encoder_trains_projector_only():
    m = mnv5_vlm()
    m.train()
    m(levels=[256, 16], **mnv5_batch())["loss"].backward()
    assert all(p.grad is None for p in m.vision.parameters())
    assert all(p.grad is not None for p in m.projector.parameters())


def test_processor_range_and_size():
    p = MNv5ImageProcessor(256)
    x = p(Image.new("RGB", (300, 200), (255, 0, 128)))["pixel_values"]
    assert x.shape == (1, 3, 256, 256) and float(x.min()) >= 0 and float(x.max()) <= 1
    torch.testing.assert_close(x[0, :, 10, 10], torch.tensor([1.0, 0.0, 128 / 255]))
