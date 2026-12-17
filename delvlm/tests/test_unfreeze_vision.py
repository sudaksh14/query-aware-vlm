"""M3's published recipe (unfrozen CLIP): trainable set, shared-pass gradient == per-scale re-encoding, text-only
micro-batches keep the vision weights in the graph (DDP), trained CLIP saved and reloaded."""
import torch
from transformers import CLIPVisionModel

from test_generate import DEV, tiny_vlm
from test_ssa import LEVELS, batch


def vision_grads(m):
    return {k: p.grad.clone() for k, p in m.vision.named_parameters() if p.requires_grad}


def test_trainable_set_excludes_unused_layers():
    m = tiny_vlm()
    m.unfreeze_vision()
    tr = {k for k, p in m.vision.named_parameters() if p.requires_grad}
    # 2 layers, features = output of layer 0 (hidden_states[-2]): layer 1 and post-LN never get a gradient
    assert any(".layers.0." in k for k in tr) and not any(".layers.1." in k for k in tr)
    assert not any("post_layernorm" in k for k in tr) and any("embeddings" in k for k in tr)
    m.train()
    m(levels=LEVELS, **batch())["loss"].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.vision.parameters() if p.requires_grad)


def test_shared_pass_gradient_equals_per_scale_reencoding():
    """M3's code re-encodes the image once per scale; our one shared pass must give the same gradient."""
    m = tiny_vlm()
    m.requires_grad_(False)
    m.unfreeze_vision()
    m.train()
    inp = batch()
    m(levels=LEVELS, **inp)["loss"].backward()
    shared = vision_grads(m)
    m.zero_grad(set_to_none=True)
    losses = []
    for n in LEVELS:  # fresh encoder pass per scale, as matryoshka-mm llava_llama.py does
        g = m.encode_images(inp["pixel_values"][inp["has_image"]])
        losses.append(m._lm_loss(inp["input_ids"], inp["labels"], inp["pixel_values"], inp["has_image"], [n] * 3, g,
                                 None)["loss"])
    torch.stack(losses).mean().backward()
    for k, gr in vision_grads(m).items():
        torch.testing.assert_close(gr, shared[k], rtol=1e-4, atol=1e-6)


def test_text_only_batch_keeps_vision_in_graph():
    m = tiny_vlm()
    m.unfreeze_vision()
    m.train()
    inp = batch()
    inp["has_image"] = torch.zeros_like(inp["has_image"])
    inp["input_ids"] = torch.where(inp["input_ids"] < -1, torch.ones_like(inp["input_ids"]), inp["input_ids"])
    m(levels=LEVELS, **inp)["loss"].backward()
    assert all(p.grad is not None for p in m.vision.parameters() if p.requires_grad)


def test_trained_vision_saved_and_reloaded(tmp_path):
    m = tiny_vlm()
    m.unfreeze_vision()
    with torch.no_grad():
        for p in m.vision.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
    m.save_components(str(tmp_path), save_llm=False)
    v2 = CLIPVisionModel.from_pretrained(str(tmp_path / "vision")).to(DEV)
    for (k, a), (_, b) in zip(m.vision.state_dict().items(), v2.state_dict().items()):
        torch.testing.assert_close(a, b, msg=k)
