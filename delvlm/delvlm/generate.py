"""Batched greedy generation for DelVLM at a visual-token budget N and prefill/decode widths (w_p, w_d).

Used by the lmms-eval wrapper (eval_lmms.py). Rules it follows:
  * Left padding. Batched right-padded generation scored padded documents at about 0% in FlexLLaVA
    (plan_revision_2026-12-08 §4, eval hazard 2), so prompts are aligned on their last token and positions
    count real tokens only. tests/test_generate.py checks batch-of-B output == batch-1 output.
  * The splice is the training one (DelVLM.build_inputs), so the image sits where training put it.
  * Widths follow the training phase rule (DelVLM.phase_widths): every prompt token, including the last one
    (whose output is the first answer token), runs at w_p; every generated token is fed back at w_d.
    Narrowing is free, widening needs a re-prefill, so w_d > w_p is rejected.
  * Widths use the masked TokenWidthController, which is exact for the sliced model (tests/test_width_equivalence.py).
    This path measures accuracy, not latency: the masked matmuls still run at full size.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
from transformers import DynamicCache

from .model import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DelVLM

THINK_STUB = "<think>\n\n</think>\n\n"


def chat_prompt(question: str, with_image: bool) -> str:
    """The SFT template (data.py, "qwen3"): one user turn, the image first, then the non-thinking stub."""
    q = question
    if with_image and "<image>" not in q:
        q = "<image>\n" + q
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{THINK_STUB}"


def encode_prompt(tokenizer, text: str) -> torch.Tensor:
    """Tokenise like LlavaJsonDataset._encode_with_image: the first <image> becomes IMAGE_TOKEN_INDEX."""
    if "<image>" not in text:
        return torch.tensor(tokenizer(text, add_special_tokens=False).input_ids)
    a, b = text.split("<image>", 1)
    ids = tokenizer(a, add_special_tokens=False).input_ids + [IMAGE_TOKEN_INDEX] + \
        tokenizer(b, add_special_tokens=False).input_ids
    return torch.tensor(ids)


def _left_pad(embeds: torch.Tensor, attn: torch.Tensor):
    """Right-padded (B, T, H) from build_inputs -> left-padded copies and position ids over real tokens."""
    B, T, _ = embeds.shape
    lens = attn.sum(1)
    out_e, out_a = torch.zeros_like(embeds), torch.zeros_like(attn)
    for b in range(B):
        n = int(lens[b])
        out_e[b, T - n:] = embeds[b, :n]
        out_a[b, T - n:] = 1
    pos = (out_a.cumsum(1) - 1).clamp(min=0)
    return out_e, out_a, pos


@torch.inference_mode()
def generate(model: DelVLM, input_ids: Sequence[torch.Tensor], pixel_values: Optional[torch.Tensor],
             has_image: torch.Tensor, n_vis: int = 576, prefill_width: float = 1.0, decode_width: float = 1.0,
             max_new_tokens: int = 128, stop_ids: Sequence[int] = (), pad_id: int = 0) -> List[List[int]]:
    """input_ids: B 1-D prompts (IMAGE_TOKEN_INDEX marks the image). pixel_values: (B, 3, 336, 336), rows without
    an image are ignored. Returns the generated ids per sample (the stop token excluded)."""
    if decode_width > prefill_width + 1e-6:
        raise ValueError(f"decode width {decode_width} > prefill width {prefill_width}: widening needs a re-prefill")
    dev = next(model.llm.parameters()).device
    B = len(input_ids)
    T = max(len(x) for x in input_ids)
    ids = torch.full((B, T), -1, dtype=torch.long)
    for b, x in enumerate(input_ids):
        ids[b, : len(x)] = x
    ids = ids.to(dev)
    has_image = has_image.to(dev)
    if pixel_values is None:
        pixel_values = torch.zeros(B, 3, model.image_size, model.image_size)
    pixel_values = pixel_values.to(dev)
    embeds, attn, _ = model.build_inputs(ids, torch.full_like(ids, IGNORE_INDEX), pixel_values, has_image, [n_vis] * B)
    embeds, attn, pos = _left_pad(embeds, attn)

    ctl, llm = model.width_ctl, model.llm
    narrow_p, narrow_d = prefill_width < 1.0, decode_width < 1.0
    cache = DynamicCache()
    with ctl.width(torch.full(attn.shape, float(prefill_width), device=dev) if narrow_p else None):
        h = llm.model(inputs_embeds=embeds, attention_mask=attn, position_ids=pos, past_key_values=cache,
                      use_cache=True).last_hidden_state
    nxt = llm.lm_head(h[:, -1]).argmax(-1)

    stop = torch.tensor(sorted(set(stop_ids)) or [-1], device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    out = [[] for _ in range(B)]
    emb = llm.get_input_embeddings()
    last_pos = pos[:, -1:]
    for step in range(max_new_tokens):
        hit = torch.isin(nxt, stop)
        for b in range(B):
            if not done[b] and not hit[b]:
                out[b].append(int(nxt[b]))
        done |= hit
        if bool(done.all()) or step == max_new_tokens - 1:
            break
        tok = torch.where(done, torch.full_like(nxt, pad_id), nxt)[:, None]
        attn = torch.cat([attn, attn.new_ones(B, 1)], 1)
        last_pos = last_pos + 1
        with ctl.width(torch.full((B, 1), float(decode_width), device=dev) if narrow_d else None):
            h = llm.model(inputs_embeds=emb(tok), attention_mask=attn, position_ids=last_pos, past_key_values=cache,
                          use_cache=True).last_hidden_state
        nxt = llm.lm_head(h[:, -1]).argmax(-1)
    ctl.widths = None
    return out
