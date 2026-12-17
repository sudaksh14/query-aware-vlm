"""LLaVA-format data (LCS-558K, LLaVA-665K) for Qwen3.

Templates
  * "plain" (alignment, as LLaVA-1.5 Stage 1): <image> + caption + <|im_end|>, loss on the caption only.
  * "qwen3" (SFT): Qwen3 chat format in non-thinking mode, matching apply_chat_template(enable_thinking=False)
    at inference. Every assistant turn is "<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>\n";
    the think stub belongs to the prompt (no loss), loss is on {answer}<|im_end|>.
The <image> placeholder becomes IMAGE_TOKEN_INDEX; the model splices N pooled visual tokens there.
Images are padded to square with the encoder's mean colour (LLaVA-1.5 "pad"), then processed for the vision
backend (CLIP: 336 px; MobileNetV5: bicubic to vision_res, [0, 1]).
Each sample also returns `final_answer_start`: the token index (pre-splice) where the last assistant answer
starts. The elastic stage runs those tokens at decode width; everything before is prompt (prefill width).
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from .model import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from .vision import make_image_processor

THINK_STUB = "<think>\n\n</think>\n\n"


def expand2square(img: Image.Image, bg) -> Image.Image:
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    out = Image.new(img.mode, (s, s), bg)
    out.paste(img, ((s - w) // 2, (s - h) // 2))
    return out


class LlavaJsonDataset(Dataset):
    def __init__(self, json_path: str, image_root: str, tokenizer, template: str = "qwen3",
                 max_len: int = 2048, vision_name: str = "openai/clip-vit-large-patch14-336",
                 limit: int = 0, seed: int = 0, vision_res: Optional[int] = None):
        self.data = json.load(open(json_path))
        if limit:
            random.Random(seed).shuffle(self.data)
            self.data = self.data[:limit]
        self.root, self.tok, self.template, self.max_len = image_root, tokenizer, template, max_len
        self.proc = make_image_processor(vision_name, vision_res)
        self.bg = tuple(int(x * 255) for x in self.proc.image_mean)
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def __len__(self):
        return len(self.data)

    def _ids(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def _encode_with_image(self, text: str) -> List[int]:
        if "<image>" not in text:
            return self._ids(text)
        a, b = text.split("<image>", 1)
        return self._ids(a) + [IMAGE_TOKEN_INDEX] + self._ids(b)

    def tokenize(self, conv: List[Dict]) -> Dict:
        ids, labels = [], []
        final_start = 0
        if self.template == "plain":
            # LLaVA "plain": the image, then the caption; the instruction text is dropped
            cap = conv[1]["value"]
            ids = [IMAGE_TOKEN_INDEX]
            labels = [IGNORE_INDEX]
            a = self._ids(cap) + [self.im_end]
            final_start = len(ids)
            ids += a; labels += a
        else:
            for turn in conv:
                if turn["from"] in ("human", "user"):
                    v = turn["value"].replace("<image>\n", "<image>").replace("\n<image>", "<image>")
                    v = v.replace("<image>", "<image>\n", 1) if v.startswith("<image>") else v
                    p = self._encode_with_image(f"<|im_start|>user\n{v}<|im_end|>\n")
                    ids += p; labels += [IGNORE_INDEX] * len(p)
                else:
                    p = self._ids(f"<|im_start|>assistant\n{THINK_STUB}")
                    ids += p; labels += [IGNORE_INDEX] * len(p)
                    final_start = len(ids)
                    a = self._ids(turn["value"]) + [self.im_end]
                    ids += a; labels += a
                    nl = self._ids("\n")
                    ids += nl; labels += [IGNORE_INDEX] * len(nl)
        if len(ids) > self.max_len:  # truncate; never cut the image sentinel
            ids, labels = ids[: self.max_len], labels[: self.max_len]
            final_start = min(final_start, self.max_len)
        return dict(input_ids=torch.tensor(ids), labels=torch.tensor(labels), final_answer_start=final_start)

    def __getitem__(self, i):
        ex = self.data[i]
        out = self.tokenize(ex["conversations"])
        if "image" in ex:
            try:
                img = Image.open(os.path.join(self.root, ex["image"])).convert("RGB")
            except Exception:
                return self[(i + 1) % len(self)]
            img = expand2square(img, self.bg)
            out["pixel_values"] = self.proc(img, return_tensors="pt")["pixel_values"][0]
            out["has_image"] = True
        else:
            out["pixel_values"] = torch.zeros(3, self.proc.size, self.proc.size)
            out["has_image"] = False
            out["input_ids"] = out["input_ids"][out["input_ids"] != IMAGE_TOKEN_INDEX]
            out["labels"] = out["labels"][: len(out["input_ids"])]
        return out


def collate(batch: List[Dict]) -> Dict:
    T = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), T), -1, dtype=torch.long)
    lab = torch.full((len(batch), T), IGNORE_INDEX, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = b["input_ids"]; lab[i, :n] = b["labels"]
    return dict(input_ids=ids, labels=lab,
                pixel_values=torch.stack([b["pixel_values"] for b in batch]),
                has_image=torch.tensor([b["has_image"] for b in batch]),
                final_answer_start=torch.tensor([b["final_answer_start"] for b in batch]))
