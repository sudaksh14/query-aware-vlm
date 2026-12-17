r"""lmms-eval (FlexLLaVA's pinned copy, v0.1.2) model wrapper for DelVLM checkpoints.

Run (one GPU; batch 1 or left-padded batches, see generate.py):
  python -m delvlm.eval_lmms --model delvlm \
      --model_args pretrained=<ckpt>,n_vis=144,prefill_width=1.0,decode_width=0.5 \  (batch_size: CLI flag only)
      --tasks mme,pope,scienceqa_img,textvqa_val,gqa --batch_size 1 --log_samples --output_path <dir>

The launcher imports lmms_eval, registers "delvlm" (lmms-eval itself is unmodified), then hands the argv to
lmms_eval's own CLI. Every checkpoint kind (dense, M3, reordered, elastic) loads through DelVLM.from_checkpoint.

Prompt, image preprocessing and template are the training ones (data.py): image padded to square with the CLIP
mean colour, CLIP-processed at 336 px, "<image>\n" + the task's question in a Qwen3 non-thinking user turn.
Greedy decoding only (every task used here asks for temperature 0); other gen_kwargs are reported and ignored.
"""
from __future__ import annotations

import logging
import sys
import time
from typing import List, Tuple

import torch
from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from PIL import Image
from tqdm import tqdm
from transformers import AutoTokenizer

from .data import expand2square
from .vision import make_image_processor
from .generate import chat_prompt, encode_prompt, generate
from .model import DelVLM

eval_logger = logging.getLogger("lmms-eval")


@register_model("delvlm")
class DelVLMLmms(lmms):
    def __init__(self, pretrained: str, n_vis: int = 576, prefill_width: float = 1.0, decode_width: float = 1.0,
                 batch_size: int = 1, device: str = "cuda", dtype: str = "bfloat16", max_new_tokens: int = 1024,
                 ssa_merge: str = "0", ssa_switches: int = 0, **kwargs) -> None:
        super().__init__()
        assert not kwargs, f"unexpected model_args: {kwargs}"
        from accelerate import Accelerator
        acc = Accelerator()
        if acc.num_processes > 1:
            self._device = torch.device(f"cuda:{acc.local_process_index}")
            self._rank, self._world_size = acc.local_process_index, acc.num_processes
        else:
            self._device = torch.device(device)
        self.accelerator = acc
        self.model = DelVLM.from_checkpoint(pretrained, dtype=getattr(torch, dtype)).to(self._device).eval()
        self.tok = AutoTokenizer.from_pretrained(pretrained)
        # ssa_merge: 0 = LoRA path (unmerged); 1/copy = merged, re-merge from a base copy (exact);
        # inplace = merged, delta switch without a copy (drifts). ssa_switches=K: K random budget switches (seed 0)
        # before evaluating at n_vis, to measure the drift a long-running in-place deployment accumulates.
        m = str(ssa_merge).lower()
        self.ssa_merge = {"0": None, "false": None, "no": None, "1": "copy", "true": "copy", "yes": "copy",
                          "copy": "copy", "inplace": "inplace"}[m]
        self.ssa_switches = int(ssa_switches)
        if self.model.ssa is not None:
            ssa = self.model.ssa
            for p in self.model.ssa_parameters():
                p.requires_grad_(False)
            ssa.set_budget(int(n_vis))
            if self.ssa_merge:
                ssa.set_merged(True, base_copy=self.ssa_merge == "copy")
            if self.ssa_switches:
                import random as _r
                rng, others = _r.Random(0), sorted(n for n in ssa.rank_of if n != int(n_vis))
                cur = int(n_vis)
                for _ in range(self.ssa_switches - 1):
                    cur = rng.choice([n for n in ssa.rank_of if n != cur])
                    ssa.set_budget(cur)
                if cur == int(n_vis):
                    ssa.set_budget(rng.choice(others))
                ssa.set_budget(int(n_vis))
        elif self.ssa_merge or self.ssa_switches:
            eval_logger.warning("[delvlm] ssa_merge/ssa_switches set but the checkpoint has no SSA: ignored")
            self.ssa_merge, self.ssa_switches = None, 0
        self.proc = make_image_processor(self.model.cfg["vision_name"], self.model.cfg.get("vision_res"))
        self.bg = tuple(int(x * 255) for x in self.proc.image_mean)
        self.n_vis, self.wp, self.wd = int(n_vis), float(prefill_width), float(decode_width)
        self.batch_size_per_gpu, self.default_max_new = int(batch_size), int(max_new_tokens)
        self.stop_ids = sorted({self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id} - {None})
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.stop_ids[0]
        self._records = {}
        self._warned = set()
        eval_logger.info(f"[delvlm] {pretrained}: N={self.n_vis} w_p={self.wp} w_d={self.wd} "
                         f"batch={self.batch_size_per_gpu} (left-padded) dtype={dtype} "
                         f"ssa={self._ssa_mode()} switches={self.ssa_switches}")

    def _ssa_mode(self):
        if self.model.ssa is None:
            return "none"
        return {"copy": "merged", "inplace": "merged_inplace"}.get(self.ssa_merge, "unmerged")

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    def _warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            eval_logger.warning(msg)

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("delvlm scores generation tasks only")

    def _pixels(self, visual):
        if isinstance(visual, list):
            if len(visual) > 1:
                self._warn_once("multi", "[delvlm] several images per document: using the first (LLaVA-1.5 style)")
            visual = visual[0] if visual else None
        if visual is None:
            return None
        img = expand2square(visual.convert("RGB") if isinstance(visual, Image.Image) else visual, self.bg)
        return self.proc(img, return_tensors="pt")["pixel_values"][0]

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []
        # longest prompt first (OOM early, as the LLaVA wrapper); grouped by gen_kwargs
        reord = utils.Collator([r.args for r in requests], lambda x: (-len(x[0]), x[0]), grouping=True)
        chunks = reord.get_batched(n=self.batch_size, batch_fn=None)
        pbar = tqdm(total=(len(requests) + self.batch_size - 1) // self.batch_size, disable=(self.rank != 0),
                    desc="Model Responding")
        for chunk in chunks:
            contexts, all_kw, doc_to_visual, doc_id, task, split = zip(*chunk)
            kw = dict(all_kw[0])
            until = kw.pop("until", None) or []
            until = [until] if isinstance(until, str) else list(until)
            max_new = int(kw.pop("max_new_tokens", self.default_max_new))
            if float(kw.get("temperature", 0) or 0) > 0 or int(kw.get("num_beams", 1) or 1) > 1:
                self._warn_once(("sample", task[0]), f"[delvlm] {task[0]}: sampling/beam kwargs {kw} ignored, greedy")
            ids, pix, has = [], [], []
            for i in range(len(contexts)):
                p = self._pixels(doc_to_visual[i](self.task_dict[task[i]][split[i]][doc_id[i]]))
                ids.append(encode_prompt(self.tok, chat_prompt(contexts[i], p is not None)))
                pix.append(p if p is not None else torch.zeros(3, self.proc.size, self.proc.size))
                has.append(p is not None)
            t0 = time.time()
            outs = generate(self.model, ids, torch.stack(pix), torch.tensor(has), n_vis=self.n_vis,
                            prefill_width=self.wp, decode_width=self.wd, max_new_tokens=max_new,
                            stop_ids=self.stop_ids, pad_id=self.pad_id)
            dt = (time.time() - t0) / len(outs)
            for i, o in enumerate(outs):
                text = self.tok.decode(o, skip_special_tokens=True)
                for term in until:
                    if term:
                        text = text.split(term)[0]
                text = text.strip()
                n_img = int(has[i])
                self._records.setdefault(task[i], []).append(
                    (len(ids[i]) - n_img + n_img * self.n_vis, len(o), dt))
                res.append(text)
                self.cache_hook.add_partial("generate_until", (contexts[i], all_kw[i]), text)
            pbar.update(1)
        pbar.close()
        return reord.get_original(res)

    def efficiency_summary(self):
        """Per task: mean LLM prompt length (visual tokens included), mean answer length, wall time per sample.
        Wall time is the masked accuracy path on a cluster GPU, not a deployment latency."""
        out = {}
        for t, rs in self._records.items():
            n = len(rs)
            ssa = self.model.ssa
            out[t] = dict(samples=n, n_visual_tokens=self.n_vis, prefill_width=self.wp, decode_width=self.wd,
                          ssa=self._ssa_mode(), ssa_switches=self.ssa_switches,
                          ssa_merges=getattr(ssa, "n_merges", 0), ssa_merge_ms=getattr(ssa, "merge_ms", 0.0),
                          mean_prompt_len=sum(r[0] for r in rs) / n, mean_gen_len=sum(r[1] for r in rs) / n,
                          max_gen_len=max(r[1] for r in rs), wall_s_per_sample=sum(r[2] for r in rs) / n)
        return out


def main():
    from lmms_eval.__main__ import cli_evaluate
    cli_evaluate()


if __name__ == "__main__":
    sys.exit(main())
