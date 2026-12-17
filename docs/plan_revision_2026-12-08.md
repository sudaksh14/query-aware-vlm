# Plan revision, 8 December 2026: your PDF comments, reuse from FlexLLaVA, and Stage 0 as started

This note changes [doubly_elastic_vlm_research_plan.md](doubly_elastic_vlm_research_plan.md). The annotated PDF next to it stays untouched. Where this note and the plan disagree, this note wins until the plan is updated.

Sources read for this revision:
- the 8 annotations in `doubly_elastic_vlm_research_plan.pdf`;
- the NestVLM slides of 25 November 2026;
- Collaborative VLM: `docs/brainstorm.md` §13 to §19 and `docs/research_memo_token_ladder_iea_aie.md`;
- the Collaborative VLM run ledger `SUBMITTED_RUNS.tsv` and that project's Claude memory and sessions up to 17 November;
- the Nemotron Elastic paper ([arXiv 2511.16664](https://arxiv.org/abs/2511.16664), HTML v1);
- the vendored HydraLLM trainer.

## 1. Your comments and what changes

| # | Page | Comment (short) | Change |
| --- | --- | --- | --- |
| 1 | 2 | Qwen3-1.7B is a good choice; also check Gemma 3, as in HydraLLM | Qwen3-1.7B stays the main backbone and Qwen3-0.6B the pilot. **Gemma 3 1B** is the second backbone, for the width axis only (see §3). The Stage 0 microbenchmark already includes it. Caveat: Gemma 3 1B has one KV head, so width cannot shrink its KV cache, only its query heads and FFN. |
| 2 | 5 | Use the HydraLLM / Nemotron Elastic recipe instead of our sandwich rule | The main recipe becomes the Nemotron Elastic one (§2). The sandwich rule moves to an ablation on the 0.6B pilot. |
| 3 | 6 | Reuse information and checkpoints from FlexLLaVA / Collaborative VLM | See §4: data, encoder cache, eval harness, code paths, Orin measurements and checkpoints that can be reused, and what cannot. |
| 4 | 10 | Add an ablation that also narrows prefill (narrow KV cache) | Added as **E2.11** with a decision rule. If uniform-narrow (w_p = w_d) matches prefill-wide/decode-narrow within the bootstrap interval on the long-answer group, width elasticity is offered for both phases: the larger saving, and prefill gets cheaper too. If asymmetric wins, decode-only stays the headline. Both outcomes are reportable. |
| 5 | 11 | M3 pooling is verified best for low training budgets; M3 + SSA beat PARCEL at 170x less data | The token axis is fixed to M3 average pooling, **projected first, then pooled** (FlexLLaVA run 3 vs run 1). PARCEL and learned-query resamplers are dropped from the plan, and E1.1 (pool before vs after the projector) is answered already at TinyLlama scale and dropped. |
| 6 | 12 | Why not use M3's exact recipe with a frozen encoder, and compare against SSA adapters on the encoder? | New **E1.6**: M3's exact recipe (frozen CLIP, all scales per sample) against M3 + SSA, the nested vision LoRA in which smaller budgets get larger ranks. Run on 0.6B. The better one becomes the token axis of the joint model. Prior: at TinyLlama scale, SSA gave +1.7 to +3.1 TextVQA and +0.8 to +1.4 GQA at every budget (Collaborative VLM run 2 vs run 3, one seed, see the eval caveat in §4). SSA has an unmerged-LoRA runtime cost on the encoder, measured at the 0.6B gate. |
| 7 | 12 | Check whether HydraLLM's sampling and KD recipe beats ours; run all these ablations on the 0.6B pilot | **E2.5** becomes a three-way comparison on 0.6B: Nemotron Elastic schedule, HydraLLM (one width per step, CE + KD at T = 2), and our sandwich. **E2.6** (teacher choice) also runs on 0.6B. |
| 8 | 12 | "Narrowing during decode is free; widening needs re-prefill" is the biggest reason for decode-only elasticity | This becomes the main motivation in the introduction and in the method section. Narrowing mid-request keeps the cache valid; widening does not. So a controller can always step down within a request when the budget tightens, at zero cost, and that holds only for decode-side width. |

## 2. Training recipe, revised (comments 2 and 7)

**Main recipe: Nemotron Elastic, adapted to two axes.** These are the details from the paper's HTML version.

- **Frozen teacher.** The full-capacity reference VLM at (576 tokens, w = 1) is frozen. The loss is forward KL on the logits for the answer tokens. Nemotron uses KD alone with a frozen teacher, and gives no temperature. We start at T = 2 (HydraLLM's value) and keep a small CE term only if the 0.6B pilot shows it helps.
- **Two-stage budget schedule.**
  - Stage A samples operating points uniformly.
  - Stage B samples non-uniformly, favouring the full model. Nemotron uses p = 0.5 / 0.3 / 0.2 for its three budgets. We put 0.5 on the full point and split the rest across the grid.
  - Each sample in a batch gets its own point, so a batch covers several points. That replaces the "4 forwards per step" sandwich.
- **Importance ordering is activation-based** and forward-only, over a calibration set:
  - FFN neurons: summed absolute activation of the first projection;
  - attention heads: aggregated query-projection activations, ranked per GQA group;
  - calibration: 1,024 samples in the paper; we use multimodal samples from LLaVA-665K.
  - HydraLLM's `cett_normalized` metric is the ablation.
- **Not adopted:** Nemotron's learned router (Gumbel-softmax architecture search). Our grid is fixed by design, so it is not needed. Mentioned as related work.

**Ablations on Qwen3-0.6B:**

| Exp. | Comparison |
| --- | --- |
| E2.5 | Nemotron schedule vs HydraLLM (one width per step, CE + KD, T = 2) vs our sandwich |
| E2.6 | Frozen self-teacher vs no KD vs HydraLLM's external larger teacher (Qwen3-4B text) |
| E2.7 | Activation importance vs HydraLLM `cett_normalized` vs original order |
| E1.6 | M3 exact recipe (frozen encoder) vs M3 + SSA |
| E2.11 | Uniform narrow (narrow prefill, narrow KV) vs prefill-wide/decode-narrow, per comment 4; **restated 10 December** as a matched-TTFT comparison against a smaller N at full prefill width ([revision](plan_revision_2026-12-10.md) §3) |

## 3. Backbones (comment 1)

| Backbone | Role | Width slicing | Notes from the config, to be confirmed by job 28652 |
| --- | --- | --- | --- |
| Qwen3-1.7B | Main | 16 q-heads / 8 KV heads in GQA groups, FFN 6144 | 28 layers, hidden 2048, vocab 152k: needs an A40 for training |
| Qwen3-0.6B | Pilot, all ablations | 16 / 8, FFN 3072 | 28 layers, hidden 1024 |
| Gemma 3 1B | Second backbone, width axis, comparable to HydraLLM | 4 q-heads / **1 KV head**, FFN 6912 | 262k vocab (LM head is a large fixed cost); gated on HF |

Gemma 3 comes in once the Qwen3-0.6B pilot works: the same recipe, at 0.6B-pilot scale, reported as a secondary table. Its single KV head is itself a finding for the paper: on GQA-1 models, width saves compute but no KV memory.

## 4. What FlexLLaVA / Collaborative VLM gives us (comment 3)

**Reusable as is**

| Asset | Where | Use here |
| --- | --- | --- |
| LCS-558K and LLaVA-665K with all images | DAS-6 `/var/scratch/skalra/flexllava/data/{LLaVA-Pretrain,LLaVA-Finetune}` | Stage 0 to 3 training data; no download needed |
| HF cache (CLIP-L/336, SigLIP-so400m, Qwen2.5, TinyLlama, etc.) | DAS-6 `/var/scratch/skalra/.cache/huggingface` | Same `HF_HOME` |
| Eval harness (lmms-eval with LLaVA and elastic wrappers, per-budget scripts) | DAS-6 `~/FlexLLaVA` | Short-answer benchmarks; long-answer tasks need adding |
| Same-harness M3 numbers at TinyLlama scale (M3 ladder 256/144/64/16, dense 576) | DAS-6 checkpoints `baseline-tinyllama-ladder-finetune`, `baseline-tinyllama-576tok-finetune` | **Replaces the plan's M3-7B harness check** (saves about 6 A40-hours): the G0 harness criterion becomes "reproduce our own M3 ladder numbers after the eval fix" |
| M3 recipe and M3 + SSA code (`project_before_pool`, nested vision LoRA, ladder loss) | `~/FlexLLaVA/llava/model/elastic/`, `finetune_baseline_slm.sh` | Port to Qwen3 for E1.6 |
| Orin Nano measurements (NestVLM slides, Table V) | Collaborative VLM / Jetson harness | See below |
| m3-pool-lora / m3-pool-nolora checkpoints (TinyLlama) | SURFdrive (moved off hipster scratch on 14 Nov) | Only if a TinyLlama-scale ablation is wanted; not needed now |

**Not reusable.** No FlexLLaVA checkpoint carries over to Qwen3 weights. TinyLlama and Qwen3-1.7B share the hidden size 2048, but the embedding spaces differ, so the projectors do not transfer. The Qwen2.5 runs were cancelled.

**Findings that change the plan**

1. **The token axis is settled** (comments 5 and 6): M3 pooling, project then pool, with SSA as the candidate improvement. At about 1.2M samples, learned queries add nothing: TextVQA stays flat from 256 to 64 tokens and the effective rank is 13.9%.
2. **Eval hazard: batched, right-padded generation scores padded documents at about 0%.**
   - Effect: SQA and MME-P comparisons across eval batch sizes are invalid. TextVQA, GQA and POPE move by under 0.5 points.
   - This came from logs on 6 November but was never confirmed, and it would also hit every long-answer benchmark here.
   - **Confirmation is running now** (jobs 28655 / 28656).
   - Until a fix is validated, every eval in this project runs at batch 1 or left-padded.
3. **From the Orin measurements (slides 9, 11 and 17):**
   - The CLIP tower takes about 185 ms at every budget, 68% of prefill at low N. For short answers the encoder dominates TTFT, so the encoder-swap rule in G0 needs care. For long answers decode dominates: 64 tokens at 12.9 tok/s is about 5 s against 0.19 s for the encoder.
   - **Decode is flat at 12 to 13 tok/s across all three backbones** (1.1B to 1.7B). That is about 77 ms per token for a model whose fp16 weights (about 2.2 GB for TinyLlama) stream in 22 to 32 ms (at 102 GB/s in the Super mode, or 68 GB/s at the 15 W setting), so the current Orin runtime is overhead-bound, not bandwidth-bound.
   - In that runtime, width slicing would show almost no decode speed-up. CUDA-graph decode is a precondition for the width claim, not an option, and the microbenchmark measures eager and graph decode separately for exactly this reason.
4. **SSA costs time on the encoder when unmerged:** 334 ms against 246 ms for MobileVLM at 144 tokens. E1.6 must report the merged-LoRA latency next to its accuracy.
5. **16 tokens cost the same as 64 on the Orin.** Our 9-token point (3 x 3) is likely to have the same problem, so the G1 rule for dropping it stands. **Settled 10 December:** N = 9 is dropped on Orin measurements, see [plan_revision_2026-12-10.md](plan_revision_2026-12-10.md).

## 5. Stage 0 as started on 8 December

The Jetson (192.168.0.101) cannot be reached from this machine, so the systems criterion runs first on A10 and A40 as proxies, with the same script, and on the Orin once it is reachable.

| Task | Job(s) | Status |
| --- | --- | --- |
| New env `delvlm` (torch 2.8.0 + cu126, transformers 4.57, DeepSpeed, PEFT); download Qwen3-0.6B / 1.7B, Gemma 3 1B / 270M; record their configs | 28652 (fatq, node201) | Submitted |
| Width microbenchmark, random weights: prefill and decode ms per token (eager and CUDA graph) at w in {0.25, 0.5, 0.75, 1}, N in {9, 36, 144, 576}; LM-head share; CLIP-L/336 encoder time | 28653 (A10, node207), 28654 (A40, node206), after 28652 | Submitted |
| Eval padding check: M3 ladder TinyLlama at 256 tokens, SQA + MME, batch 1 vs batch 8 | 28655 (bs 1), 28656 (bs 8), node207 | Submitted |
| Port the LLaVA training path to Qwen3 on transformers 4.57, then 0.6B projector alignment on LCS-558K | Next | Code not written yet |
| Orin microbenchmark | Needs the board | **Done 10 December** (G0 PASS, then Stage 4 without checkpoints; see [plan_revision_2026-12-10.md](plan_revision_2026-12-10.md)) |

Everything is logged in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## 6. Training code for Qwen3: what comes from where (decided 8 December)

**Rule (your instruction).** The default is the original plan plus the HydraLLM / Nemotron Elastic recipe. A FlexLLaVA choice is adopted only where FlexLLaVA results show it is better, or where the two recipes are silent. Code lives in `delvlm/` (new, transformers 4.57). It is not a port of the FlexLLaVA `llava` package, which pins transformers 4.44 and carries a 2023 LLaVA trainer.

| Component | Adopted | Evidence and reason | Rejected alternative |
| --- | --- | --- | --- |
| Data format and images | LLaVA JSON (558K, 665K) already on DAS-6 | Infrastructure; no recipe claim. HydraLLM's unified trainer expects its own parquet format, so it would need a conversion of 1.2M samples | HydraLLM parquet |
| Stage 1 alignment | LLaVA-1.5: projector only, 576 tokens, LR 1e-3, batch 256 | Original plan. FlexLLaVA: M3's 576-token Stage 1 gave the best ladder, and run 3 (256-token Stage 1) is GQA 0.5 to 1.4 lower, though this is not isolated. HydraLLM's `align_projection` (LR 2e-4, KD from a 4B teacher) has no evidence for our setting | HydraLLM alignment; FlexLLaVA's 256-token elastic Stage 1 |
| Reference SFT | LLaVA-1.5: LR 2e-5, batch 128, 1 epoch, full LLM | Original plan. HydraLLM uses the same LLM LR (2e-5). FlexLLaVA: 2e-5 beat 1e-5 (run 1 vs parcel-exact: GQA +1.6 to 2.1, confounded with sampling) | FlexLLaVA's PARCEL LR 1e-5 |
| Visual-token axis | M3 pooling, project then pool; M3's all-scales loss as the token-only model | **FlexLLaVA evidence, adopted.** Pooling beat every learned-query connector; project-then-pool beat pool-then-project by 2.6 to 7 TextVQA. HydraLLM and Nemotron have no token axis | PARCEL, NTR, learned queries |
| SSA (nested vision LoRA) | Ablation E1.6, not default | FlexLLaVA: +1.7 to +3.1 TextVQA, but one seed, an unconfirmed eval artefact, and an unmerged-LoRA latency cost on the Orin | Default-on |
| Width-training schedule | Nemotron: uniform, then 0.5 on the full point | Your comment. Note: FlexLLaVA's "256 + 1 random" regime (0.5 of the loss on the top level) is the same shape as Nemotron Stage B, and it reproduced M3 on TextVQA. That is consistent, but it is not evidence for one over the other | Sandwich (ablation); HydraLLM one-width (ablation) |
| KD | Frozen full reference as teacher, forward KL on answer tokens, T = 2 (HydraLLM's `compute_kd_loss`) | Nemotron and HydraLLM. FlexLLaVA's KD (0.1 x KL from the 256 level) has no clean ablation, and its best runs (2 and 3) used CE only | FlexLLaVA level-KD |
| Importance order | Nemotron activation-based; HydraLLM `cett_normalized` as ablation; HydraLLM's permutation utilities | Your comment | none |
| Width mechanics | Heads in whole GQA groups plus FFN units, residual full; per-token masks with an exactness test | Original plan (HydraLLM also slices the residual: E2.4 ablation). For single-KV Gemma 3, query heads are sliced directly | HydraLLM residual slicing as default |
| Eval batching | Batch 1 or left-padded generation | FlexLLaVA padding finding (being confirmed, jobs 28655/28656) | FlexLLaVA batched right-padded eval |
| Training extras | none by default (no EMA, no z-loss) | HydraLLM's EMA and z-loss are untested in our setting, so they wait for a reason | |

**Status.**
- Written: `delvlm/elastic.py` (per-token width masks, sliced copy, KV slicing), `delvlm/model.py` (CLIP-L/336 + MLP projector + M3 pooling + Qwen3), `delvlm/data.py` (LLaVA JSON, Qwen3 non-thinking template, loss on answers only) and `delvlm/train.py` (align / SFT / M3 ladder).
- Tests: `tests/test_width_equivalence.py` checks the masked training pass against sliced prefill-plus-decode, for Qwen3-like and single-KV configs.
- The smoke run is job 28660. The width-elastic trainer (Nemotron schedule plus KD) comes after the reference has started.
