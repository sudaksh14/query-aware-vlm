# Experiment log: doubly elastic VLM

Every submission, with its job IDs, node and where the output lands.

**DAS-6 project root:** `~/QueryAwareVLM`. It holds code copied from this repo (`experiments/`). These folders are symlinks to `/var/scratch/skalra/qavlm/`:
- `jobs/`
- `results/`
- `checkpoints/`
- `eval_logs/`

**Env:** `delvlm` at `/var/scratch/skalra/envs/delvlm` (torch 2.8.0+cu126, so module `cuda12.6/toolkit/12.6`). FlexLLaVA evals still use `matryoshka-mm`.

## 2026-12-08: Stage 0 started

| Job | What | Node | Output | Result |
| --- | --- | --- | --- | --- |
| 28652 | Create env `delvlm`; download Qwen3-0.6B, Qwen3-1.7B, gemma-3-1b-it, gemma-3-270m; print configs | fatq node201 | `jobs/setup_env_28652.out`; `experiments/stage0/backbone_configs.txt` and `delvlm_freeze.txt` | **Done.** torch 2.8.0+cu126, transformers 4.57.6, deepspeed 0.16.9, peft 0.22.0; flash-attn not installed (no PyPI wheel), so SDPA. Qwen3 configs confirmed: 0.6B is hidden 1024, 28 layers, 16 q / 8 KV heads, head_dim 128, FFN 3072; 1.7B is hidden 2048, FFN 6144, same heads. Both have vocab 151,936 and **tied embeddings**. **Gemma 3 1B and 270M failed: gated, and DAS-6 has no HF token**, so the microbenchmarks skip Gemma |
| 28653 | Width microbenchmark (random weights): prefill, decode eager and CUDA graph, LM head, CLIP encoder | node207 A10, after 28652 | `results/stage0/microbench_A10_28653.jsonl`, `jobs/microbench_28653.out` | running |
| 28654 | Same on A40 | node206 A40, after 28652 | `results/stage0/microbench_A40_28654.jsonl` | running |
| 28655 | Padding check: M3 ladder TinyLlama, 256 tokens, SQA + MME, **batch 1** (FlexLLaVA `eval_lmms_ladder_m3.sh`, unchanged) | node207 A10 | `eval_logs/padding_check_bs1/baseline-tinyllama-ladder-finetune/256tok`, `jobs/padcheck_bs1_28655.out` | running |
| 28656 | Same at **batch 8** | node207 A10 | `eval_logs/padding_check_bs8/...`, `jobs/padcheck_bs8_28656.out` | pending |

| 28657 | Download Gemma 3 1B-it and 270M (HF token added by the user) | fatq node201 | `jobs/download_gemma_28657.out` | **Done.** Gemma 3 1B: hidden 1152, 26 layers, 4 q / **1 KV** head, head_dim 256, FFN 6912, vocab 262,144, tied embeddings, sliding window 512. 270M: hidden 640, 18 layers, 4 / 1 heads, FFN 2048 |
| 28658 | Width microbenchmark, Gemma 3 1B and 270M | node207 A10, after 28657 | `results/stage0/microbench_A10-gemma_28658.jsonl` | pending |
| 28659 | Same on A40 | node206 A40, after 28657 | `results/stage0/microbench_A40-gemma_28659.jsonl` | pending |

**Reading the padding check.**
- If the documents that are padded at batch 8 score about 0% there and normally at batch 1, the artefact is confirmed. Then every eval runs at batch 1 or with left padding until the fix is validated.
- Reference: M3 ladder SQA at 256 tokens is 56.8 at batch 2 (Collaborative VLM, `brainstorm.md` §19).

## 2026-12-08 (later): padding check, Qwen3 training code, 0.6B chain

**Padding check, batch 1 (28655).**
- M3 ladder TinyLlama at 256 tokens: **SQA 60.5** (56.8 at batch 2 earlier), MME-P 1251.2 (1252 at batch 2), MME-C 239.6.
- The 6 Nov memo predicted 60.2 from unpadded documents only, so the artefact is supported. The batch-8 job (28656) completes the comparison.
- Outputs: `eval_logs/padding_check_bs1/...`.

**Training code `delvlm/` (transformers 4.57, new).** Design and sources are in `plan_revision_2026-12-08.md` §6.

| Job | What | Node | Output | Result |
| --- | --- | --- | --- | --- |
| 28660 | Smoke 1: unit tests, tokenisation, 20 align + 10 M3-SFT steps, 2 x A10 DDP | node208 | `jobs/delvlm_smoke_28660.out` | 10/10 tests pass (masked width pass = sliced prefill + decode, for 16/8- and 4/1-head configs). Tokenisation correct. **Align OOM**: full 152k-vocab logits over every position. Fixed by applying the LM head only at labelled positions |
| 28661 | Smoke 2 after the fix | node208 | `jobs/delvlm_smoke_28661.out` | **SMOKE OK.** Align: 1.92 s/step at 32 samples on 2 x A10. M3 SFT: 7.2 s/step at 16 samples, slow because CLIP ran once per scale. Fixed: one encoder pass, pooled to all scales |
| 28662 | **Qwen3-0.6B projector alignment**, LCS-558K, 576 tokens, LR 1e-3, global batch 256 (32 x 2 GPUs x accum 4) | node205 2 x A40 | — | **Cancelled after 3 min**: logged loss 40.5 at step 10. Trainer skipped the division by gradient accumulation, because our forward takes `**kwargs`, so loss and gradients were 4x. Fixed (`model_accepts_loss_kwargs = False`) |
| 28663 | **Dense reference SFT** (576 tokens), LLaVA-665K, LR 2e-5, batch 128; the frozen teacher of later stages | node205 | — | cancelled with 28662 |
| 28664 | **M3 token-only SFT**, all of 576/144/36/9 on every sample (M3 exact recipe, frozen CLIP) | node205 | — | cancelled with 28662 |
| 28665 | Smoke 3: the single-encoder-pass M3 path | node208 | `jobs/delvlm_smoke_28665.out` | SMOKE OK (10/10 tests; M3 SFT 7.0 s/step on A10) |
| 28666 | **Qwen3-0.6B alignment** (resubmitted, same settings) | node205 2 x A40 | `checkpoints/q06-align`, `jobs/delvlm_align_q06_28666.out` | running, 11.8 s/step (about 7 h for 2181 steps). Loss 5.73 / 4.92 / 4.74 at steps 20 / 30 / 40 |
| 28667 | Dense reference SFT (576 tokens) | node205, after 28666 | `checkpoints/q06-sft-dense576` | queued |
| 28668 | M3 token-only SFT (576/144/36/9, all scales per sample) | node205, after 28667 | `checkpoints/q06-sft-m3` | queued |

Checkpoints hold `projector.bin`, `llm/` (HF format, SFT only), `delvlm_config.json` and the tokenizer. Only the final model is kept (no optimizer state), so a crashed SFT restarts from the alignment checkpoint.

## 2026-12-08: FlexLLaVA checkpoint clean-up on DAS-6 (user request: delete what is already on SURFdrive)

Script: `experiments/housekeeping/verify_delete_flexllava_ckpts.sh`.
- It checks every file outside `checkpoint-N/` against the SURFdrive share by WebDAV size, using the same share and layout as `FlexLLaVA/scripts/upload_surfdrive.sh`.
- It deletes a folder only if nothing is missing.
- Jobs: verify-only 28669, then delete 28671 (it re-verifies before deleting). Logs: `/var/scratch/skalra/qavlm/jobs/flex_ckpt_cleanup_*.out`.

**Deleted (all files verified on SURFdrive), about 54 GB.**
- **Folders:**
  - `baseline-tinyllama-576tok-finetune`;
  - `elastic-{pretrain,finetune}-tinyllama-v8-parcel`;
  - `elastic-{pretrain,finetune}-tinyllama-v8-siglip-so400m-parcel`;
  - `elastic-{pretrain,finetune}-tinyllama-v8-siglip-so400m-adaptive-parcel`;
  - `m3-baseline-pretrain-576tok`;
  - `mqt-baseline-pretrain-256tok`.
- **Optimizer states:** 19 GB of `checkpoint-N/` optimizer states of the 576-token dense run went with it. These were never uploaded (same as the 14 Nov hipster migration), so that run can no longer be resumed.

**Kept: not on SURFdrive under their own name, so not synced.**
- **Folders:**
  - `baseline-tinyllama-ladder-finetune` (the M3 ladder, also used by padding check 28656);
  - `mqt-finetune-tinyllama-4tok`, `mqt-finetune-tinyllama-ladder`;
  - `elastic-{pretrain,finetune}-tinyllama-parcel-exact-{lora,nolora}`;
  - `elastic-finetune-tinyllama-parcel-exact-m3recipe`.
- **About 99 GB in total.** The share has `baseline-tinyllama-m3-finetune` and `baseline-tinyllama-mqt-finetune`, which may be older copies, but equal sizes cannot prove identity: all TinyLlama checkpoints have the same size.
- **Hipster:** `/scratch/skalra/flexllava_saves/checkpoints` is already empty (migrated 14 Nov).

## 2026-12-08: width microbenchmark v1 (28653 A10, 28654 A40), partial; local copy in `results/stage0/`

The runs picked up Gemma 3 1B as well (downloaded mid-run, and in the default model list), so the separate Gemma jobs 28658/28659 were cancelled.

Random weights, fp16, batch 1, prompt 48 tokens + N visual tokens. Values in ms; decode in ms per token.

| A40 | w | decode, eager | decode, graph (`generate`) | prefill, eager (N=576) | decode weights GB |
| --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B, N=576 | 1.0 / 0.75 / 0.5 / 0.25 | 31.7 / 31.8 / 31.6 / 31.3 | 11.6 / 10.3 / 9.0 / 7.3 | 35.8 / 34.1 / 33.1 / 32.9 | 3.44 / 2.74 / 2.03 / 1.33 |
| Qwen3-0.6B, N=576 | same | 32.0 / 30.8 / 30.2 / 30.2 | 7.5 / 6.9 / 6.2 / 5.6 | about 32 to 33 | 1.19 / 0.97 / 0.75 / 0.53 |
| Gemma 3 1B, N=576 | 1.0 / 0.75 / 0.5 / 0.25 | about 42 to 44 | – / 10.6 / 10.1 / 9.0 | about 41 to 43 | 2.00 / 1.66 / 1.32 / 0.98 |

CLIP-L/336: 17.7 ms eager and 6.8 ms graph on the A40; 17.9 / 11.8 ms on the A10. LM head: 1.1 ms (1.7B) and 0.57 ms (0.6B) per token.

**Reading**
1. **Eager decode is flat at about 30 ms per token for every model and width.** It is launch-bound, which matches the flat 12 to 13 tok/s on the Orin. Width elasticity is worthless without CUDA graphs.
2. **With graph decode through `generate()`, 1.7B at w = 0.5 is 0.78x of full (A40) and 0.75x (A10), so G0 (≤ 0.70) is not met** in this harness. The weights shrink to 0.59x. A fixed cost of about 4 to 5 ms per token remains: 0.6B at w = 0.25 needs 5 ms although its 0.53 GB stream in under 1 ms. That cost is the HF `generate` loop, not the model.
3. **Eager prefill is flat (32 to 36 ms) across N and w.** It is also overhead-bound at batch 1 on these GPUs, so token savings in prefill need graphs too.
4. **Gemma 3 1B** gains least from width (decode weights 0.98 GB at w = 0.25), because its 262k-vocabulary LM head and embedding are a large fixed share.

**Follow-up:** v2 (`width_microbench_v2.py`) times one raw CUDA-graph replay per decode step and per prefill, which is what the planned runtime does. Jobs 28673 (A10) and 28674 (A40) run after v1.

## 2026-12-08 (evening): width-elastic stage code and smoke tests

New code:
- `delvlm/train_elastic.py`: Nemotron schedule plus frozen-teacher KD (default); `--sampler hydra` or `sandwich` for E2.5.
- `delvlm/reorder.py`: activation importance and function-preserving permutation.
- `model.py` phase widths: the prompt at w_p, the final answer at w_d.
- `tests/test_reorder.py`.

| Job | What | Result |
| --- | --- | --- |
| 28672 | Elastic smoke 1 (node208, 2 x A10) | 12/12 tests pass; reorder OK. **Nemotron failed: CheckpointError**. Width masks were cleared after the forward, so gradient-checkpoint recomputation ran unmasked. Fixed: widths persist until the next forward. The sandwich sampler now runs as ONE forward over the batch repeated 4x (per-sample points), not 4 forwards before one backward |
| 28675 | Elastic smoke 2 | Nemotron and HydraLLM OK. **Sandwich OOM in KD**: fp32 softmax over 152k vocab x thousands of answer tokens. Fixed: KD chunked (512 rows) and checkpointed |
| 28676 | Elastic smoke 3 | **SMOKE ELASTIC OK.** All three samplers: 4.3 / 4.3 / 1.6 samples/s on 2 x A10 (Nemotron / HydraLLM / sandwich) |

**Alignment 28666 at step 470 of 2181:** loss 3.32, about 12.9 s/step, about 6 h left.

## 2026-12-08 (evening): pruning, the pilot chain, and microbenchmark v2 (A40)

**FlexLLaVA checkpoints pruned (job 28677, user request).**
- Uploaded the three final PARCEL finetunes `elastic-finetune-tinyllama-parcel-exact-{lora,nolora,m3recipe}`. 10/10 files each were verified on SURFdrive, then the local copies were deleted.
- Deleted without upload, as asked: `mqt-finetune-tinyllama-{4tok,ladder}` and `elastic-pretrain-tinyllama-parcel-exact-{lora,nolora}`.
- **Only `baseline-tinyllama-ladder-finetune` (the M3 ladder, 2.7 GB) remains**. It is kept for padding check 28656 and for re-scoring the harness after the eval fix.

**0.6B chain resubmitted.** The SFTs now run in parallel after alignment; the pilot follows. 28667 and 28668 were cancelled.

| Job | Run | Node | Depends on |
| --- | --- | --- | --- |
| 28666 | alignment (running) | node205 2 x A40 | none |
| 28678 | dense 576 SFT `q06-sft-dense576` (teacher) | node206 1 x A40 | 28666 |
| 28679 | M3 all-scales SFT `q06-sft-m3` | node205 2 x A40 | 28666 |
| 28680 | importance reorder, 1024 calibration samples, `q06-sft-m3-reord` | node207 A10 | 28679 |
| 28681 | elastic, **Nemotron** (main pilot), 0.5 epoch | node205 | 28680 + 28678 |
| 28682 | elastic, **HydraLLM sampler** (E2.5) | node206 | 28680 + 28678 |
| 28683 | elastic, **sandwich** (E2.5) | node205 | 28681 |
| 28684 | elastic, Nemotron **without reordering** (E2.7) | node206 | 28682 |

**Microbenchmark v2, A40 (28674): one raw CUDA-graph replay per decode step and per prefill.** Values are ms at N = 576; the ratio is against w = 1.

| Model | Width | Decode | Ratio | Prefill (graph) | Decode weights GB |
| --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B | 1.0 | 10.74 | 1.00 | 35.3 | 3.44 |
| | 0.75 | 9.40 | 0.88 | 29.9 | 2.74 |
| | 0.5 | 8.02 | **0.75** | 20.8 | 2.03 |
| | 0.25 | 6.22 | 0.58 | 15.3 | 1.33 |
| Qwen3-0.6B | 1.0 / 0.5 / 0.25 | 6.69 / 5.38 / 4.76 | 1 / 0.80 / 0.71 | 17.8 / 11.5 / 8.7 | 1.19 / 0.75 / 0.53 |

- **Removing `generate()` cut about 1 ms per token** (1.7B full: 11.6 to 10.7 ms), but the width ratio barely moved (0.78 to 0.75).
- **The floor is kernel latency, not bandwidth.** Qwen3-0.6B at w = 0.25 still takes 4.0 ms per token for 0.53 GB, which streams in 0.8 ms at 696 GB/s. About 28 layers x ~20 kernels at a few µs each costs about 3 ms per token whatever the width. On a 700 GB/s GPU this fixed part is a large share, so **the A40 (and A10) is the wrong device for G0**.
- **Expected on the Orin (102 GB/s):** the 1.7B weights alone take about 34 ms at full width and 20 ms at w = 0.5. With a fixed few ms, w = 0.5 should land near 0.6 to 0.65x, inside G0. This needs the board.
- **Graph prefill now scales with tokens and width:** 1.7B gives 35 ms at 576 tokens and 13 ms at 36 tokens at full width, and 21 ms at 576 tokens and w = 0.5.
- **Gemma 3 1B failed CUDA-graph capture** ("operation failed due to a previous error", then RNG offset errors). The compiled fallback reads 15 ms per token, which is not trustworthy. To fix in v3 (probably the sliding-window mask, or a failed capture poisoning later ones), with one process per model.

## 2026-12-09: provisional G0 (decode) from existing Orin data; no new runs

The Jetson is unavailable until about 2026-12-10, so G0 was estimated from MedNest (FlexSLM) measurements on the same board. Source: `../jetson_logs_mednest/` (`shape_1p7b.out`, 19 Nov; `mednest-results/shape_only_1p7b_run4/`, 30 Nov; `shape_full.out`, a 0.6B-sized nest). Setup: Orin Nano Super, JetPack 6.2.1, torch 2.8, **15W mode**, bf16, batch 1, CUDA-graph decode through `FlexSLM/jetson/mednest_jetson/decode.py`, random weights, 210 text prompts.

- **The two 1.7B runs agree within about 1 ms/token.** Full width: 77.0 ms/token, 3.44 GB.
- **Decode is linear in the bytes streamed.** 1.7B: 18.8 ms/GB (53 GB/s effective) plus 13.3 ms fixed, r = 0.999. 0.6B nest: 22.2 ms/GB plus 13.0 ms fixed.
- **Mapping to our widths.** MedNest also narrows the hidden size; we keep it. Our widths were therefore mapped by weight bytes (from microbenchmark v2) and interpolated.

| Backbone | w = 1 | 0.75 | 0.5 | 0.25 |
| --- | --- | --- | --- | --- |
| Qwen3-1.7B, ms/token (ratio) | 77.0 (1.00) | 64.9 (0.84) | 51.4 (**0.67**) | 39.1 (0.51) |
| Qwen3-0.6B, ms/token (ratio) | 38.7 (1.00) | 34.8 (0.90) | 29.7 (0.77) | 24.9 (0.64) |

**Reading**
- **Decode G0 (w = 0.5 at ≤ 0.70x) passes provisionally for 1.7B, with a thin margin.** The 13 ms fixed floor (about 28 layers of kernel launches; about 4 ms on the A40) is why the A40 read 0.75.
- **The 0.6B pilot misses** (0.77), so G0 is judged on 1.7B only.

**Still needs the board**
- Our own kernel shapes (hidden 2048 kept, heads and FFN sliced).
- MAXN_SUPER mode (102 GB/s): the bandwidth term shrinks by about a third, so the ratio may rise.
- CLIP and prefill at N visual tokens; energy.
- Memory: the 1.7B HF dense load failed with "DOES NOT FIT" in `shape_1p7b_hf.out`, so 1.7B + CLIP-L + KV must be checked on 8 GB.

The MedNest `GraphDecoder` and `bench_widths.py` power and energy harness can be reused as the Orin runtime.

## 2026-12-09: eval wrapper, Gemma graph fix, SSA (E1.6) code

**Eval wrapper.** New files:
- `delvlm/delvlm/generate.py`: greedy, left-padded generation at budget N, with widths following the training phase rule (prompt at w_p, generated tokens at w_d; widening rejected).
- `delvlm/delvlm/eval_lmms.py`: registers lmms-eval model `delvlm`, unmodified FlexLLaVA lmms-eval 0.1.2. Prompt and image preprocessing are the training ones.
- `scripts/eval_das6.sh CKPT N W_P W_D`, with env vars `BS`, `TASKS`, `EVAL_LIMIT`. Outputs go to `eval_logs/<ckpt>/N<N>_wp<W_P>_wd<W_D>_bs<BS>/`.
- `efficiency_summary` adds mean prompt length, mean and max answer length, and wall time to `results.json`.
- Env `/var/scratch/skalra/envs/delvlm-eval`: a clone of delvlm plus lmms-eval, with datasets 2.16.1 / numpy 1.26 / pandas 2.3 / pyarrow 24 / fsspec 2023.10 (the matryoshka-mm pins that built the HF dataset cache).
- Tests `tests/test_generate.py`: left-padded batch == batch 1; cached phase-width decoding == an uncached reference; stop tokens; widening rejected.

**Gemma graph fix (microbenchmark v3, `experiments/stage0/width_microbench_v3.py`).**
- One subprocess per (model, width).
- A sync-debug probe before capture.
- No compiled fallback.
- **Cause found (28687):** Gemma 3 decode synchronises with the host inside the sliding-window static-cache layer (`cache_utils.py:419 update`), so it cannot be captured. The v2 "compiled_step" 15 ms/token was not a graph number.
- **Fallback:** every layer at full attention (window 512; contexts 57 to 624), an upper bound tight to under 1%.

**SSA (E1.6).** `delvlm/delvlm/ssa.py` ports FlexLLaVA's nested vision LoRA:
- ranks 8/16/32/64 for 576/144/36/9 (smaller budget, larger rank);
- q/k/v/out_proj/fc1/fc2 in every CLIP layer;
- alpha 1, B = 0 at init.

Changes from FlexLLaVA and wiring:
- **Change:** fp32 factors (pure-bf16 training would round 2e-5 updates away).
- **One encoder pass per budget with SSA.** Without SSA, behaviour is unchanged.
- **CLIP gradient checkpointing** when SSA is on.
- **Saved** in `ssa.bin`.
- **Launch:** `train.py --ssa [--ssa_ranks] [--ssa_alpha]`, i.e. `EXTRA="--ssa" sbatch ... train_das6.sh sft Qwen/Qwen3-0.6B q06-sft-m3ssa q06-align 576,144,36,9 all`.
- **Elastic stage:** an SSA init keeps training its LoRA there.
- **Tests:** `tests/test_ssa.py` checks identity at init, prefix nesting, per-sample budgets == levels path, gradients only in the used rank, and the save/load round trip.

| Job | What | Node | Result |
| --- | --- | --- | --- |
| 28685 | build delvlm-eval + CPU tests | node201 | |
| 28686 | eval smoke: q06-align, 100 samples/task (MME, POPE, SQA-img, TextVQA), N=144, bs 1 vs left-padded bs 8, and w_d=0.5 | node207, after 28685 | |
| 28687 | Gemma v3, first try | node207 | native capture fails as above; the all-full retry failed on `sliding_window=None` (fixed: only layer types change) |
| 28688 | Gemma v3 rerun | node207 | |
| 28689 | staged test of the SSA code (`~/QueryAwareVLM_staging`), before it replaces the live tree that queued jobs 28680-28684 import | node201, after 28685 | |

## 2026-12-09 (evening): E1.6 cost study, padding check in fp32, SSA fixes; E1.6 queued ahead of the elastic jobs

**Padding check, fp32 (28692).** q06-align, 100 docs per task, N = 144.
- Batch 1 vs left-padded batch 8 differ on **1/400 answers in fp32**, against 20/400 in bf16 (smoke 28686).
- So the bf16 gap is near-ties. The wrapper's padding is correct.
- Eval policy: report bs 1 numbers, or bs 8 runs in which ~5% of free-form answers can flip.

**SSA cost study (A10, CLIP-L/336; `results/stage0/ssa_overhead_A10_28696.jsonl`).**

| Inference, batch 1, fp16 | Eager | CUDA graph |
| --- | --- | --- |
| Frozen CLIP (M3) = merged SSA (same kernels) | 12.2 ms | 11.9 ms |
| Unmerged SSA, rank 8 to 64 (NestVLM's deployment) | 25.4 to 26.0 ms (about 2.1x) | 15.9 to 17.3 ms (+34 to 45%) |

- The unmerged cost is rank-independent: kernel launches. Orin (NestVLM): TTFT 334 vs 246 ms.
- **Numerics, error against an fp32 reference:**
  - unmerged fp16: 0.70 to 0.92%;
  - merged fp16 (one rounding): 0.57 to 0.83%.
  So merging adds no error beyond ordinary fp16 noise. The accuracy check is still to come: E1.6 is scored merged and unmerged.
- **Budget switch on a merged tower:**
  - re-merge from a base copy (`SSA.set_merged`): 24 to 29 ms per switch, +0.61 GB, no drift;
  - in place: 19 ms, but drifts 2.2% after 200 switches;
  - four resident copies: free switches, +1.8 GB.

| Training, encoder only, batch 16, bf16 | ms/sample | Trainable | Peak GB |
| --- | --- | --- | --- |
| M3, frozen CLIP, one shared pass | 9.6 | 0 | 1.9 |
| SSA, one pass per budget, grad into LoRA, checkpointed | 188 | 28.3 M | 5.2 |
| Full CLIP fine-tune, one shared pass, + AdamW | 38.7 | 303.5 M | 3.4 |

- SSA's encoder is about 20x frozen and 5x full fine-tuning. It needs 4 budget-specific passes, each with the unmerged LoRA plus recompute and backward.
- End to end, the encoder is a small share of an SFT step. M3 SFT ran 6.93 s/step on 2 x A10 (16 samples), so SSA should add about 1.4 s/step (+20%). The e2e measurement is job 28698.

**Bugs found and fixed by the cost runs (tests added for each).**
1. **Checkpoint recompute used the last budget's rank** (CheckpointError, 28690). Fixed with `SSA.checkpoint_context` as the checkpoint `context_fn`.
2. **Adapters in CLIP's last layer never get a gradient**, because features come from hidden_states[-2] (DDP unused-parameter error, 28696). SSA is now injected only into the first 23 layers (`n_layers`, stored in the config).
3. **Merged inference mode** added (`SSA.set_merged`; eval `EXTRA_ARGS=ssa_merge=1`). It re-merges from a base copy, with one rounding.

**Decision: SSA stays in the recipe comparison (E1.6).**
- Deployment latency cost of merged SSA: none per image; 24 to 29 ms (A10) per budget switch, plus 0.61 GB.
- Training cost: about +20% wall time (to be confirmed by 28698).

| Job | What | Depends on |
| --- | --- | --- |
| 28697 | staged tests (fatq) | none |
| 28698 | e2e cost: 10 SFT steps M3 vs M3+SSA, 2 x A10 | 28697 |
| 28699 | **E1.6: M3 + SSA SFT `q06-sft-m3ssa`**, node205, `-t 130h`; same data, LR, batch and budgets as 28679 | 28698 |

28699 takes node205 when 28679 finishes, before 28681 (which needs reorder 28680 first).
- To report for E1.6:
  - accuracy, unmerged and merged (bf16 and fp16);
  - the train-time ratio;
  - the Orin switch cost and TTFT, both merged and unmerged.

**Results.**
- **28697:** staged tests pass (rc 0).
- **28698, end to end on 2 x A10, 10 SFT steps from q06-align, global batch 16:**
  - M3: 70.6 s, 598.1 M trainable;
  - M3 + SSA: 91.4 s, 625.3 M trainable.
  - **Training overhead +29%** (start-up included, so the steady state is a little lower).
- Code promoted to the live tree (live == staging).
- 28699 (E1.6) waits for node205 (Resources).

## 2026-12-09 (night): hipster jobs without dependencies; Orin G0 package

**Hipster setup.**
- Code `~/QueryAwareVLM/delvlm`; logs in `~/QueryAwareVLM/jobs` (a real directory).
- Launcher `delvlm/scripts/train_hipster.sh`, same arguments as `train_das6.sh`. Env `my_env` (torch 2.8.0+cu128 -> `cuda/12.9.1`, transformers 4.57.6). HF cache `~/flexllava_saves/cache/huggingface`.
- Each job:
  - fetches missing model snapshots from DAS-6's HF cache;
  - streams its data from DAS-6 into `/local_scratch` (at most 5 SSH streams, retried, removed on exit);
  - runs a 2-step smoke (with save and the DAS-6 copy) before the full run;
  - trains into `/scratch/skalra/qavlm/checkpoints`;
  - copies the final checkpoint (no `checkpoint-N/`) to DAS-6 `/var/scratch/skalra/qavlm/checkpoints`.

**Queue choice.**
- On 2026-12-09, `performance` (2 x RTX 6000 Ada) had a `--test-only` start estimate of 2027-01-04; `capacity` (4 x L4) had 2026-12-12.
- So both jobs use **capacity, 4 x L4, 16 CPUs/GPU, 8 samples/GPU**. train.py keeps the global batch through accumulation (align 256, SFT 128), so they compare with the DAS-6 runs.
- A separate CPU prep job was dropped: its own estimate was 2.5 days. Its checks run at job start instead.

| Hipster job | What | Partition | Output (copied to DAS-6 at the end) |
| --- | --- | --- | --- |
| 413077 | `align_q17`: **Qwen3-1.7B projector alignment** (starts the main backbone's chain; same recipe as q06-align) | capacity 4 x L4, 60 h | `q17-align` |
| 413078 | `sft_q06_m3one`: **E1.2 ablation**, M3 with one random budget per sample (vs all four, 28679), from q06-align | capacity 4 x L4, 60 h | `q06-sft-m3one` |

**Orin G0 package, `experiments/orin/`** (for the board session on 2026-12-10).
- `deploy_orin.sh check|push|run|status|fetch`, run from this box (Git Bash).
- `run_g0_orin.sh` runs on the board in `~/mednest-venv`. Per power mode (MAXN_SUPER, 15W):
  - width_microbench_v3 for 3 backbones x 4 widths x 4 budgets (graph decode and prefill; sliced heads/FFN, hidden kept);
  - ssa_overhead `--infer_only --random_init`: CLIP frozen / SSA unmerged / merged, and the switch cost;
  - `g0_memfit.py`: 1.7B + CLIP + merged SSA + base copy + KV resident. Gives the memory fit, TTFT per budget and decode.
- tegrastats runs alongside, with phase windows, for mean VDD_IN per phase (idle floor subtracted).
- `summarize_g0.py` prints the G0 verdict: Qwen3-1.7B, w = 0.5 against w = 1 at N = 576, must be <= 0.70.
- Random weights from bundled configs (`configs/`), so no download on the board.
- `QUICK=1`: about 15 min, 1.7B only, MAXN_SUPER.
- Dry run on a DAS-6 A10 (`NOPOWER=1`): job 28700.

## 2026-12-09 (late night): E1.6 moved to hipster; M3's published recipe trains CLIP; an unfrozen-CLIP arm

**E1.6 moved.**
- DAS-6 28699 is cancelled.
- Resubmitted as hipster **413083** `sft_q06_m3ssa` (capacity 4 x L4, 4 samples/GPU (SSA encodes once per budget), global batch 128):
  - `train_hipster.sh sft Qwen/Qwen3-0.6B q06-sft-m3ssa q06-align 576,144,36,9 all`, `EXTRA=--ssa`.
  - Output: `q06-sft-m3ssa`, copied to DAS-6 at the end.

**Correction: "M3 exact recipe" in our runs uses a frozen CLIP; M3's published recipe does not.**
- `matryoshka-mm/scripts/v1_5/finetune.sh` passes `--unfreeze_mm_vision_tower True --mm_vision_tower_lr 2e-5` (the same LR as the LLM). It also uses scales `1,9,36,144,576`, and starts from the trained `llava-v1.5-7b`.
- `llava_llama.py` loops over the scales. Each scale's `prepare_inputs_labels_for_multimodal` calls `encode_images`, so the trainable CLIP runs forward and backward once per scale.
- Our 28679 (`q06-sft-m3`) is therefore **M3 with a frozen CLIP**.
- The fair baseline for SSA's training cost is the unfrozen CLIP. In deployment, an unfrozen CLIP is still one shared CLIP: no LoRA, no switching, no base copy.
- FlexLLaVA compared SSA only against a frozen CLIP. E1.6 therefore needs an unfrozen-CLIP arm; otherwise an SSA gain may only be "any CLIP adaptation helps".

**Code.**
- `DelVLM.unfreeze_vision()`: trains the embeddings, pre-LN and the first 23 CLIP layers. The last layer and post-LN feed nothing (features = `hidden_states[-2]`), and DDP would reject them as unused.
- `train.py --unfreeze_vision`: SFT only; exclusive with `--ssa`.
- One shared encoder pass: the budget losses share the features, so the gradient equals M3's per-scale re-encoding, at a quarter of the encoder cost. A test checks this.
- The trained CLIP is saved to `<ckpt>/vision/` and loaded by `from_checkpoint`. The flag `vision_trained` is kept through later stages.
- Vision checkpointing turns on whenever any CLIP weight trains.
- **Fix that also covers SSA:** a text-only micro-batch now keeps the trainable vision weights in the graph (`0 *` their sum). Before, DDP's unused-parameter error could hit SSA too: LLaVA-665K has about 40K ShareGPT text-only samples.
- Tests: `tests/test_unfreeze_vision.py`.
- `ssa_overhead.py` has a new arm `m3_orig`: unfrozen CLIP, one pass per budget, as M3's code runs it. `full_ft` is the same recipe with one shared pass.
- `ssa_cost_das6.sh`: end-to-end arms `m3 m3full m3ssa`.

| DAS-6 job | What |
| --- | --- |
| 28701 | staged test suite (fatq) |
| 28702 | cost study (encoder arms `--train_only` + 10-step e2e for the 3 arms), node208, after 28701 |

**Third E1.6 arm queued (user request, 2026-12-09):** hipster **413085** `sft_q06_m3full`, i.e. M3's published recipe with an unfrozen CLIP.
- Settings: performance, 2 x RTX 6000 Ada, `-c 64`, 72 h, `NPROC=2 PDB=8` (global batch 128 through accumulation), `EXTRA=--unfreeze_vision`, from q06-align.
- Output: `q06-sft-m3full`.
- The `--test-only` estimate was a start on 2027-01-04 (33 jobs pending on performance). It is off the critical path: nothing in the pipeline depends on it.

## 2026-12-09 (late night): MobileNetV5 (Gemma 3n encoder) as a frozen alternative to CLIP

**What the encoder does** (read from timm 1.0.32 `timm/models/mobilenetv5.py`; the timm docs do not state shapes).
- `mobilenetv5_300m.gemma3n`: 294M parameters; default input 768 px; pixels in [0, 1] (mean 0, std 1); bicubic resize; 2048 output channels.
- MSFA fusion stage, step by step:
  - takes the stride-16 and stride-32 features (`msfa_indices = (-2, -1)`) and upsamples the coarser one (nearest);
  - concatenates them and applies one UIR block;
  - average-pools to a **fixed 16 x 16** grid (`msfa_output_resolution=16`), then applies a per-position channel RMSNorm.
- So Gemma 3n gets **256 tokens at every input size**. 256/512/768 px change detail and compute, not the token count: the fused map is 16^2 / 32^2 / 48^2 before pooling.
- Compute: timm lists **435.7 GMACs at 768**. CLIP ViT-L/14-336 is about 191 GMACs, so MobileNetV5 at 768 is about 2.3x CLIP. At 512 (about 194) it equals CLIP; at 256 it is about 48.

**M3-style budgets without training the encoder.**
- MSFA's own last step is an avg-pool followed by RMSNorm. DelVLM therefore takes the fused map before that pool and pools it per budget, then applies MSFA's pretrained norm, then the projector.
- At 768 px (48 x 48 = 2304) the exact budgets are 2304 / 576 / 256 / 144 / 64 / 36 / 16 / 9 / 4 / 1. This includes **CLIP's 576/144/36/9** (a like-for-like comparison with q06-sft-m3) and Gemma 3n's native 256.
- n = 256 reproduces timm's `forward_features` exactly (test).
- Order: pool, then project. For CLIP it is project, then pool (M3), because the encoder's own pool sits before its norm.

**Code.**
- `delvlm/vision.py`:
  - `MNv5Tower`: `fused()` splits MSFA at its pool; `pooled(grid, n)` does the avg-pool and then MSFA's norm.
  - `MNv5ImageProcessor`.
  - `make_image_processor`.
- `model.py`:
  - the backend is chosen by `vision_name` (`timm/mobilenetv5_300m.gemma3n`), with `vision_res` kept in `delvlm_config.json`;
  - `_tokens(grid, n)` per backend;
  - SSA and `unfreeze_vision` assert CLIP.
- The data, eval wrapper, generate, train, train_elastic and reorder all take the processor from the model's config. train_elastic asserts that teacher and student share the backend.
- `train.py`: new flags `--vision` and `--vision_res`. They apply to a new model (align); later stages inherit the backend from `--init`.
- `tests/test_vision.py` uses `mobilenetv5_base` with random weights. It checks:
  - native 256 == timm at 256 and 512 px;
  - the budgets are pools of one grid;
  - mixed budgets == single budgets;
  - levels loss == the mean of the per-budget losses;
  - the encoder gets no gradient;
  - the processor.
- `experiments/stage0/vision_encoder_bench.py`: CLIP-336 vs MobileNetV5 at 256/512/768, timing native, fused and per-budget pooling, eager and CUDA graph, with GMACs.
- Orin G0: new optional phase `venc`, run when the board venv has timm >= 1.0.16 (`deploy_orin.sh check` reports it).
- `experiments/stage0/mnv5_setup_das6.sh` (node207 A10), in order: installs timm `--no-deps` if needed, downloads the weights, runs the tests, runs the bench.
- `train_hipster.sh` fetches the MobileNetV5 weights from DAS-6 when `EXTRA` names it.

**Not submitted.** SSH to both DAS-6 and hipster timed out from 2026-12-09 late night (ping still answers, so most likely the network or VPN).

**Pilot plan** (frozen encoder; adaptation only if the pilot calls for it):
1. `q06-mnv5-align`: projector alignment at 768 px, 576 tokens.
2. `q06-sft-mnv5-m3`: M3 SFT, 576/144/36/9, encoder frozen.
3. Evaluate against q06-sft-m3 (frozen CLIP), also at 256.

## 2026-12-10: cost study with the unfrozen-CLIP arms (28702, A10); MobileNetV5 setup submitted

**CLIP training cost** (encoder only, batch 16, bf16; `results/stage0/ssa_overhead_A10_28702.jsonl` on DAS-6):

| Arm | ms/sample | Trainable | Peak |
| --- | --- | --- | --- |
| m3_frozen (our 28679) | 9.6 | 0 | 1.8 GB |
| full_ft: unfrozen CLIP, one shared pass (`--unfreeze_vision`) | 38.5 | 303.5M | 3.3 GB |
| m3_orig: unfrozen CLIP, one pass per budget (M3's code) | 151.6 | 303.5M | 6.2 GB |
| ssa | 186.5 | 27.1M | 5.2 GB |

**End to end, 10 SFT steps** (2 x A10, 4/GPU, global 16):
- M3 frozen: 69.3 s.
- **M3 + unfrozen CLIP: 75.5 s (+9%)**, loss 1.8269.
- **M3 + SSA: 91.4 s (+32%)**.
- The unfrozen-CLIP checkpoint saves `vision/` as intended.

**Reading.**
- SSA's training cost is close to M3's own per-scale loop (186 vs 152 ms) and 4.8x the efficient unfrozen CLIP.
- End to end, SSA is 3.5x the unfrozen CLIP's overhead (+32% vs +9%).
- At inference the unfrozen CLIP adds nothing. SSA adds 24 to 29 ms per budget switch and a 0.61 GB base copy.
- So SSA has to win E1.6 on accuracy (413083 vs 413085 vs 28679) to stay in the recipe.

**MobileNetV5 setup:** DAS-6 **28711** on node207 (installs timm if missing, downloads the weights, runs the staged tests, runs the A10 encoder bench). The code is in the staging tree only, until the tests pass.

**Orin G0 not run on 2026-12-10 (so far):** 192.168.0.101 is unreachable from this laptop. Its Wi-Fi is on 10.113.206.x, not the board's 192.168.0.x LAN.

**MobileNetV5 setup results (28711 moved to node208 because node207 was held by another user's open-ended shell; then 28712, 28713, 28714).**
- timm 1.0.31 was already in env delvlm. `timm/mobilenetv5_300m.gemma3n` downloaded without a gate (294.1M params; 768 px, bicubic, mean 0, std 1).
- Tests: the first run had 2 failures, both GPU TF32 numerics, not logic. cuDNN convs run in TF32 by default on Ampere, and the kernel depends on the batch size. The two affected tests: MobileNetV5 mixed-batch vs single (7e-4), and CLIP's conv patch embedding in the unfrozen-gradient test (3e-6).
  - Fix: `tests/conftest.py` disables TF32.
  - Then **40/40 pass** (28713). The code is promoted to `~/QueryAwareVLM/delvlm`.
- **Encoder latency on the A10** (fp16, batch 1, random weights; `results/stage0/vision_encoder_A10_28713.jsonl`, `_nhwc_28714.jsonl`):

| Encoder | Input | Tokens | GMACs | Graph ms | Graph ms, channels_last | Eager ms |
| --- | --- | --- | --- | --- | --- | --- |
| CLIP ViT-L/14 | 336 | 576 | 191.0 | **11.9** | n/a | 12.2 |
| MobileNetV5-300M | 256 | 256 (16^2 fused) | 43.7 | 9.7 | 8.5 | 46.5 |
| MobileNetV5-300M | 512 | 256 (32^2 fused) | 181.8 | 25.3 | 25.0 | 46.7 |
| MobileNetV5-300M | 768 | 256 (48^2 fused) | 435.7 | 69.7 | 69.2 | 72.0 |

  - Per-budget pooling plus norm costs 0.03 to 0.16 ms, so the budgets are free.
  - At equal MACs (512 px vs CLIP-336), MobileNetV5 is **2.1x slower** on the GPU: depthwise convs and many small kernels vs CLIP's big GEMMs. Without a CUDA graph it is launch-bound (about 45 ms even at 256 px).
  - Only at 256 px is it faster than CLIP (8.5 vs 11.9 ms, 0.7x), with a 16 x 16 fused grid (budgets 256/64/16/4/1, no 576).
- The Orin result is still needed (same Ampere-class GPU, but a different bandwidth and launch profile). It is in the G0 package as phase `venc`.

## 2026-12-10: Orin G0 (quick run), MedNest clean-up on the board, MobileNetV5 shelved

**Board.**
- Jetson Orin Nano 8 GB (Super): **10.113.206.56 on the office network, 192.168.0.101 at home** (same board, user 2026-12-10). `deploy_orin.sh` tries both.
- JetPack L4T 36.4.7, torch 2.8.0, transformers 4.51.1, timm 1.0.29; `sudo -n nvpmodel` works.
- Only ~5.6 GB of the 8 GB is free at start (desktop session plus page cache).

**G0 quick run** (`results/orin/results/20261210_112927`, MAXN_SUPER, random weights):
- Decode, Qwen3-1.7B at N = 576: w = 1 takes 48.2 ms/token (3.44 GB); **w = 0.5 takes 30.3 ms/token (0.63x) -> G0 PASS**.
- Prefill at 576 tokens: 359.6 vs 197.9 ms.
- CLIP-L/336 encoder: 64.8 ms (graph). SSA unmerged: 83.2 to 85.6 ms (+28 to 32%). SSA re-merge on a budget switch: **194 ms**.
- **Resident VLM with merged SSA + base copy: out of memory.**
  - Reserved 5.36 GB with 0.75 GB free; then the first prefill hit the allocator's `NVML_SUCCESS` assert, which is the OOM signature of this Jetson torch build (as in FlexSLM's 1.7B runs).
  - The 0.61 GB base copy is what tips it.
  - **User (2026-12-10): stay open to the trained CLIP instead of SSA because of this OOM bottleneck, if E1.6 accuracy is in a similar range.**
  - `g0_memfit.py --ssa none|unmerged|merged`: one process per variant, and an OOM or NVML assert is now recorded as `fit: false`. The full run measures all three.
- **Encoders on the Orin** (fp16, graph): CLIP-336 64.9 ms; MobileNetV5 at 256 / 512 / 768 px: **41.8 (0.64x)** / 163.8 (2.5x) / 506 (7.8x). Eager MobileNetV5 is about 156 ms even at 256 px (launch-bound), so it needs a CUDA graph.
- Power, VDD_IN mean minus 3.2 W idle: decode +9.7 W, CLIP +15.7 W, encoder bench +14.9 W.
- The full G0 run (MAXN_SUPER + 15W, 3 backbones x 4 widths x 4 budgets, 3 memfit variants, encoders) started at 11:42.

**MedNest clean-up on the board (user request).**
- Backed up first to `Workspace/jetson_logs_mednest/board_backup_2026-12-10/`:
  - `mednest-results` (all of it, incl. the OOM and partial runs that were missing locally);
  - the board's `~/FlexSLM` checkout (it had uncommitted Jetson code edits and untracked scripts);
  - `mednest/samples` and `lengths_*.json`;
  - 31 run logs and scripts from the home directory.
- 505 files verified by md5. Then deleted on the board: `~/mednest` (11 GB, public or reproducible weights: Qwen3, Apollo, random exports), `~/mednest-results`, `~/FlexSLM`, and those home files.
- Disk went from 90% to 72% used (16 GB free).
- Kept: `~/mednest-venv` (the G0 harness runs in it); `FlexLLaVA`, `baseline-venv` and `nestbench-results` (September, not MedNest).

**Hipster** (status 2026-12-10 ~11:30):
- 413077 `align_q17` **done** at 10:11; `q17-align` copied to DAS-6.
- 413078 `sft_q06_m3one` running, 34% (~11 h left).
- 413083 `sft_q06_m3ssa` running, 11% at ~30 s/step (~40 h left; 2.7x m3one's step time).
- 413085 `sft_q06_m3full` pending on performance (estimate 2026-12-13).

**MobileNetV5 shelved (user decision).**
- No pilot now. Once the final recipe is fixed, run **one ablation with MobileNetV5 at 256 px only**, to show a more efficient pipeline and that the approach carries over to a new encoder family.
- Budgets at 256 px: 256 / 64 / 16 / 4 / 1 (16 x 16 fused grid).
- Where: IvI cluster `all6000` (`ssh ivi`, ivi-h1; 1 node, 8 x `rtx_6000`, 128 CPUs, 7-day limit; 10 jobs pending on 2026-12-10). Hipster stays as is.
- To check before use: whether the GPU is Quadro RTX 6000 (Turing, 24 GB, **no bf16**) or the Ada card. The envs there are `matryoshka-mm` and `prune_llm` only, so a new env with timm >= 1.0.16 is needed.

## 2026-12-10 (afternoon): in-place merged SSA kept as a deployment option; IvI env

**Deployment options for SSA (user, 2026-12-10).** Keep merged SSA **with in-place switching** (drifts) as an option. Do not discard it: how much the drift matters is decided at the end of the project. The four candidates:

| Option | Extra memory | Encoder | Budget switch | Exact? |
| --- | --- | --- | --- | --- |
| trained (unfrozen) CLIP, no SSA | 0 | plain CLIP | none | yes |
| SSA unmerged (NestVLM-style) | LoRA factors | +28 to 32% (Orin) | rank change only | yes |
| SSA merged, re-merge from base copy | +0.61 GB | plain CLIP | ~194 ms (Orin) | yes |
| **SSA merged, in-place switch** | 0 | plain CLIP | W += delta_new - delta_old | drifts (fp16 ~2% after 200 switches, A10) |

- `ssa.py`: `set_merged(True, base_copy=False)` gives `merge_mode="inplace"`: no copy, one fp32 rounding per switch; turning it off subtracts the delta.
- Test `test_inplace_merge_no_copy_small_drift`. Staged suite **41/41** (28715); promoted to the live DAS-6 tree (hipster untouched).
- `eval_lmms.py`: `ssa_merge=0|1|copy|inplace` and `ssa_switches=K`. K random budget switches (seed 0) come before evaluating at `n_vis`, so the end-of-project eval can measure the accuracy effect of the drift a long-running deployment accumulates. The efficiency summary records the mode and the switches.
- Orin: `g0_memfit.py --ssa inplace` (resident memory and switch time without a copy). `run_g0_orin.sh` now takes `PHASES` and `MEMFIT` subsets; the in-place variant runs on its own after the full G0 run.

**IvI all6000** (user: RTX 6000 Ada 48 GB; env `prune_llm` is unused by any project and may be replaced).
- Partition rules: one node `ivi-cn032`, 8 x `rtx_6000`, 128 CPUs, 7 days; **account `-A all6000users` is required**; no CUDA modules (the torch wheels bundle CUDA).
- `experiments/ivi/setup_env_ivi.sh` recreates `prune_llm` as Python 3.11 with DAS-6 delvlm's versions (torch 2.8.0+cu126, transformers 4.57.6, accelerate 1.16.0, deepspeed 0.16.9, timm 1.0.31, peft 0.22.0, ...) and checks CUDA/bf16 on the GPU. The old env was Python 3.9 with transformers 4.28, too old to upgrade in place.
- Job **326797**, pending for resources, estimated start 14:07. Output `ivi:~/qavlm_setup/env_prune_llm_<id>.out`.
- **IvI partition use (user, 2026-12-10):** non-training runs (CPU tasks: data prep, env builds, tests, CPU evals) can use the default partition **`all`** (low-capacity GPU nodes ivi-cn[001-002,004-006,010,014-017]). Keep `all6000` for training.

## 2026-12-10: Orin G0 full run (`results/orin/results/20261210_114137`) + SSA residency variants

Random weights from configs, fp16, CUDA graphs. Both power modes. Took 40 min (11:42 to 12:22).

**G0 decode PASS in both modes: Qwen3-1.7B w = 0.5 / w = 1 = 0.63 (MAXN_SUPER 30.3 / 48.1 ms/token; 15W 49.0 / 77.9).**

Decode ratio to w = 1 at N = 576 (the same in both modes):

| Model | 0.75 | 0.5 | 0.25 |
| --- | --- | --- | --- |
| Qwen3-1.7B | 0.83 | 0.63 | 0.44 |
| Qwen3-0.6B | 0.85 | 0.70 | 0.52 |
| Gemma 3 1B (all_full) | 0.87 | 0.73 | 0.58 |

- Qwen3-1.7B prefill at N = 9/36/144/576, w = 1: MAXN 54/64/136/364 ms; 15W 85/102/209/533 ms.
- Gemma: 4 points failed with `expanded size (632) must match (624)`, a cache-length bug in the all_full path at some N. Open.

**Resident VLM (1.7B + CLIP + KV, one process per variant). TTFT = encoder + prefill, at N = 576 -> 9.**

| Variant | MAXN_SUPER | 15W |
| --- | --- | --- |
| CLIP (frozen or trained) | fits, peak 4.67 GB, 0.90 GB free; TTFT 436 -> 129 ms | fits; 634 -> 189 ms |
| SSA unmerged | fits, 4.73 GB, 0.80 free; encoder 84.7 ms (+28%); TTFT 454 -> 148 | fits; encoder 124.8 (+37%); 667 -> 222 |
| SSA merged + base copy | **OOM, 2 of 2 runs** (5.31 GB peak, 0.61 to 0.72 free before prefill) | fits, 0.43 to 0.47 GB free; switch 314 ms |
| SSA merged in place (no copy) | fits, 4.73 GB, 0.80 free; switch **180 ms** | fits, 0.75 free; switch **287 ms** |

- Decode with everything resident: 49.6 (MAXN) / 80.1 (15W) ms/token.
- The in-place switch first took 278 / 441 ms, because it formed Δ(new) and Δ(old) separately.
- `NestedLoRALinear.delta_switch`: with nested ranks the difference is one product, `A[:, :r_hi] diag(c) B[:r_hi]` with c_i = α/r_new·[i<r_new] − α/r_old·[i<r_old]. That brought it to 180 / 287 ms, faster than re-merging from the copy (196 / 314).
- Test `test_delta_switch_is_one_product_of_the_difference`. Staged suite 42/42 (28716); promoted on DAS-6.
- Encoders: CLIP-336 65.0 / 89.7 ms; MobileNetV5 at 256 / 512 / 768 px: 0.64x / 2.5x / 7.8x CLIP (MAXN) and 0.75x / 2.9x / 8.7x (15W).
- Power, VDD_IN net of idle (MAXN / 15W): decode 10.3 / 6.1 W, CLIP 15.8 / 8.7 W.

**Reading.**
- The base-copy SSA does not fit reliably on the 8 GB Orin Nano; every other option does.
- Among merged deployments, in place is the one that fits. Its cost is drift, to be measured at the end with `eval_lmms ssa_merge=inplace ssa_switches=K`.
- Trained CLIP remains the simplest (no switch at all) if E1.6 accuracy is similar.

**Harness fixes.**
- `deploy_orin.sh run` now passes `PHASES` and `MEMFIT`. Without them, the first memfit-only launch (12:25) started a full run; I stopped it at 12:28 and removed its partial output.
- Memfit-only runs: `20261210_122845` (in place, merged repeat) and `20261210_123513` (in place, one-product switch).
- **IvI env job 326797 OOM-killed** in the conda solve. IvI's default memory is **100 MB per job** (`DefMemPerNode=100`), so IvI jobs must pass `--mem`; DAS-6 and hipster are the opposite (never `--mem`).
  - The old `prune_llm` had already been removed when the kill came.
  - Script fixed: `--mem=16G`, and the removal of a missing env is tolerated.
  - 326843 was cancelled (its script copy predated the fix). Resubmitted as **326845** on partition `all`.

## 2026-12-10: vision-encoder priority (user decision)

After the Orin G0 memory results, the encoder options in order of preference:

1. **CLIP frozen**, if its accuracy is similar to the trained variants.
2. **CLIP trained (unfrozen, `--unfreeze_vision`)**, only if its accuracy is really better and its training overhead is similar to SSA's.
   - Measured overhead: +9% end to end vs SSA's +32% (28702). So the condition is mainly the accuracy gain.
3. **MobileNetV5 at 256 px, always frozen**: one ablation once the recipe is final (IvI all6000).
4. **CLIP + SSA, merged and switched in place** (no base copy); drift measured at the end with `ssa_merge=inplace ssa_switches=K`.

**Every other config is avoided because of the OOM risk on the 8 GB Orin Nano:** SSA unmerged, SSA merged with the base copy (OOM at MAXN_SUPER, 2 of 2 runs), and MobileNetV5 at 512 / 768 px.
- E1.6 decides between 1, 2 and 4: frozen CLIP 28679 (`q06-sft-m3`), trained CLIP 413085 (`q06-sft-m3full`), SSA 413083 (`q06-sft-m3ssa`, evaluated merged in place).

## 2026-12-10: Gemma 3 cache-length bug fixed (width_microbench_v3)

- **Bug:** native (sliding-window) Gemma failed at N = 576 on the Orin (transformers 4.51), at all 4 widths in both modes: "expanded size 632 must match 624".
  - Cause: the benchmark built a plain `StaticCache` (632 slots in every layer). 4.51's Gemma 3 builds the sliding layers' mask for the `HybridCache` layout (window of 512 slots), so they disagree once the context (624) passes the window.
  - The harness then fell back to `all_full`, so the G0 table had full-attention Gemma numbers at N = 576.
- **Fix:** `make_cache` builds a `HybridCache` for models with sliding layers when transformers has it, `StaticCache` otherwise.
- **Orin rerun** (`results/orin/results/20261210_130631`, Gemma only, both modes): **32/32 points native, no errors.** Decode ratio to w = 1 at N = 576: 0.87 / 0.74 / 0.60 (w = 0.75 / 0.5 / 0.25); MAXN 31.7 ms/token at w = 1, 15W 51.0.
- **DAS-6 A10 (transformers 4.57, job 28717):** unchanged behaviour. The sliding-layer cache update syncs with the host (`cache_utils.py:419`), so native cannot be captured as a CUDA graph and the harness falls back to `all_full`. The same happened in 28687/28688 before the fix; not a regression.
- `run_g0_orin.sh`: `MODELS` can be overridden; `deploy_orin.sh` passes `MODELS` too.
- **IvI env 326845 done (12:44):** `prune_llm` is Python 3.11 with torch 2.8.0+cu126, transformers 4.57.6, timm 1.0.31 (MobileNetV5 listed), accelerate 1.16.0. CUDA matmul OK.
  - It ran on a GTX 1080 Ti in partition `all`. Pascal has no native bf16 (torch's `is_bf16_supported` says True, but it is emulated), so the real bf16 check happens on the Ada GPUs with the first all6000 job.

## 2026-12-10 (afternoon): Stage 4 on the Orin without checkpoints, through the planned runtime

**Why without checkpoints.** Latency, memory, switching and energy depend on tensor shapes, not on weight values, so
random weights give the trained model's numbers. Two exceptions: a real request's answer length n (EOS) comes from the
trained model, and power can depend weakly on the weight values (recheck a few energy points with the final checkpoint).

**New runtime `experiments/orin/elastic_runtime.py`** (the Stage 4 deployment path; G0 used a separate narrow HF
model per width):
- one fp16 weight copy; width = zero-copy prefix views. Layout `prefix`: q/k/v fused per GQA group, gate/up fused per
  unit, o_proj/down_proj transposed. Layout `hf`: HF tensors, strided column slices for o/down;
- static KV cache [B, n_kv, L, hd] written at w_p, read by decode at w_d through a view of the first groups(w_d) heads;
- one autoregressive CUDA graph per (N, w_d): embed, layers, LM head, argmax, token and position written back on the
  GPU. Decode attention reads the fixed window N + 48 + 256 (constant cost per token).
- `test_runtime_equiv.py`: runtime == HF Qwen3 + delvlm `sliced_copy`/`slice_kv_cache_` (the path tied to the masked
  training forward). fp32, both layouts, prefill-wide/decode-narrow, uniform narrow, mid-decode narrowing: max rel err
  **6.5e-7**; CUDA-graph decode == eager (tokens, positions, KV identical). **PASS** (also in the run).
- `stage4_bench.py` (lut, e2e, batch, altmem), `run_stage4_orin.sh`, `summarize_stage4.py`;
  `deploy_orin.sh` with `SUITE=stage4` (board dir `~/qavlm_s4`).

**Runs** (board at 10.113.206.56): `results/orin_stage4/results/20261210_140806` (MAXN_SUPER: lut, batch, altmem;
15W: lut, e2e; its MAXN e2e OOMed, see below) and `20261210_150659_rerun` (MAXN e2e, batching with the HF layout).

### Decode LUT, Qwen3-1.7B, ms/token (ratio to w = 1); flat in N (N = 4 to 576 within 1 ms)

| Mode | w = 1 | 0.75 | 0.5 | 0.25 | Achieved BW at w = 1 |
| --- | --- | --- | --- | --- | --- |
| MAXN, runtime (prefix) | 43.4 | 35.7 (0.82) | 26.7 (**0.61**) | 21.5 (0.49) | 82 GB/s = 80% of 102 |
| MAXN, runtime (hf layout) | 42.8 | 35.6 (0.83) | 27.7 (0.65) | 20.1 (0.47) | 83 GB/s |
| MAXN, G0 standalone models | 48.1 | 39.8 (0.83) | 30.3 (0.63) | 21.4 (0.44) | |
| 15W, runtime (prefix) | 70.4 | 57.8 (0.82) | 43.1 (**0.61**) | 34.6 (0.49) | 50 GB/s |

- Qwen3-0.6B (MAXN, runtime): 18.9 / 16.2 / 13.4 / 10.8 ms (w = 0.5: 0.71); G0 standalone was 24.8 at w = 1.
- Prefill (MAXN, w_p = 1): N = 576 / 256 / 144 / 64 / 36 / 16 / 9 / 4: 347 / 198 / 135 / 72 / 66 / 52 / 50 / 52 ms.
  **Floor of ~50 ms for N <= 16.** Narrow prefill at N = 576: 277 / 187 / 119 ms (w_p = 0.75 / 0.5 / 0.25).
- 0.6B prefill at N = 576: 159 ms.

### Resident VLM (CLIP-L/336 + projector + 1.7B + KV), MAXN

- **All 33 graphs (16 prefill (N, w_p) + 16 decode + encoder) do not fit**: OOM at 4.86 GB reserved, 0.51 GB free
  (first e2e run). Resident set used instead: encoder + prefill at w_p = 1 per N + 16 decode graphs = 21 graphs,
  4.78 GB reserved, **0.71 GB free**, captured in ~20 s at load (~0.5 s each). Narrow-prefill graphs are captured on
  demand.
- E4.1 request = encoder + prefill + decode (ms), N = 576 -> 36 -> 9 at w_d = 1:
  - n = 1: 413 / 132 / 117 (CLIP 16% / 50% / 57%);
  - n = 64: 3147 / 2830 / 2837 (decode 87 to 96%);
  - n = 64 at w_d = 0.5: 2092 / 1787 / 1787; at 0.25: 1764 / 1465 / 1463.
- **G0 encoder-swap rule** (CLIP > 35% at N = 36, w = 0.5): n = 1: **50%**, n = 16: 13%, n = 64: 4%, n = 256: 1%.
- **E2.11, uniform narrow (w_p = w_d)**, n = 64: prefill 0.54x at N = 576, w = 0.5 (TTFT 415 -> 253 ms); request
  0.92x at N = 576, 0.97 to 1.00x at N <= 36.
- **E4.2 switching**: selecting a graph 0.26 µs; a request right after a point switch = steady state (±0.2 ms);
  narrowing mid-decode (63 tokens at 1.0, 64 at w): overhead -7 to +1 ms per request in 11 of 12 cases (one +21 ms).
  **Widening needs a re-prefill**: N = 576 after 16 / 64 / 256 generated tokens: 351 / 402 / 489 ms (8 / 9 / 11 tokens
  of w = 1 decode); N = 9: 64 / 75 / 187 ms.
- **E4.4 lookup-table latency model** T = T_enc + T_pre(N) + sum_k T_dec(N, w_k), 200 held-out random requests
  (N, w, n log-uniform 1 to 256, 38 narrowed mid-decode): **median 0.07%, p95 0.25%, max 0.64% error**.
- **Energy** (VDD_IN minus idle, n = 64, ~180 samples per point), J/request net:
  - MAXN, N = 576: 58.6 / 48.5 / 37.3 / 29.8 (w = 1 / 0.75 / 0.5 / 0.25); N = 36: 52.1 / 42.2 / 31.2 / 23.9;
  - 15W, N = 576: 49.0 / 40.6 / 31.1 / 24.8.
  - Net power is nearly constant (16 to 19 W MAXN, 8.4 to 9.7 W 15W), so energy follows latency.
  - 15W uses 16% less energy per request than MAXN at 1.6x the latency.

### E4.3 batching (MAXN, CLIP resident), decode ms/step at N = 576 (w = 1 / 0.75 / 0.5 / 0.25)

| B | prefix layout | hf layout | Fit |
| --- | --- | --- | --- |
| 1 | 43.4 / 35.6 / 26.6 / 21.4 | 42.9 / 35.6 / 27.6 / 20.0 | yes |
| 2 | 43.7 / 45.4 / 34.4 / 22.8 | 45.2 / 46.8 / 34.8 / 23.7 | yes |
| 4 | 46.6 / **56.5** / 42.1 / 26.7 | 48.2 / **58.0** / 42.5 / 27.5 | yes, 0.60 GB free |
| 8 | | | **OOM** |

- At B > 1, w = 0.75 is *slower* than full width and w = 0.5 saves only 10% at B = 4, in both layouts. The cause is
  most likely cuBLAS kernel choice for small-M GEMMs at sliced sizes. Open; not on the batch-1 critical path.
- Batching is nearly free at w = 1 (B = 4: 86 tok/s vs 23 at B = 1).

### Deployment alternatives: memory fit next to CLIP + 1.7B + KV + graphs (MAXN, desktop session running)

| Variant | Extra weights | Fit | Peak |
| --- | --- | --- | --- |
| **ours (one nested copy)** | 0 | **yes**, 1.46 GB free | 4.25 GB |
| OverFill-style 50% decoder, shared embeddings | +1.4 GB | OOM | 5.69 GB |
| OverFill-style 50% decoder, own embeddings | +2.0 GB | OOM | 5.85 GB |
| 1.7B + dense 0.6B (independent models, E3.2) | +1.2 GB | OOM | 5.54 GB |
| one copy per width (TensorRT-style engines) | +4.1 GB | OOM | 5.64 GB |

Caveat: the board runs a desktop session (~5.6 GB free at boot). A headless boot frees roughly 1 GB more and could
change the OverFill (shared) row; not tested (needs stopping the GUI on the board).

### Reading: what this changes for the paper

| # | Decision | Before | After these runs |
| --- | --- | --- | --- |
| 1 | G0 systems (w = 0.5 <= 0.70x) | PASS 0.63 on standalone models | **PASS 0.61 in the real single-copy runtime** (both modes, every N), at 80% of peak bandwidth (plan bar: 60%). Unchanged, stronger |
| 2 | G4 (w = 0.5 <= 0.70, w = 0.25 <= 0.50, switch < 1 ms, LUT p95 < 10%) | Week 11, after training | **Met now on random weights**: 0.61; 0.49 (prefix) / 0.47 (hf) is a thin margin; switching 0.26 µs; LUT p95 0.25%. Week 11 shrinks to rerunning with the checkpoint for real answer lengths and an energy recheck |
| 3 | Store o_proj/down_proj transposed (plan Stage 4) | Required | **Not needed.** The HF layout is as fast (better at w = 0.25, worse at 0.5). Either layout; no training impact |
| 4 | G2: "25% point beats the dense 0.6B VLM at the same measured decode latency" | G0 harness: 1.7B w = 0.25 21.4 ms < 0.6B 24.8 ms | **Reversed**: in the runtime the dense 0.6B is faster (18.9 vs 21.5 ms/token; prefill at 576: 159 vs 347 ms). So 1.7B at 0.25 can only stay if it beats the 0.6B on accuracy while being ~14% slower. But both cannot be resident (OOM), so the 0.6B is not a co-deployable fallback. Proposal: restate G2 as "w = 0.25 >= dense 0.6B accuracy", and report the 0.6B as a separate-model point in the matched-latency table |
| 5 | N = 9 (G1 drop rule) | Drop if worse than every 36-token point | Systems side: N = 9 saves 15 ms TTFT over N = 36 (117 vs 132, n = 1) and nothing for n >= 16 (prefill floor ~50 ms). **N = 9 is latency-dominated by N = 36**; recommend dropping it unless its accuracy ties N = 36 (unlikely). Grid becomes 3 x 4 |
| 6 | Encoder-swap rule (G0) | Swap if CLIP > 35% at (36, w = 0.5) | Fires only for 1-token answers (50%); 13% at n = 16, 4% at n = 64. No swap before training, consistent with the 2026-12-10 encoder priority (CLIP first, MobileNetV5 at 256 px as a late ablation). Restate the rule on the benchmarks' answer-length mix |
| 7 | E2.11 (narrow prefill too) | Offer both phases if accuracy holds | The systems gain is TTFT at large N: 0.61x TTFT at N = 576, w = 0.5; <= 3% of a 64-token request at N <= 36. Also, all 16 prefill graphs do not fit next to the decode graphs: narrow prefill would run eagerly or with a few graphs. Still accuracy-decided, but scope the claim to "TTFT at high N" |
| 8 | Main motivation: narrowing is free, widening needs re-prefill | Argument | **Measured**: narrowing mid-decode ~0 ms; widening costs a 350 to 490 ms re-prefill at N = 576 (8 to 11 decode tokens' worth) |
| 9 | "One model instead of two" (E2.9 OverFill, E3.2, Table 2) | Storage argument | **Fit argument**: OverFill's second decoder, 1.7B + 0.6B and a copy per width all OOM on the 8 GB Orin Nano with CLIP and graphs resident (desktop session running); ours has 1.46 GB free. E2.9/E3.2 stay accuracy baselines; on device only ours fits |
| 10 | SSA in place (encoder priority 4) | Kept as an option | Its 180 ms per budget switch (G0 memfit) exceeds a whole N = 36 TTFT (132 ms) and wipes out most of the 576 -> 36 saving (281 ms), against 0.26 µs for our switch. Strengthens priorities 1-2 (CLIP frozen/trained) unless SSA wins E1.6 clearly |
| 11 | Width claims | Batch 1 | Scope explicitly to batch 1: at B = 2 to 4 the mid widths lose their speed-up (cuBLAS kernel choice). Max batch 4 with CLIP resident |
| 12 | Energy claim | Secondary, approximate | Energy is proportional to latency (constant net power), so the LUT predicts energy too; w = 0.25 halves J/request. 15W is the more energy-efficient mode |

**Still without checkpoints, not done:** INT4 speed (E4.5, plan: after the main results); llama.cpp / TensorRT
reference speeds (not installed on the board); headless memory fit; the batched-kernel anomaly; Gemma 3 1B in the
runtime (G0 standalone numbers exist); MobileNetV5-256 end to end (from the LUT: TTFT 42 + 198 = 240 ms at its native
256 tokens).

**Needs trained checkpoints (skipped):** every accuracy number: G0 quality, G1, E1.2-E1.6 (incl. SSA in-place drift
accuracy), E2.1-E2.11 accuracy halves, G2 (H2a/H2b, 25% point vs 0.6B), E3.x, G3, Fig. 1 accuracy vs latency, E4.5
INT4 accuracy, the per-example sweep. Plus the trained model's answer lengths, which set per-request latency and
energy per benchmark (LUT x length distribution), and a short energy recheck on trained weights.

## 2026-12-16: all queued training is back; pilot evaluation started

**DAS-6 0.6B pilot chain: all 7 jobs done**, each ran to its last step, no tracebacks, final checkpoints in
`/var/scratch/skalra/qavlm/checkpoints/`. Queue empty afterwards.

| Job | Run | Node | Wall | Finished | Mean train loss |
| --- | --- | --- | --- | --- | --- |
| 28678 | `q06-sft-dense576` (teacher), 5198 steps | node206 1 x A40 | 48.2 h | 12-11 02:36 | 1.200 |
| 28679 | `q06-sft-m3` (frozen CLIP, all 4 scales) | node205 2 x A40 | 78.2 h | 12-12 08:35 | 1.235 (mean of 4 scales) |
| 28680 | `q06-sft-m3-reord` (importance reorder) | node207 | 1 min | 12-12 08:39 | |
| 28681 | `q06-el-nemotron`, 2599 steps (0.5 epoch) | node205 2 x A40 | **13.6 h** (18.8 s/step) | 12-12 22:17 | 0.925 |
| 28682 | `q06-el-hydra` (E2.5) | node206 1 x A40 | 20.4 h | 12-13 05:07 | 2.088 |
| 28683 | `q06-el-sandwich` (E2.5) | node205 2 x A40 | **59.1 h** (81.8 s/step) | 12-15 09:23 | 2.284 |
| 28684 | `q06-el-nemotron-noreorder` (E2.7) | node206 1 x A40 | 24.4 h | 12-14 05:31 | 1.264 |

- Elastic losses are not comparable across samplers: each step trains different (N, w) points and the KD/CE mix
  differs (Nemotron's late steps are mostly full width, kd 0.05).
- **Sandwich cost:** on the same node it took 4.3x Nemotron's wall time (smoke 28676 predicted 2.7x). This answers
  the plan's question whether a four-point sandwich is affordable at 1.7B: only if E2.5 shows a clear accuracy gain.

**Hipster: all 4 jobs done, no tracebacks, final checkpoints copied to DAS-6 (sizes match).**
- 413077 `q17-align`, done 12-10 10:11, train loss 2.946.
- 413078 `q06-sft-m3one` (E1.2), done 12-10 21:53, loss 1.243.
- 413083 `q06-sft-m3ssa` (E1.6), done 12-12 02:56, loss 1.229 (`ssa.bin` 109 MB).
- 413085 `q06-sft-m3full` (E1.6, unfrozen CLIP), done 12-13 16:25, loss 1.208 (`vision/` 607 MB).
- Hipster's `/scratch/skalra/qavlm/checkpoints` still holds q06-align, q06-sft-m3full/m3one/m3ssa and q17-align
  (all safe on DAS-6); deletion pending the user's go-ahead.

**Pilot evaluation, short-answer group** (FlexLLaVA's five: MME, POPE, SQA-img, TextVQA val, GQA; batch 1, bf16).
- New `delvlm/scripts/eval_sweep_das6.sh LIST`: one lane per GPU; several jobs drain one list, each point claimed
  atomically (`mkdir <out>.claim`), finished points marked `.done`, so a resubmission resumes. `EV_ROOT` sends
  subsampled runs elsewhere.
- List `experiments/pilot_eval/q06_short_v1.txt`, 36 points:
  - Stage 1 at N = 576/144/36/9: dense576 (G1 reference plus zero-shot pooling control), m3 (frozen CLIP), m3full
    (trained CLIP), m3ssa (`ssa_merge=inplace`), m3one (E1.2);
  - the 4 elastic runs at (N, w) = (576/144/36, 1) and uniform narrow (576, 0.5/0.5).
- Smoke **28772** (20 samples/task, `eval_logs/_smoke/`): trained-CLIP, SSA in place (one merge, 251 ms) and
  elastic narrow checkpoints all load and score. Note: the uniform-narrow (0.5/0.5) Nemotron subnet answered TextVQA
  with **53 tokens on average** (vs 2 to 3 at full width): it does not stop after a short answer. Watch this in
  the full run.
- Sweeps **28773** (node206), **28774** (node207), **28775** (node208, 2 lanes), started 13:29 after the smoke;
  ~1 h per point, expected done ~23:00. Outputs `eval_logs/<ckpt>/N<N>_wp<w_p>_wd<w_d>_bs1[_extra]/`.

**Long-answer datasets cached** (job 28776, fatq, datasets 2.16.1 format): COCO-Caption2017 (val 5000), NoCaps
(val 4500), ChartQA (test 2500), MathVista (testmini 1000), MMMU (val 900). Not yet runnable as the plan specifies:
- lmms-eval 0.1.2 caps ChartQA and MMMU at 16 new tokens (no chain of thought);
- MathVista's scorer calls GPT-3.5 for answer extraction; the plan asks for rule-based extraction;
- COCO/NoCaps (64 tokens, CIDEr) are usable as they are (java present for METEOR).

## 2026-12-16 (afternoon): 1.7B dense SFT started; long-answer task group; hipster scratch cleared

**1.7B dense reference SFT (user go-ahead).**
- Smoke **28777** (node205, 2 x A40, 20 steps, `smoke_sft_q17`): global batch 128 (16/GPU x accum 4), **54.5 s/step**,
  loss 1.49 at step 10, no OOM. The full run (5198 steps) should therefore take ~79 h.
- Full run **28778** `sft_q17_dense576` from `q17-align`: `train_das6.sh sft Qwen/Qwen3-1.7B q17-sft-dense576 q17-align 576 all`,
  node205, `-t 140:00:00`, `--dependency=afterok:28777`. The teacher of the 1.7B elastic stage.
- The 1.7B M3 SFT waits for E1.2 / E1.6 (tonight's short-answer sweep).

**Long-answer task group** (plan, evaluation protocol), `delvlm/delvlm/lmms_tasks/`, loaded with lmms-eval's
`--include_path` (FlexLLaVA's lmms-eval checkout is shared and stays unmodified):
- `chartqa_cot` (test 2500, relaxed accuracy), `mathvista_testmini_cot` (1000), `mmmu_val_cot` (val 900): the task's
  question + "Think step by step. Then give the final answer on the last line in the form "Answer: <...>"", 512 new
  tokens, `until: []` (lmms-eval's default stop at a blank line would cut the reasoning).
- Rule-based extraction (`longans_utils.final_answer`): last `\boxed{}`, else text after the last "answer is/:",
  else the last line. ChartQA: relaxed accuracy, numeric fallback to the last number. MathVista: option letter or last
  number, then MathVista's own `normalize_extracted_answer` / `safe_equal` (no GPT judge). MMMU: MMMU's own parsers on
  the extracted segment. Every task reports `format_ok` (share with an explicit marker).
- COCO-2017 val and NoCaps val captions: stock lmms-eval tasks (64 tokens, CIDEr).
- Tests `tests/test_longans_extract.py` (6 pass).
- **Java:** pycocoevalcap's METEOR needs java, which the compute nodes lack (the login node has it). Own env
  `/var/scratch/skalra/envs/openjdk` (openjdk 17, job 28780); the eval scripts put it on PATH.
- **Fix in `eval_sweep_das6.sh`:** lmms-eval's CLI exits 0 after an error, so a point now counts as done only if a
  fresh `results.json` exists. `GROUP=longans` writes to `eval_logs/<ckpt>/longans/<tag>`.
- CPU check 28779 failed on the missing java; rerun **28781** (8 docs per task, q06-sft-m3 at (576, 1), fp32 on CPU):
  all five tasks load, generate, extract and aggregate.
- **Finding (8 docs, indicative): the 0.6B M3 SFT model mostly ignores the CoT instruction.** Mean answer length
  ChartQA 10.8, MathVista 17.0, MMMU 5.3 tokens (max 91); `format_ok` 0.25 / 1.0 / 0.88; captions 11 to 14 tokens.
  LLaVA-665K trains short answer formats, so these "long-answer" tasks are short for this model and decode width has
  little to act on. To decide: detailed-description prompts (the plan's fidelity set; LLaVA-665K includes detailed
  descriptions), few-shot CoT, or checking whether the 1.7B model follows CoT.
- GPU probe **28782** (`experiments/pilot_eval/q06_longans_probe.txt`, `GROUP=longans`): q06-sft-m3 and q06-el-nemotron
  at N = 576, w_p = 1, w_d = 1 / 0.5 / 0.25. Pending until a GPU node frees (after the short sweep).

**Hipster scratch cleared (user go-ahead).** The five copies (q06-align, q06-sft-m3full, q06-sft-m3one, q06-sft-m3ssa,
q17-align, ~8 GB with their intermediate `checkpoint-N` saves) matched DAS-6 file for file (57 files, names and sizes)
and were deleted on 2026-12-16. `/scratch/skalra/qavlm/checkpoints` on hipster is empty; no hipster jobs.

## 2026-12-16 (late afternoon): CoT probe replaced by the detailed-description fidelity task (user decision)

**Why (user discussion).** The only open width question is full-width prefill + elastic decode vs elastic width in
both phases. With full-width prefill the first answer token comes from the full-width prefill pass, so on 1-3 token
benchmarks decode width barely acts and the comparison is rigged for full-width prefill. A fair test needs answers
where most tokens are decoded narrow. The CoT tasks were only a way to get long answers, and the 0.6B model ignores
the CoT instruction (5-17 tokens). Detailed descriptions are long without coaxing (LLaVA-665K contains them), so they
become the long-answer instrument. CoT probe **28782 cancelled**; the CoT task configs stay in `delvlm/lmms_tasks` as
an unused option.

**`delvlm/delvlm/fidelity.py`** (one checkpoint, one N; `scripts/fidelity_das6.sh CKPT N [N ...]`):
- 1000 COCO val2017 images (seed 0; not in LLaVA-665K), prompt "Describe this image in detail.", greedy, 384 new
  tokens, batch 8, bf16.
- Reference: the same checkpoint at (N, 1, 1). Points: 1/0.75, 1/0.5, 1/0.25 (full-width prefill, narrow decode) and
  0.75/0.75, 0.5/0.5, 0.25/0.25 (narrow in both).
- Teacher-forced on the reference tokens with the training forward's phase split: mean per-token KL(p_ref || p_point)
  and top-1 agreement (deterministic, no compounding).
- Free run: ROUGE-L F1 vs the reference text, length, share hitting the cap.
- Noise floor: the reference regenerated at batch 5 (free-run divergence from bf16 numerics alone).
- Per-image records in `samples.jsonl` (for paired bootstrap of full-prefill vs narrow-prefill at equal w_d),
  means and standard errors in `summary.json`. Output `eval_logs/<ckpt>/fidelity/N<N>/`.
- Tests `tests/test_fidelity_metrics.py` (3 pass).

**CPU check 28783** (q06-el-nemotron, N = 36, 4 images, 64 tokens, fp32): all 8 runs, both passes, outputs written.
Floor ROUGE-L 1.0 (fp32). Descriptions are long (all 4 references hit the 64-token test cap). Narrow decode shows
repetition loops ("The table is also placed on the floor, ..."). Four images: no conclusion.

**GPU run 28784**: q06-el-nemotron at N = 576 and 36, chained after 28783, pending for a GPU node (after the
short-answer sweep, ~midnight); ~2 to 3 h per N.

## 2026-12-17: 0.6B pilot results (short-answer sweep 28773-28775, fidelity 28784)

All 36 short-answer points done (12-16 14:40 to 12-17 03:06), no failures; fidelity N = 576 and 36 done 06:30. Files
copied to `results/pilot_eval/`; tables by `experiments/pilot_eval/analyze_pilot.py`, paired statistics by
`experiments/pilot_eval/fidelity_paired.py`. Short-answer avg = mean of GQA, POPE F1, SQA-img, TextVQA and MME-P/20.
1.7B dense SFT 28778: 30% at 12-17 12:30 (58.4 s/step, loss 1.03), ~59 h left.

**Stage 1 (token axis), avg and delta vs dense576 at 576 (55.06):**

| Model | 576 | 144 | 36 | 9 |
| --- | --- | --- | --- | --- |
| dense576 pooled zero-shot (E1.3 control) | 55.06 | 48.89 (-6.2) | 44.53 (-10.5) | 35.93 (-19.1) |
| m3, frozen CLIP | 55.00 (-0.1) | 52.68 (**-2.4**) | 49.63 (**-5.4**) | 46.91 (-8.2) |
| m3full, trained CLIP | **56.65 (+1.6)** | **55.48 (+0.4)** | **53.03 (-2.0)** | **49.67 (-5.4)** |
| m3ssa, SSA merged in place | 56.05 (+1.0) | 54.33 (-0.7) | 51.52 (-3.5) | 48.71 (-6.4) |
| m3one, one random scale (E1.2) | 54.85 (-0.2) | 52.72 (-2.4) | 49.61 (-5.5) | 46.73 (-8.3) |

- **G1 (1 / 2 / 5 points at 576 / 144 / 36):** frozen-CLIP M3 fails narrowly at 144 and 36; trained CLIP and SSA pass.
- **E1.6:** trained CLIP is best at every N, +1.6 / +2.8 / +3.4 / +2.8 over frozen CLIP and +0.6 / +1.2 / +1.5 / +1.0
  over SSA, at +9% training cost (SSA +32%) and no deployment cost. Under the 12-10 encoder priority, frozen CLIP is
  not "similar" and trained CLIP is "really better" at lower overhead than SSA: **trained CLIP is indicated.**
- **E1.2:** one random scale per sample = all scales (within 0.2 at every N), at a quarter of the LLM passes. Tested
  with a frozen CLIP only.
- M3 training is needed: pooling the dense model zero-shot loses 6 / 11 / 19 points. TextVQA (OCR) is the axis' weak
  spot (30.6 -> 15.6 at 36 tokens frozen, 24.8 trained).

**Stage 2, short answers:** elastic training keeps the full point: vs the M3 init at the same N, Nemotron -0.2 to
-0.7, HydraLLM -0.3 to -0.4, sandwich **+0.7 to +1.0**, Nemotron without reordering ~0. The uniform half-width
subnet (0.5/0.5, N = 576) collapses: avg 22.8 to 29.6 (-25 to -32); POPE F1 1.5 to 52.7; TextVQA answers 20 to 60
tokens long (format lost, rambling). Sandwich and no-reorder are the least bad; no sampler conclusion from this alone.

**Width fidelity, q06-el-nemotron (1000 COCO val images, reference ~118 tokens):** teacher-forced KL to the full model
/ top-1 agreement / ROUGE-L (free run), N = 576:

| w_d | full-width prefill (1/w) | narrow both (w/w) | paired KL diff, 95% CI | images where full prefill has lower KL |
| --- | --- | --- | --- | --- |
| 0.75 | 0.241 / 73.5% / 0.380 | 0.263 / 72.3% / 0.371 | -0.022 [-0.023, -0.022] | 99% |
| 0.5 | 0.654 / 58.8% / 0.320 | 0.716 / 56.9% / 0.274 | -0.061 [-0.063, -0.059] | 100% |
| 0.25 | 1.614 / 42.7% / 0.159 | 1.793 / 40.4% / 0.119 | -0.179 [-0.184, -0.175] | 100% |

- N = 36: the same picture (KL diffs -0.022 / -0.054 / -0.191, all CIs exclude zero).
- **Full-width prefill is better on every metric at every decode width**, KL 8 to 11% lower, on 99 to 100% of
  images. Most of the quality loss comes from the decode width itself, not from the prefill width.
- Caveat: the pilot trains uniform-narrow points with p = 0.25 only, so part of the gap may be training share.
- Absolute fidelity at narrow widths is low: at w_d = 0.5 only 59% top-1 agreement; at 0.25, 53% of descriptions
  run to the 384-token cap (repetition loops). ROUGE-L floor (bf16 batch-size noise alone): 0.707 at N = 576, 0.911
  at 36, so ROUGE-L only ranks points; KL is the primary metric.

## 2026-12-17: fidelity for the other elastic runs; 1.7B M3 SFT queued on IvI

**Fidelity (E2.5 / E2.7 on the long-answer metric), N = 576, 1000 images:** DAS-6 **28807** q06-el-hydra (node206),
**28808** q06-el-sandwich (node207), **28809** q06-el-nemotron-noreorder (node208), started 13:2x, ~3 h each.

**1.7B M3 SFT (user decision: recipe from the 0.6B pilot, run on IvI all6000):** IvI **337402** `sft_q17_m3`:
`EXTRA=--unfreeze_vision train_ivi.sh sft Qwen/Qwen3-1.7B q17-sft-m3 q17-align 576,144,36 one`.
- Trained CLIP (E1.6: best at every N, +9% training cost); one random scale per sample (E1.2: = all scales);
  budgets {576, 144, 36} (N = 9 is out of the deployed grid, revision 12-10 D2). The combination trained CLIP + one
  scale was not tested at 0.6B (m3one used a frozen CLIP).
- 2 x RTX 6000 Ada, 16/GPU x accum 4 = global 128, 32 CPUs, 180 GB, 3-day limit. A data check (every image of the
  665K JSON must exist) and a 2-step smoke with save run first.
- New `delvlm/scripts/train_ivi.sh`. Data: IvI's own `~/datasets/LLaVA-Finetune` (75 GB, from FlexLLaVA). Code and
  `q17-align` staged through the laptop (projector md5 matches DAS-6). Checkpoints in `ivi:~/QueryAwareVLM/checkpoints`.
- **Queue:** all 8 GPUs busy, flat priority; `--test-only` estimated a 2-GPU start on 2027-02-03 (behind chained
  7-day jobs). The association allows at most 2 jobs / 2 GPUs / 32 CPUs / 190 GB.
- IvI cannot ssh to DAS-6 yet. all6000's `/nvmestore` (14 TB, local to ivi-cn032, 3.6 TB free) is the place for
  direct DAS-6 transfers (user); it needs an IvI key in DAS-6's authorized_keys.
- **IvI -> DAS-6 works (user added the key, 2026-12-17):** `ssh das6` from the IvI login node and from ivi-cn032
  (probe jobs 337413, 337414); ~220 MB/s from ivi-cn032 (2 GB in 9 s). `train_ivi.sh` now fetches a missing init
  checkpoint from DAS-6 and copies the final checkpoint there itself. For the already-queued 337402 (which keeps its
  submit-time script): copy job **337416** `experiments/ivi/copy_ckpt_to_das6.sh q17-sft-m3`, `afterok:337402`, CPU only,
  verifies names and sizes.

## 2026-12-17 (afternoon): attribution of the narrow-decode quality loss, heads vs FFN (user request)

**Question (user):** the narrow decode loses a lot (w_d = 0.5: KL 0.654, 59% top-1 agreement); would making only the
FFN elastic (attention kept full) help? Currently width w narrows the attention heads (whole GQA groups) and the FFN
units; residual, embeddings, norms and LM head stay full (HydraLLM's residual slicing is ablation E2.4).

**Speed side (Qwen3-1.7B decode reads per token: FFN 61%, attention 20%, LM head 18% of the weights).** FFN-only
narrowing, estimated from the measured heads+FFN ratios: w = 0.75 ~0.85-0.87, **w = 0.5 ~0.69-0.72** (G0 bar 0.70),
w = 0.25 ~0.55-0.65 (G4 asks <= 0.50); vs measured 0.82 / 0.61 / 0.49 for heads+FFN. On 0.6B (attention 30%,
embeddings 26%) FFN-only at 0.5 would be ~0.78.

**Diagnostic (no retraining).** `TokenWidthController.axes` (default both; a subset narrows only that sub-block;
test `test_single_axis_masking` = zeroing exactly that axis' inactive o_proj / down_proj columns). `fidelity.py`
points take a suffix (`1.0/0.5:ffn`, `1.0/0.5:attn`) and `--tf_only` (reference + teacher-forced pass only).
Job **28810** `fid_axes`: q06-el-nemotron, N = 576, w_p = 1, w_d in {0.75, 0.5, 0.25} x {both, ffn only, heads only},
1000 images, output `eval_logs/q06-el-nemotron/fidelity_axes/N576/`; unit tests first. Pending for a GPU node (after
28807-28809, ~15:30). Caveat: the model was trained with both axes narrowed together, so single-axis numbers show
how much quality is recoverable, not what a dedicated FFN-only model would reach.

## 2026-12-18: sampler fidelity (28807-28809), heads-vs-FFN diagnostic (28810), recipe proposal; IvI 337402 failed

All four jobs done, no errors (28810: 15 unit tests pass). N = 576, 1000 COCO val images, KL to each model's own
full point (teacher-forced) / top-1 agreement; `eval_logs/<ckpt>/fidelity{,_axes}/N576/summary.json` on DAS-6.

**Samplers, full-width prefill (w_p = 1):**

| Run | train cost | full point avg vs init | w_d 0.75 | 0.5 | 0.25 | capped at 0.25 |
| --- | --- | --- | --- | --- | --- | --- |
| Nemotron (KD only, per sample) | 1x | -0.2 to -0.7 | 0.241 / 73.5% | 0.654 / 58.8% | 1.614 / 42.7% | 53% |
| HydraLLM (CE + 0.2 KD, per batch) | 1x | -0.3 to -0.4 | **0.241 / 74.2%** | **0.604 / 60.8%** | 1.443 / 44.4% | 33% |
| Sandwich (4 copies, CE + 0.5 KD) | 4.3x | **+0.7 to +1.0** | 0.285 / 71.9% | 0.700 / 57.7% | **1.275 / 47.1%** | 31% |
| Nemotron, no importance reorder | 1x | ~0 | 0.380 / 68.4% | 0.939 / 53.1% | 2.340 / 34.7% | 3% (0.5: 23%) |

- Full-width prefill beats narrow-both in all four runs at every width (KL 8-12% lower; no-reorder up to 24%).
- Reordering is essential: without it KL is +45 to +58%.
- HydraLLM is best in 0.5-1; sandwich only at 0.25 and on the full point, at 4.3x cost.

**Heads vs FFN (q06-el-nemotron, w_p = 1, KL):** w_d 0.75: both 0.241, FFN only 0.183, heads only 0.181; 0.5: 0.654 /
0.631 / 0.679; 0.25: 1.614 / 1.947 / 2.549. At 0.5 the loss is the FFN width (FFN-only ~ both); keeping heads full
buys back 0.02 KL. Heads below half width are the most fragile (0.25 heads only: 25% top-1). Single-axis points
are off the training distribution (joint-trained model), so they bound, not measure, a dedicated FFN-only model.
- Matched latency (Orin 1.7B LUT, MAXN): FFN-only 0.5 is estimated ~0.70x (~30 ms/token); joint narrowing at the
  same latency interpolates to KL ~0.48 vs 0.63 measured for FFN-only, and FFN-only cannot go below ~0.55-0.65x.
  **Keep heads + FFN joint.**
- KL added per ms/token saved (HydraLLM KL, Orin 1.7B LUT 43.4 / 35.7 / 26.7 / 21.5 ms): 1 -> 0.75: 0.031;
  0.75 -> 0.5: 0.040; 0.5 -> 0.25: **0.16** (4x worse, plus 30-50% repetition loops). The knee is at 0.5.

**Narrow-decode supervision (CPU job 28813, `experiments/pilot_eval/answer_len_stats_das6.sh`):** final answers in
LLaVA-665K (Qwen3 tokens incl. <|im_end|>): median 6, mean 58; 40% <= 2 tokens, 41% >= 16, 27% >= 64. The narrow
path gets 57 supervised logits per sample on average, so starvation is not the cause of the weak narrow decode;
capacity is.

**Recipe proposal for the 1.7B elastic stage (not yet run):** M3 init (trained CLIP, one scale, N {576,144,36}) ->
importance reorder -> HydraLLM sampler, heads + FFN joint, widths {1, 0.875, 0.75, 0.625, 0.5} (0.25 dropped),
w_p = 1 only (p_uniform_narrow 0), CE + 0.2 KD. Sandwich at 1.7B would be ~4.3x the elastic stage (> 150 h on node205).

**IvI 337402 (sft_q17_m3) failed** 2026-12-17 20:52 after 1 min (it started far earlier than the 2027-02-03 estimate):
the `train_ivi.sh` data check found `ocr_vqa/images/689852649.jpg` missing. The file is missing on DAS-6 too (both
have 207566 ocr_vqa images) and the loader skips it, as every DAS-6 run did. Check relaxed to fail only on > 10
missing; resubmitted as **338369** (same arguments; the script copies the final checkpoint to DAS-6 itself), copy
job 337416 cancelled. DAS-6 28778 (1.7B dense SFT) at 75%, ~22 h left.

## 2026-12-18 (afternoon): 0.6B validation of the recipe proposal (user go-ahead)

Same as `q06-el-hydra` (init `q06-sft-m3-reord`, teacher `q06-sft-dense576`, 0.5 epoch, levels 576/144/36/9) except
the two proposed changes, so the comparison isolates them: widths {0.5, 0.625, 0.75, 0.875, 1} (0.25 dropped) and
`--p_uniform_narrow 0` (every narrow point at w_p = 1).

| Job | What | Node | Depends on |
| --- | --- | --- | --- |
| **28816** | elastic `q06-el-hydra-r2`, started 14:48, ~20 h (pilot took 20.4 h) | node206 1 x A40 | none |
| **28817** | fidelity N = 576 and 36, points 1/0.875, 1/0.75, 1/0.625, 1/0.5, 1/0.25 | A40, not node205 | afterok 28816 |
| **28818** | short-answer sweep, full point at N = 576/144/36 (`experiments/pilot_eval/q06_recipe_v2.txt`) | any GPU, not node205 | afterok 28816 |

Pass criteria: KL at 1/0.5 below q06-el-hydra's 0.604 and at 1/0.75 below 0.241; full point within 1 avg point of
q06-el-hydra (54.60 / 52.35 / 49.21). 1/0.25 is untrained here, for reference only.

## 2026-12-23: recipe validation, 1.7B Stage 1 trained, next chain queued; Gemma 3n test

Reading and decisions: [results_2026-12-23.md](results_2026-12-23.md).

**Finished since 18 December (no tracebacks, final checkpoints on DAS-6):**
- **28816** `q06-el-hydra-r2`, 20.4 h, mean train loss 1.601. **28817** fidelity N = 576 / 36. **28818** short answers.
- **28778** `q17-sft-dense576`, 61.9 h (42.9 s/step), mean train loss 1.050.
- **IvI 338369** `q17-sft-m3`, 21.5 h (14.9 s/step on 2 x RTX 6000 Ada), mean train loss 1.057; copied to DAS-6 by the job.

**r2 against its pass criteria (18 December):**

| Criterion | Result |
| --- | --- |
| KL at 1/0.5 below 0.604 | **fail**: 0.613 (paired r2 - r1 +0.008, 95% CI [+0.003, +0.014]) |
| KL at 1/0.75 below 0.241 | **fail**: 0.244 (+0.002 [-0.000, +0.005]) |
| Full point within 1 of q06-el-hydra | pass: 54.89 / 52.59 / 49.68 vs 54.60 / 52.35 / 49.21 |

r2 fidelity, KL / top-1 agreement / share of descriptions at the length cap:

| w_d (w_p = 1) | N = 576 | N = 36 |
| --- | --- | --- |
| 0.875 | 0.118 / 81.7% / 0% | 0.116 / 81.8% / 0% |
| 0.75 | 0.244 / 74.1% / 0% | 0.239 / 74.1% / 0% |
| 0.625 | 0.397 / 67.8% / 1% | 0.389 / 68.0% / 0% |
| 0.5 | 0.613 / 61.0% / 7% | 0.608 / 60.7% / 8% |
| 0.25 (untrained) | 3.691 / 17.3% / 85% | 3.874 / 16.7% / 89% |

**Code.**
- `TokenWidthController.layers` and the `fidelity.py` suffix `1.0/0.5@0-3`: narrow only a range of layers. New test
  `test_layer_range_masking`.
- `scripts/stagetest_cpu_das6.sh`: the full test suite on a CPU node, one process per file. Staged tree **54/54**
  (28825), then promoted. Staging copy: `/var/scratch/skalra/qavlm/staging_1223`.
- `experiments/main_q17/`: evaluation lists, teacher gate `pick_teacher.py`, launcher `elastic_q17_das6.sh`.
- `experiments/gemma3n/`: `nested.py` runs any published MatFormer slice of E4B in place, with different slices for
  prompt and answer; `nested_fidelity.py` is the fidelity protocol on it. `test_nested.py` 5/5 (in 28824): equal to
  standalone sliced models, and one masked pass = prefill then decode, both when narrowing and when widening.

**Submitted on DAS-6** (207 and 208 are held by another user's open shells, so evaluations go to node206):

| Job | What | Node | Depends on |
| --- | --- | --- | --- |
| 28821 | reorder `q17-sft-m3` -> `q17-sft-m3-reord` | node205 | done 15:59 |
| 28822 | fidelity of q06-el-hydra (r1) at the untrained widths 0.875 / 0.625, N = 576 and 36, teacher-forced only (`fidelity_interp/`) | node206 | none |
| 28823 | 1.7B Stage-1 short answers: dense576 at 576; m3 at 576 / 144 / 36 | node206 | none |
| 28824 | Gemma 3n: tests, download of E4B-it and E2B-it, 2-image check on CPU | fatq | none |
| 28826 | smoke: 1.7B elastic, 12 steps, 2 x A40 | node205 | none |
| **28827** | **1.7B elastic `q17-el-hydra`**: teacher gate, then 2599 steps | node205 | 28823, 28826 |
| 28828 | fidelity of q17-el-hydra, N = 576 / 36, w_d 0.75 / 0.5 / 0.25 | A40 | 28827 |
| 28829 | short answers of q17-el-hydra, full point at 576 / 144 / 36 | any but node205 | 28827 |
| 28830 | Gemma 3n phase-asymmetric fidelity, 1000 images | node206 | 28824 (`afterany`) |
| 28831 | layer sensitivity of q06-el-hydra: w_d = 0.5 in 4 layers at a time (`fidelity_layers/`) | node206 | none |

**Results the same afternoon:**
- **28822**, r1 at N = 576, KL / top-1: 0.875 (untrained) 0.163 / 78.2%; 0.75 0.241 / 74.2%; 0.625 (untrained)
  0.533 / 62.1%; 0.5 0.604 / 60.8%. r2, trained on them, has 0.118 and 0.397. Untrained in-between widths are 34 to 39%
  worse than trained ones. N = 36 still running at the time of writing.
- **28826** smoke OK: 12 steps in 8.2 min (41 s/step, so ~30 h for 2599 steps), checkpoint with trained CLIP saved
  (`checkpoints/smoke_el_q17`, can be deleted). 28827's time limit set to 80 h.
- **28824**: Gemma tests and downloads OK; the released E2B-it equals the E2B slice of E4B-it, 720/720 layer tensors.
  The 2-image run on CPU was still going at the time of writing; 28830 runs once it ends, whatever
  its result (`afterany`): CPU bf16 is slow, and 28830 repeats the weight check itself.

**Paired statistics:** new `experiments/pilot_eval/fidelity_compare.py A B`. The `samples.jsonl` files of r1 and r2 stay on
DAS-6 (`eval_logs/`, ~6 MB each); only the summaries are in git.

## 2026-12-23 (evening): 1.7B Stage-1 scores, controller headroom on the token axis, literature recipes

Reading: [results_2026-12-23.md](results_2026-12-23.md) §8; [elastic_training_literature.md](elastic_training_literature.md).

- **28823** short answers, average (GQA, POPE F1, SQA-img, TextVQA, MME-P/20): dense576 60.06; q17-sft-m3 61.15 at 576,
  59.71 at 144, 56.76 at 36. **G1 passes** (+1.10 / -0.34 / -3.29 against -1 / -2 / -5).
- **28827** `q17-el-hydra` started 21:47 on node205; gate log: `teacher = q17-sft-m3`.
- **28822** finished: r1 at N = 36, KL 0.163 / 0.239 / 0.531 / 0.601 at 0.875 / 0.75 / 0.625 / 0.5, equal to N = 576
  within 1%. The two axes are independent in r1 as well.
- **28824** finished 18:26: the 2-image CPU run of Gemma 3n works end to end. **28830** (1000 images) started 21:47 on node206.
- **Headroom analysis** (`experiments/query_headroom/`, CPU, fatq, env delvlm-eval; output
  `results/query_headroom/<run>__from_<other>.json`; 4 unit tests pass):

| Job | Run | N chosen from | State |
| --- | --- | --- | --- |
| 28832, 28833 | q06-sft-m3full | itself; q06-sft-m3 | done, first version of the script |
| **28835** | q06-sft-m3full | q06-sft-m3, with the roadmap's stable oracle | done |
| **28834** | q17-sft-m3 | q06-sft-m3full | done |

- Training-loss curves of the 0.6B elastic runs (from `trainer_state.json`): flat from about halfway for the sandwich and both
  HydraLLM-style runs. Loss per width is not logged; add it before the next elastic run.

**Submitted at 22:05 to 22:10 (user go-ahead).** Free at that time: DAS-6 node207 and node208. IvI's last free GPU went to
another user minutes earlier. hipster `--test-only`: 8 January (1 x L4), 12 March (1 x RTX 6000), so nothing was sent there.

| Job | What | Node | Depends on |
| --- | --- | --- | --- |
| 28836 | full test suite of the new trainer (`staging_1223b`) on CPU: **57/57**, then promoted | fatq | done |
| 28837 | DocVQA download (validation 5349, test 5188) | fatq | done |
| 28841 | headroom script after its extension, q17-sft-m3: same numbers as 28834 | fatq | done |
| 28831 | layer sensitivity, moved from node206 to node207 | node207 | running |
| **28838** | captions (COCO-2017 val, NoCaps val; CIDEr), q06-el-hydra, N = 576, w_p = 1, w_d 1 / 0.75 / 0.5 / 0.25 | node208 | running |
| **28839** | ChartQA and DocVQA val, q17-sft-m3 and q06-sft-m3full at N = 576 / 144 / 36 (`eval_logs/<ckpt>/docs/`) | node207 | 28831 |
| 28842 | headroom of q17-sft-m3 with all seven benchmarks (`..._docs.json`) | fatq | 28839 |
| 28840 | captions of q17-el-hydra at the four decode widths | any but node205 | 28827 |
| **28843** | **learning-rate test `q06-el-hydra-lr1e-4`**: r1's command plus `--lr 1e-4`; 12-step smoke first | node206 | 28830 (`afterany`) |
| 28844, 28845 | its fidelity (N = 576, 36) and short answers (576 / 144 / 36) | any but node205 | 28843 |
| **IvI 345843** | **length test `q06-el-hydra-2ep-lr<LR>`**: r1's command for 2 epochs; LR from `experiments/lr_length/LR` at start, else 2e-5 | ivi-cn032, 1 GPU | none; worst-case start 29 January |

- **To do when 28843 is evaluated:** write the better learning rate to `~/QueryAwareVLM/experiments/lr_length/LR` on IvI.
- Code: `train_elastic.py` logs mean CE and KD per decode width and per N every 10 steps (HydraLLM-style sampler only; it
  does not touch the sampling random numbers). New launcher `delvlm/scripts/elastic_ivi.sh`.
- 28827 runs at 50 to 55 s per step in its first 25 steps, slower than the smoke test's 41 s: 36 to 39 h instead of 30 h, within
  its 80 h limit.
