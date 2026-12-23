# Doubly Elastic VLM: Research and Execution Plan (ICCAD 2027)

Dec 8, 2026 · @Sudaksh

> **Revisions:** [8 December](plan_revision_2026-12-08.md) (PDF comments, recipe) and [10 December](plan_revision_2026-12-10.md) (inference pipeline after the Orin measurements: prefill always at full width with N per query, width elastic at decode only; N = 9 dropped, so the grid is 3 x 4; G2 and the encoder-swap rule restated; batch-1 scope). Lines changed on 10 December are marked with that revision. [23 December](results_2026-12-23.md): results so far, widths for the 1.7B run, "widening needs a re-prefill" limited to head-elastic models, the Gemma 3n test.

## Summary and recommendation

Recommendation: build one LLaVA-style VLM whose visual tokens are elastic during prefill and whose LLM width is elastic during decode, and make that split by inference phase the paper's contribution. Combining M3 and a width-elastic LLM is not enough for a paper on its own. The plan targets an ICCAD 2027 submission by 14 April 2027 and leaves the controller to the other student.

**Central claim to test.** The two axes act on different phases of inference. Visual tokens set prefill compute and KV-cache length. LLM width sets the per-token cost of decoding, which on a Jetson is limited by memory bandwidth. A model trained with *phase-asymmetric width sampling* (prefill at full width, decode at a narrower nested width that reads the full-width KV cache) should beat a uniformly narrow model at the same decode cost. It should also keep every (token budget, decode width) pair usable from one set of weights.

**What is new and what is not.** Prefill at full width with a narrower decoder reading the cache already exists for text LLMs:

- [OverFill](https://arxiv.org/abs/2508.08446) (COLM 2025) uses one pruned decoder;
- [BridgeKV](https://arxiv.org/abs/2611.11761) (November 2026) links two separate models;
- [Prefix-LM](https://arxiv.org/abs/2611.41819) (30 November 2026) gets exact cache reuse by training from scratch.

[SmartVL](https://arxiv.org/html/2607.20357) (July 2026) jointly adapts visual tokens and LLM compute in a VLM, but with input-gated prefill FLOPs, and it leaves decoding as future work. No verified work combines these in one model with shared weights: nested visual-token scales and several nested decode widths, trained so that every decode width can read a full-width cache of any visual length. Neither does any verified work measure that model on edge hardware. That combination is the contribution, and the paper must compare against OverFill-style and SmartVL-style baselines, not only M3 and HydraLLM.

**Why this framing.** It matches how a Jetson spends time: visual tokens dominate prefill, and decode is limited by memory bandwidth. It gives the controller exactly the tuple it was promised, `(N_visual, W_decode)`, with costs that can be predicted from a lookup table.

### Recommended configuration

| Item | Recommendation | Status |
| --- | --- | --- |
| Vision encoder | CLIP ViT-L/14 at 336 px, frozen, 576 patch tokens | Kept from the November plan; swap rule in Stage 0 if it dominates Jetson latency |
| Visual-token axis | M3 nested average pooling after the projector: 576, 144, 36, 9 | Kept; order corrected to match the M3 code |
| Projector | Two-layer MLP, one projector shared by every operating point | Kept; exact because the residual width never changes |
| LLM | Qwen3-1.7B (main), Qwen3-0.6B (pilots and the dense small baseline) | Changed from Qwen2.5-1.5B: 16 query and 8 KV heads nest cleanly at 25, 50, 75 and 100% |
| Width axis | Attention heads (in GQA groups) and FFN units; residual stream, embeddings and LM head stay full | Changed from HydraLLM, which also slices the residual stream; HydraLLM-style slicing becomes a baseline |
| Phase handling | Prefill at 100% by default, decode at W\_d in {25, 50, 75, 100}%; prefill always at 100% in deployment, narrow prefill only as the E2.11 ablation ([revision 2026-12-10](plan_revision_2026-12-10.md)) | New |
| Training | Three stages: projector alignment, full-capacity SFT with M3 token nesting (becomes the teacher), one joint elastic stage with sandwich sampling over tokens and decode width plus distillation from the frozen teacher | Extends the November recipe |
| Hardware | Training on DAS-6 A40s and hipster RTX 6000 Ada; evaluation on A10/L4; deployment on Jetson Orin Nano 8 GB | Kept |
| Venue | ICCAD 2027, track 1.3 AI Algorithms and Applications | New |

### What changes from the November plan

- **Kept:** the encoder, M3 pooling, the shared projector, the sandwich-plus-distillation recipe, the six benchmarks, the five-way cost reporting, the statistics protocol, the gate style and most risks.
- **Dropped from our scope:** decision points D0 to D2, the ten controller strategies, oracle-gap closure, Lagrangian labels and gate G2. They belong to the controller project. We still export the per-example sweep table it needs.
- **Changed:** the paper's main claim moves from "a controller beats fixed points" to "one frozen model serves the whole grid, and splitting the axes by phase is what makes width elasticity pay off on edge hardware". Long-answer benchmarks are added because decode width barely matters for one-word answers. Jetson measurement moves from optional to central.
- **Deferred:** Phase 2 (elastic vision encoder) is out of scope before the deadline.

### Minimum result set for a credible submission

1. The 3 x 4 grid (N in {576, 144, 36} x four decode widths; [revision 2026-12-10](plan_revision_2026-12-10.md)) on one model, each point within a stated margin of the full model, and better than independently trained models of equal cost at two or more points.
2. Prefill-wide/decode-narrow beating uniformly narrow on long-answer tasks at equal measured decode latency, with confidence intervals.
3. Measured Jetson Orin Nano latency, memory and energy per point, showing that width cuts decode time per token and tokens cut prefill time.
4. Ablations showing that joint sampling, distillation and phase-asymmetric training each matter.

## Deliverable 1: Research assessment

No verified paper offers one shared-weight VLM trained to be nested in both visual tokens and LLM width, and none chooses the decode width separately from the prefill. Every part of that design already exists somewhere: nested tokens in M3, PARCEL and MQT; a nested-width VLM in HydraLLM; joint token and LLM adaptation in SmartVL; full-width prefill with narrow decode in OverFill, BridgeKV and Prefix-LM. The paper's novelty therefore rests on making these work together in one model, and on measuring the result on edge hardware. It does not rest on any single mechanism.

### Evidence base and how it was checked

- **Code:** HydraLLM (`64c15ff`) and M3 (`ec30cd3`) as vendored in this repository. The facts below cite their files.
- **Papers:** arXiv abstract and HTML pages, plus proceedings pages, opened on 8 December 2026. Numbers come from those pages.
- **Labels:** "snippet only" marks claims seen only in search results. "Not verified" marks claims stated from memory.
- **Carried over:** the November plan's evidence tables A and B. The controller-oriented rows of table A (TALE, DAST, SelfBudgeter, and others) now matter only to the controller project.

### Prior work by category

| Category | Representative work | What is settled | What is open for us |
| --- | --- | --- | --- |
| 1. Nested and Matryoshka VLMs | M3, MQT-LLaVA, PARCEL, HydraLLM | One VLM can serve several token budgets with small loss down to about 36 tokens | No VLM is nested in both tokens and LLM width |
| 2. Visual-token compression and adaptive tokens | FastV, VisionZip, PruMerge+, OccamToken, VisionWeave, Visual Token Routing | Training-free pruning is a strong baseline at 64 to 144 tokens | Pruned sets are not nested, and a fixed LLM limits the savings |
| 3. Elastic and slimmable LLMs | MatFormer, Flextron, Sorted LLaMA, Nemotron Elastic, Star Elastic, Matryoshka LM Suites | Nested width (and depth) trained into one model, a few percent of pretraining tokens | Almost all text-only; KV-cache behaviour across widths rarely treated |
| 4. Width slicing: heads, FFN, embeddings | HydraLLM, Flextron, Minitron | FFN-only slicing gives small decode gains; full slicing gives larger gains with larger quality loss | Where to slice for a VLM whose projector must match the residual width |
| 5. Multimodal distillation | Added below with the remaining categories |  |  |
| 6. Joint training of subnetworks | Slimmable networks, Once-for-All, BigNAS, MatFormer, HydraLLM | Added below |  |
| 7. Edge VLM inference | Added below |  |  |
| 8. Systems with several elastic axes | SmartVL, AdaLLaVA + PruMerge+, Gemma 3n | Joint token and LLM gating beats either alone at equal prefill FLOPs | Decode, nesting and measured latency are all missing |

**Category 5, multimodal distillation.** Logit KL on answer tokens does most of the work. Visual-token and relation terms add 0.3 to 2 points.

- [LLaVA-KD](https://arxiv.org/abs/2410.16236) (ICCV 2025) uses forward KL on response and visual positions plus a visual self-correlation loss. It gains +3.2 on a 0.5B student and +5.3 on a 1.8B student, mostly from its staged schedule. A 7B teacher did worse than a 3 to 4B one.
- [LLaVA-MoD](https://arxiv.org/abs/2408.15881) adds preference distillation.
- [Align-KD](https://arxiv.org/abs/2412.01282) (CVPR 2025, snippet only) distils first-layer text-to-vision attention.
- **What we take:** self-distillation from our own full model (a teacher of the same size, frozen). Plus one optional visual-position KL term in ablation E3.6.

**Category 6, joint training of nested subnetworks.** Five lessons carry over.

1. Always train the smallest and largest subnet: the sandwich rule of [US-Nets](https://arxiv.org/abs/1903.05134) and [BigNAS](https://arxiv.org/abs/2003.11142).
2. Distil from the largest subnet or a frozen parent with a stop-gradient.
3. Regularise only the largest subnet.
4. Recalibrate per-width normalisation statistics, as [Slimmable networks](https://arxiv.org/abs/1812.08928) do.
5. Up-weight the largest budget to limit negative transfer. [Nemotron Elastic](https://arxiv.org/abs/2511.16664) moved from uniform to 0.5 / 0.3 / 0.2 sampling, and that raised the largest model's AIME-25 from 72.29 to 75.83.

At LLM scale, MatFormer, HydraLLM and Nemotron Elastic sample one budget per step; sandwich training is mostly from CNNs. [AlphaNet](https://arxiv.org/abs/2102.07954) reports that KL makes subnets misjudge the teacher's uncertainty and proposes an alpha-divergence instead.

**What we take:** the sandwich rule with four points per step, a frozen teacher, the largest point weighted 2x in the loss, and alpha-divergence as a low-priority ablation. Whether a four-point sandwich is affordable at 1.7B is checked in the 0.6B pilot (E2.5).

**Category 7, edge VLM inference.**

- **Device and roofline.** The [Orin Nano Super](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/) has 102 GB/s memory bandwidth and 17 FP16 TFLOPs. Decode at batch 1 is therefore limited by bandwidth: Qwen3-1.7B in fp16 (about 3.4 GB) has a ceiling of about 30 tokens/s.
- **Runtimes on Llama 3.2 1B** (a [community benchmark](https://github.com/Keval-P/jetson-llm-speed-ladder), not peer-reviewed) reach different shares of that ceiling: TensorRT Edge-LLM fp16 92%, llama.cpp fp16 71%, Hugging Face Transformers fp16 49%. Our PyTorch runtime with CUDA graphs must reach 60% or more to be credible.
- **Narrow GEMMs are not automatically faster.** [Shortened LLaMA](https://arxiv.org/abs/2402.02834) found width-pruned LLaMA-7B *slower* than dense at batch 1 on an H100, because of awkward matrix sizes. [AmoebaLLM](https://arxiv.org/abs/2411.10606) saw width and depth cuts matter equally under TensorRT-LLM on an Orin NX, but depth matter more under MLC and PyTorch. Our widths are whole multiples of 128 dims, which avoids the first problem; the week 2 microbenchmark tests the second.
- **Runtime switching.** TensorRT refit changes weight values only: "new weights must have the same count, data type, and layout" ([docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/refitting-engines.html)). So TensorRT cannot switch width without one engine per width. No released runtime switches Gemma 3n or Nemotron Elastic subnets.
- **Closest edge papers.** [SHARD](https://arxiv.org/abs/2612.11081) (ASP-DAC 2027) switches nested ViT subnetworks on an Orin with incremental parameter loading. It reports up to 2x speed-up and 65% less energy, and it is the closest venue-style neighbour. [MobileVLM V2](https://arxiv.org/abs/2402.03766) reports 51.6 tokens/s for 1.7B at 4-bit on an AGX Orin.
- **Gap.** We found no measured switching study for an elastic LLM or VLM on an Orin Nano.

**Small dense VLMs for context** (not trained by us):

| Model | MMBench / TextVQA |
| --- | --- |
| InternVL3-1B and 2B | 69.9 / 74.1 and 78.6 / 77.0 |
| SmolVLM2-2.2B | TextVQA 73.2 |
| TinyLLaVA 1.5B | TextVQA 51.7 |
| MobileVLM V2 1.7B | 57.7 / 52.1 |

Our LLaVA-1.5-recipe model will sit near TinyLLaVA and MobileVLM, not InternVL3, because its data is much smaller. The paper must present it as a controlled testbed, not as state of the art.

**Category 2 numbers for the token baselines** (from the [VisionZip paper](https://arxiv.org/abs/2412.04467), LLaVA-1.5-7B, share of full performance kept):

| Method | At 64 tokens | At 128 tokens |
| --- | --- | --- |
| VisionZip | 94.2% | 97.6% |
| SparseVLM | 86.1% | 93.9% |
| FastV | 69.0% | 77.8% |

The M3-trained token axis must beat VisionZip on our backbone at matched measured latency.

### Key papers in detail

| Paper | Elastic axes and mechanism | Weights and training | Verified results | Code and checkpoints | Limitations relevant to us |
| --- | --- | --- | --- | --- | --- |
| [M3](https://arxiv.org/abs/2405.17430), Cai et al., ICLR 2025 | Visual tokens. Average pooling of the projected 24 x 24 CLIP-L/336 grid to 576, 144, 36, 9 and 1 | Shared. Every scale runs on every sample and the losses are averaged (`llava_llama.py:155-175`). One epoch of LLaVA-665K from LLaVA-1.5-7B. **The vision tower is unfrozen** at 2e-5 (`train.py:955-964`) | LLaVA-1.5-M3 MMBench 65.9 / 66.4 / 64.8 / 63.1 / 59.5 at 576 / 144 / 36 / 9 / 1 tokens; GQA 61.9 to 52.6. The oracle reaches MMBench 74.35 with 8.9 tokens on average (LLaVA-NeXT-M3) | Code in this repo; `mucai/llava-v1.5-7b-m3` and `mucai/llava-next-vicuna-7b-m3` | No predictor of the needed scale; LLM fixed |
| [PARCEL](https://arxiv.org/abs/2605.30126), Kuzucu et al., May 2026 preprint | Visual tokens at 256 / 64 / 16, from pooled anchors plus learned queries with nested dropout | Shared, trained. PaliGemma-2 3B | Mean over 27 benchmarks: 70.4 / 70.1 / 64.8 against M3 67.6 / 66.5 / 63.9 | Not found | Extra resampler; LLM fixed |
| [MQT-LLaVA](https://arxiv.org/abs/2405.19315), Hu et al. | Visual tokens: up to 256 latent queries, random m at training | Shared | Matches LLaVA-1.5 at 256 or fewer tokens; at 16 tokens, about 8x fewer TFLOPs for -2.4 MMBench | [GitHub](https://github.com/gordonhu608/MQT-LLaVA) | Venue not verified |
| [HydraLLM](https://arxiv.org/abs/2610.23455), Kemme et al., BabyLM at EMNLP 2026 | LLM width. k of 4 heads sets the attention, FFN, **residual**, embedding, LM-head and projector widths together | Shared. Reorder by importance, then sample **one** width per step (no sandwich). Distillation from Gemma 3 4B (tau 2, weight 0.2). Three VLM stages: align 500 steps, joint 2,500 steps, full 2,500 steps | COCO CLIPScore 62.6 / 66.9 / 68.6 / 69.6 at 25 to 100%; MMMU near chance; decode +75% at 25% width but prefill only about +10% (llama.cpp) | [Code](https://github.com/tuhh-ncps/hydrallm) in this repo; no checkpoints | 270M decoder; MQA, so KV never shrinks; one width for prefill and decode; strided column slices; `verify_slicing.py` prints shapes but checks no numbers |
| [MatFormer](https://arxiv.org/abs/2310.07707), Devvrit et al., NeurIPS 2024 | FFN width, 4 granularities, Mix'n'Match per layer | Shared; one granularity per step; 2.58x training FLOPs per token | 850M model gives 582M to 850M submodels; speculative decoding with a shared attention cache 1.16x | Project page only | FFN only, so small decode gains |
| [Flextron](https://arxiv.org/abs/2406.10260), Cai et al., ICML 2024 | MLP neurons and heads, 4 choices per layer; static or input-adaptive router | Shared; converted with 4.5 to 7.5% of pretraining tokens | Llama2-7B average 69.2, 0.5x 61.3 (static) / 61.8 (dynamic); TensorRT-LLM A100 9.64 s to 4.91 s for 512 tokens | No official code | KV cache across widths not discussed; text only |
| [Gemma 3n](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/), Google 2025 | FFN width per layer and layer skipping; E2B inside E4B | Shared, trained by Google; points in between are sliced | Two trained points; MobileNet-V5 encoder | Open weights; MatFormer Lab | Runtime switching between E2B and E4B "not part of today's launched implementations"; no 2026 update found |
| [AdaLLaVA](https://arxiv.org/abs/2503.10905), Xu et al., ICCV 2025 | LLM blocks or heads and MLP groups chosen by a scheduler given a latency token | Shared; LLaVA stage-2 recipe with sampled budgets | VQAv2 78.4 / 77.1 / 75.0 at 100 / 85 / 60% prefill FLOPs; prefill 81 to 49 ms | Project page | Prefill only; plan fixed for all output tokens; FLOPs as the latency proxy |
| [SmartVL](https://arxiv.org/html/2607.20357), Wang et al., July 2026 preprint | Token keep or drop plus layer and head-group gating with one budget | Shared, trained end to end on LLaVA-1.5-7B/13B | VQAv2 74.4 against AdaLLaVA 67.9, and TextVQA 54.1 against 29.8, at 50% FLOPs | Not found | **Closest competitor.** Gated, not nested; prefill FLOPs only; decode left as future work; no hardware latency |
| [OverFill](https://arxiv.org/abs/2508.08446), Kim et al., COLM 2025 | Full model prefills; a width-pruned dense decoder (heads kept) decodes from its cache | Two models: the full one frozen, the decoder trained on 212M tokens | Llama-3.2-3B to 1B decoder: GSM8K 59.2 against 45.4 for the standalone pruned model | [GitHub](https://github.com/friendshipkim/overfill) | One fixed pair; text only; extra stored decoder |
| [BridgeKV](https://arxiv.org/abs/2611.11761), November 2026 preprint | Large-model prefill, separate small-model decode, learned KV translator | Two frozen models plus translator and LoRA | 8B to 1B: 3.0x faster on one A40, up to 80% of the gap closed | Not found | Text only; two models |
| [Prefix-LM](https://arxiv.org/abs/2611.41819), Zaccone et al., 30 November 2026 preprint | Block-triangular weights make narrow activations and KV exact prefixes of the full model's | Trained from scratch with hierarchical self-distillation | "Switching budgets during decoding never invalidates existing cache entries" | Not found | Needs pretraining from scratch; text only. Our main threat on the decode-width claim |
| [Star Elastic](https://arxiv.org/abs/2605.07182), NVIDIA, May 2026 | Nested submodels of a 30B model; different submodels for the thinking and answering phases | Shared; 160B tokens | Up to +16% accuracy and 1.9x lower latency (abstract) | Checkpoints announced | Phase split is thinking against answering, not prefill against decode; text only |

### The research gap, stated narrowly

We found no work that does all four of the following:

1. Nests visual tokens and LLM width in **one** set of VLM weights.
2. Trains several nested decode widths to read a full-width KV cache of variable visual length.
3. Measures the resulting grid as latency, memory and energy on an edge device.
4. Compares that with independently trained and two-model baselines.

This search covered about 40 targeted queries, not a systematic review. Prefix-LM and BridgeKV appeared in the last four weeks, and SmartVL's authors name decoding as their next step. **Re-run the search every two weeks until submission.**

### Candidate contributions, ranked

| Rank | Contribution | Novelty | Difficulty | Feasibility by April | Role in the paper |
| --- | --- | --- | --- | --- | --- |
| 1 | **C. Nested decode width reading a full-width multimodal cache**, at several widths in one model | Moderate. It extends OverFill and Prefix-LM to multi-width, shared-weight, multimodal and pretrained conversion | High: masked training, equivalence tests, runtime | Moderate | Core method |
| 2 | **B. Joint training that keeps the token x width grid usable**: sandwich sampling over both axes plus self-distillation | Moderate. Sandwich and in-place distillation are known, but not over a token x phase-width space | Moderate | High | Core method |
| 3 | **E. Edge deployment with predictable per-point latency, memory and energy** | Moderate for ICCAD. SmartVL, AdaLLaVA and HydraLLM report FLOPs or desktop throughput only | Moderate | High; the team knows the Orin Nano | Core evaluation and ICCAD fit |
| 4 | **D. Training that targets the interaction between token compression and width** | High if the interaction is real, none if the axes are separable | High | Uncertain until week 9 | Promoted only if H3b holds |
| 5 | **A. A doubly elastic VLM** as an artifact | Low on its own: a combination | Low to moderate | High | The released model, not a claim |

**Minimum result set.** These are the four results listed in the Summary. Without result 2 (asymmetric beats uniform) and the OverFill comparison, the paper is a combination of known parts and should be repositioned as a systems and characterization paper (contributions A plus E).

### Answers to the twelve architectural questions

1. **Token mechanism.** Use M3 average pooling after the projector.
   - It is parameter-free, exactly nested, costs nothing at inference, and its code is in this repo.
   - PARCEL is about 3 points better at 64 to 256 tokens on PaliGemma-2, but adds a resampler, has no verified code, and was never tested with an elastic LLM.
   - Fallback: if G1 fails at 36 tokens on TextVQA, try an MQT-style query resampler, which has released code.
2. **Encoder frozen?** Yes, with all elasticity after the encoder output.
   - M3 actually unfroze the encoder, so our token-only model is not identical to M3's recipe; state this.
   - Freezing keeps the encoder shared and cheap to train, and it keeps the encoder cost constant across points.
   - The encoder's share of Jetson latency is measured in week 2, and the swap rule in Stage 0 applies.
3. **Can the HydraLLM recipe transfer directly?** No.
   - **Reusable:** the importance metrics and reordering code, the KD loss, EMA, the trainer skeleton, and the three-stage idea.
   - **Needs a new method:** HydraLLM slices the residual stream, so parameters shrink as w squared. It samples one width per step with no sandwich, distils from an external 4B model, and has no notion of separate prefill and decode widths. It uses MQA, so the KV cache never shrinks, and it supports only Gemma 3.
   - Its multimodal alignment needs a projector that follows the width. Ours does not, because the residual stays full.
4. **Which dimensions are elastic?** Attention heads in whole GQA groups, and FFN units. Embeddings, residual, norms and LM head stay full.
   - The cost: the tied LM head (about 0.31B of 1.72B parameters) is read at every decode step.
   - Upper-bound decode speed-ups are therefore about 1.25x, 1.7x and 2.6x at 75, 50 and 25% width.
   - HydraLLM-style residual slicing is ablation E2.4. It must beat these numbers by enough to justify its quality loss.
5. **KV-cache behaviour.**
   - Prefill writes all 8 KV groups. A decode token writes groups 1 to 8w\_d.
   - Narrowing during decoding is free. Widening needs the generated tokens re-prefilled, so it is unsupported in interface v1.
   - After prefill, groups above 8w\_d can be freed. Qwen3-1.7B stores about 112 KiB per token at full width: about 70 MiB for 576 visual plus 64 text tokens, and about 18 MiB at 25%.
   - That is small next to 3.4 GB of fp16 weights. The KV saving therefore matters for batching, several images or long contexts, not single-request latency. The paper must say so.
6. **Joint or staged?** Staged: projector alignment, then token-nested SFT (which also yields the teacher), then one joint elastic stage. Experiments E3.3 and E3.4 test whether joint sampling in the last stage is needed.
7. **Do the axes interact?** Unknown, and it is the measurable scientific question.
   - Two plausible directions: fewer tokens pack more information into each token, which may need more decode capacity; or a full-width prefill may shield decode from the token loss.
   - Measured with the interaction term I(N, w) and a per-example logistic model (Stage 3).
8. **Shared projector?** Yes. It is exact because the residual width never changes. Per-width norm gain offsets (E3.7) test whether light per-point calibration helps.
9. **Jetson without custom kernels?** Probably yes.
   - With contiguous weight blocks, cuBLAS GEMM and GEMV on views, and one CUDA graph per point, nothing beyond stock PyTorch is needed.
   - The risk is poor GPU use at 25% width, where the matrices are small.
   - HydraLLM's +75% decode speed at 25% width (llama.cpp, desktop GPU) suggests real gains. The week 2 microbenchmark decides.
10. **Smallest convincing set-up.**
    - Qwen3-0.6B shows that the mechanics work. Qwen3-1.7B carries the claims, with 0.6B also serving as the dense small baseline.
    - The grid is 3 token scales x 4 decode widths = 12 points ([revision 2026-12-10](plan_revision_2026-12-10.md): N = 9 dropped). Uniform-narrow points are a training baseline, not a deployed knob. 3 x 3 is the floor.
11. **Separating prefill width from decode width in experiments.**
    - Compare uniform-trained (E2.1), asymmetric-trained (E2.2) and uniform-trained-run-asymmetric (E2.3) at the same decode widths.
    - Use the long-answer benchmarks.
    - Report prefill ms and decode ms per token separately, sweeping `max_new_tokens`.
    - State that the first answer token always comes from the prefill pass.
12. **The most convincing baselines.**
    - Independently trained models of the same architecture at two points, plus a dense Qwen3-0.6B VLM.
    - The token-only and width-only models from the same pipeline.
    - An OverFill-style separate decoder.
    - The Prefix-LM masking policy.
    - Training-free token pruning (VisionZip, FastV) on the reference.
    - HydraLLM-style residual slicing.
    - SmartVL and AdaLLaVA numbers, cited where the benchmarks overlap.
    - The "M3 + HydraLLM" composition corresponds to E3.4: width trained at full tokens only.

## Deliverable 2: Experimental roadmap

The roadmap has six stages, and each ends in a gate with a numeric criterion. The costly 1.7B runs come only after a matching 0.6B pilot has passed the same gate. Jetson latency is measured in week 2 with random weights, because speed does not depend on training, and that removes the largest systems risk before any GPU-days are spent.

### Notation and model definition

An operating point is c = (N, w\_p, w\_d): N visual tokens in {576, 144, 36}, prefill width w\_p and decode width w\_d in {0.25, 0.5, 0.75, 1}, with w\_d <= w\_p. The controller interface is (N, w\_d) with w\_p = 1. **Deployment always prefills at full width** ([revision 2026-12-10](plan_revision_2026-12-10.md)): N is chosen per query and is the prefill (TTFT) knob; w\_d is the decode knob and may only step down during a request. Uniform points (w\_p = w\_d) are trained only as the E2.1 baseline and the E2.11 ablation; they become an exposed knob only if E2.11 adopts them. N = 9 was dropped: on the Orin it saves 15 ms of TTFT over N = 36 and nothing for answers of 16 tokens or more.

For Qwen3-1.7B (16 query heads, 8 KV heads, head dimension 128, FFN size 6144, 28 layers), width w keeps the first 16w query heads, the first 8w KV heads, so GQA groups stay whole, and the first 6144w FFN units after importance reordering. The residual stream (2048), embeddings, norms and LM head stay full width. These config values come from memory of the public model card; confirm them in week 1.

Token t runs at width w\_t: w\_p for image and prompt tokens, w\_d for generated tokens. The FFN and attention of layer l are:

```latex
\mathrm{FFN}_{w}(x) = W_{\mathrm{down}}[:, :m_w]\,\big(\sigma(W_{\mathrm{gate}}[:m_w]\,x)\odot W_{\mathrm{up}}[:m_w]\,x\big), \qquad m_w = w\,d_{\mathrm{ff}}
```

```latex
\mathrm{Attn}(x_t) = \sum_{h=1}^{w_t n_q} W_O^{h}\,\mathrm{softmax}\!\Big(\tfrac{q_t^{h}\,(K^{g(h)}_{\le t})^{\top}}{\sqrt{d_h}}\Big) V^{g(h)}_{\le t}, \qquad g(h) = \lceil h\,n_{kv}/n_q \rceil
```

Prefill tokens write all 8 KV groups to the cache. A decode token writes only groups 1 to 8w\_d, and later decode tokens read only those, so the cache stays consistent as long as w\_d never increases during a request. Training reproduces this exactly in one teacher-forced pass by masking heads and FFN units per token. That masked pass is checked against sliced prefill-plus-decode inference with a logit equivalence test before any training run.

The elastic objective, with S\_t the set of points sampled at step t and T the frozen full-capacity teacher at (576, 1, 1):

```latex
\mathcal{L}(\theta) = \frac{1}{|S_t|}\sum_{c \in S_t}\Big[\mathrm{CE}\big(y \mid f_\theta(x; c)\big) + \beta\,\tau^{2}\,\mathrm{KL}\big(p^{\tau}_{T}(\cdot \mid x)\,\|\,p^{\tau}_{\theta}(\cdot \mid x; c)\big)\Big]
```

The KL term covers answer tokens only. Starting values: tau = 2 and beta = 0.5, against HydraLLM's 0.2 with an external teacher. S\_t always contains the largest point and the smallest point (the sandwich rule) plus two random points. A random point uses w\_p = 1 with probability 0.75 and w\_p = w\_d otherwise. ([revision 2026-12-10](plan_revision_2026-12-10.md): for the 1.7B main run w\_p = 1 always, i.e. `--p_uniform_narrow 0`, unless E2.11 adopts narrow prefill; the 0.6B pilots keep 0.25.)

### Stage 0: baseline selection and reproduction (weeks 1 to 4)

**Objective.** Fix the backbone, get a full-capacity reference VLM trained on the same data as every elastic variant, and measure what width slicing buys on a Jetson before training anything.

| Starting option | What it gives | Cost to a usable grid | Verdict |
| --- | --- | --- | --- |
| Pretrained LLM (Qwen3-1.7B) in a LLaVA-1.5 recipe, then elastic training | Clean control of the data; the reference and every elastic model share data; well-known recipe | About 100 A40-hours for the reference, then the elastic stages | **Chosen** |
| Convert an existing LLM with the HydraLLM code (Gemma 3 270M or 1B) | Working slicing, reordering and training code in this repo | Low, but Gemma 3 has 1 KV head (KV cannot shrink with width), a 262k vocabulary, residual slicing, and HydraLLM's own reported quality is weak | Reuse code and metrics, not the backbone |
| Start from an existing width-elastic LLM (Gemma 3n E4B/E2B) | Two trained nested FFN points | Has no visual-token nesting and needs its own runtime; only 2 trained points; licence to check | Literature baseline only |
| Adapt an existing small VLM (e.g. LLaVA-OneVision-0.5B, SmolVLM) | Skips projector alignment | Data and recipe differ from our elastic runs, so the reference would not be a fair control | Rejected for the main line |

**Tasks.**

1. Set up the environment, pin versions, download LCS-558K, LLaVA-665K and the evaluation sets. Check the Qwen3, CLIP and dataset licences.
2. **Jetson microbenchmark (no training).** Build Qwen3-1.7B and 0.6B with random weights in the sliced runtime. Measure prefill time at 9 to 576 visual tokens and decode ms per token at the four widths on the Orin Nano. Do it in fp16 with CUDA graphs, at the fixed `nvpmodel` mode with `jetson_clocks`. Also measure CLIP ViT-L/336 encoder time.
3. Train the reference: projector alignment on LCS-558K (LLM frozen), then SFT on LLaVA-665K at 576 tokens. Do this for 0.6B first, then 1.7B.
4. Check the evaluation harness. Evaluate the released `mucai/llava-v1.5-7b-m3` at its five scales on MMBench and TextVQA against M3's reported numbers. That costs about 6 A40-hours.

**Outputs.** The backbone decision record, the reference checkpoints and scores, the Jetson cost table for an untrained model, and the frozen evaluation protocol.

**Gate G0.**

- The reference VLM reaches the published LLaVA-1.5-recipe scores for a model of similar size, within 2 points on average; take the numbers from TinyLLaVA-class papers in week 1.
- The harness reproduces M3-7B within 1 point.
- **Systems criterion:** on the Orin Nano, decode at w = 0.5 takes 0.70 or less of full-width time per token.
- **If the systems criterion fails:** the width axis gives no real speed-up at batch 1, so fix the runtime first (contiguous weight layout, CUDA graphs) before training.
- **Encoder swap:** if the CLIP encoder exceeds 35% of end-to-end latency at (36 tokens, w = 0.5), switch to an encoder with a 24 x 24 grid that is about four times cheaper, such as SigLIP 2 B/16 at 384 px, before training.
- **Outcome ([revision 2026-12-10](plan_revision_2026-12-10.md)):** systems criterion PASS, 0.61 in the real runtime. CLIP is 50% of a 1-token request at (36, 0.5) but 13% at 16 tokens and 4% at 64, so there is no swap before training. The rule is re-evaluated on the benchmarks' answer-length mix once the trained model exists; encoder priority as in the revision, §6.

### Stage 1: visual-token elasticity (weeks 4 to 6)

**Hypothesis H1.** M3-style training on all scales costs at most 1 point at 576 tokens and loses gracefully below. It clearly beats pooling a model that was never trained on pooled tokens.

**Main run.** SFT on 665K starting from the aligned projector, computing all four scales on every sample with the mean loss. This is M3's own scheme (`llava_llama.py:155-175`), dropping the 1-token scale. The result is the token-only model and the start point for Stage 3.

| Exp. | Comparison | Scale | Priority |
| --- | --- | --- | --- |
| E1.1 | Pooling after the projector (M3 code) against before it | 0.6B | High |
| E1.2 | All scales per sample against one random scale per step (about 2x cheaper) | 0.6B | High; decides Stage 3 cost |
| E1.3 | Pooling the reference without M3 training, the zero-shot control | 1.7B, evaluation only | High, free |
| E1.4 | Training-free reduction on the reference: VisionZip and FastV at the same N | 1.7B, evaluation only | High, free |
| E1.5 | A learned scale-indicator embedding added to pooled tokens | 0.6B | Low |

**Gate G1.** Against the reference, the token-only model is within 1 point at 576, 2 points at 144, and 5 points at 36, averaged over the short-answer benchmarks. The 9-token point is dropped from the grid on systems grounds ([revision 2026-12-10](plan_revision_2026-12-10.md)); it is still evaluated once here, since the M3 SFT runs train it.

### Stage 2: LLM width elasticity (weeks 4 to 8, on 0.6B first)

**Hypotheses.**

- **H2a:** sandwich training with self-distillation keeps w = 0.75 within 2 points and w = 0.5 within 5 points of full width at N = 576.
- **H2b, the core one:** at the same decode width, prefill-wide/decode-narrow beats uniform-narrow on long-answer tasks, and needs phase-asymmetric training, because a uniformly trained model used asymmetrically without that training falls behind.

**Implementation.**

- Port the HydraLLM ideas to Qwen3: weight-view slicing, GQA-group head ranking, and the `cett_normalized` and magnitude importance metrics from `sorting_llm/`.
- Store `o_proj` and `down_proj` transposed, so every slice is a contiguous block. HydraLLM's column slices are strided.
- Add the per-token width masks for training and the equivalence test.

| Exp. | Comparison | Scale | Priority |
| --- | --- | --- | --- |
| E2.1 | Uniform width training (w\_p = w\_d), the width-only model, the HydraLLM analogue | 1.7B, N = 576 | Required baseline |
| E2.2 | Phase-asymmetric training | 1.7B, N = 576 | Required; tests H2b |
| E2.3 | E2.1 run asymmetrically without asymmetric training | Evaluation only | Required; shows training is needed |
| E2.4 | HydraLLM-style residual slicing against heads plus FFN only | 0.6B | High |
| E2.5 | Sandwich against HydraLLM's one-width-per-step sampler | 0.6B | High (mandatory ablation) |
| E2.6 | Self-distillation against none, and against an external larger teacher (Qwen3-4B text) | 0.6B | High (mandatory) |
| E2.7 | Importance reordering against the original order | 0.6B | High (mandatory) |
| E2.8 | Three widths {0.5, 0.75, 1} against four | 0.6B | Medium |

**Prior-work baselines for Stage 2, both required.**

- **E2.9, OverFill-style.** A separate 50%-width decoder trained only on answer tokens against the frozen full model's cache, following [OverFill](https://arxiv.org/abs/2508.08446). Our nested model must match it at that point while storing one model instead of two. Run at 1.7B, N = 576.
- **E2.10, Prefix-LM masking policy.** Apply the [Prefix-LM](https://arxiv.org/abs/2611.41819) masking policy to our model with no asymmetric training. This tests whether exactness by construction is needed, or whether training is enough. Evaluation only.

**Gate G2.**

- H2a holds at 1.7B.
- H2b holds: asymmetric beats uniform at w\_d = 0.5 on the long-answer group, with a paired-bootstrap 95% interval that excludes zero.
- The 25% point matches or beats the dense Qwen3-0.6B VLM on accuracy. Otherwise it is dropped openly. ([revision 2026-12-10](plan_revision_2026-12-10.md): in the runtime the dense 0.6B decodes faster, 18.9 vs 21.5 ms/token, so a latency-matched comparison cannot be won on speed; the two cannot both be resident in 8 GB.)
- **If H2b fails:** the paper falls back to contributions A, B and E, and phase asymmetry is reported as a negative ablation.

### Stage 3: joint two-axis elasticity (weeks 7 to 11)

**Hypotheses.**

- **H3a:** one jointly trained model matches the token-only model at w = 1 and the width-only model at N = 576, each within 1 point.
- **H3b:** the axes interact; quality loss from narrow decode is larger at small N. If true, that motivates joint training.
- **H3c:** the doubly elastic model's grid points are at least as good as independently trained models of the same cost.

**Main run.** Start from the Stage 1 token-only checkpoint. Run the joint elastic objective above for about 0.5 epoch of 665K, with 4 sampled points per step and distillation from the frozen reference. This is the single expensive run of the project, so the 0.6B pilot must pass G2 first.

**Interaction measure.** For accuracy A on a benchmark, with full values at (576, 1):

```latex
I(N, w) = A(N, w) - A(N, 1) - A(576, w) + A(576, 1)
```

I below zero means the two losses compound. Report I with paired bootstrap intervals for all 9 reduced points. Confirm it with a per-example logistic model, correct \~ log N + w + log N x w.

| Exp. | Comparison | Scale | Priority |
| --- | --- | --- | --- |
| E3.1 | Full 3 x 4 grid, plus the uniform-narrow points as a baseline | 1.7B, main model | Required |
| E3.2 | Independently trained models: the sliced 50% and 25% architectures trained alone with M3 tokens, plus the dense Qwen3-0.6B M3 VLM | 1.7B-derived, three runs | Required (central fairness baseline) |
| E3.3 | Joint sampling against independent sampling (each step varies one axis, the other at maximum) | 0.6B, then confirmed at 1.7B if the gap exceeds 1 point | Required |
| E3.4 | Sequential: width training at N = 576 only on top of the token model, no joint sampling | 0.6B | High |
| E3.5 | Teacher at (576, 1) against teacher at the same N, full width | 0.6B | High; tests whether the teacher should carry visual detail |
| E3.6 | Cross-scale consistency: none, KL to the same width at N = 576, or hidden-state MSE on the last answer position | 0.6B | Medium |
| E3.7 | Per-width norm gain offsets (about 0.1M parameters) against fully shared norms | 0.6B | Medium |
| E3.8 | Grid density: 3 x 3 against 3 x 4 | 0.6B | Low |

**Gate G3.**

- H3a holds.
- The doubly elastic model is within the bootstrap interval of, or better than, the independent models at two or more of three representative points.
- The full point is within 1 point of the reference.
- **If H3c fails clearly:** the paper must say that weight sharing costs accuracy, and argue from the storage and switching savings instead.

### Stage 4: edge inference and runtime (weeks 2 to 3, then 10 to 13)

**Runtime.** PyTorch on JetPack 6 with:

- one weight copy in fp16;
- per-width slices taken as zero-copy views (the HF layout is as fast as a transposed contiguous one, so no special layout is needed);
- a static KV cache allocated at full size, with per-width views;
- one CUDA graph per (N, w\_d) for decode, captured at load time;
- prefill always at full width, with one graph per N.

**Status ([revision 2026-12-10](plan_revision_2026-12-10.md)):** built and measured with random weights (`experiments/orin/elastic_runtime.py`, exact against the training path). Resident set: encoder + 3 prefill + 12 decode graphs. All (N, w\_p) prefill graphs on top of these do not fit in 8 GB. Full-width decode reaches 82 GB/s (80% of peak).

Switching operating point means choosing different views and graphs. Nothing is copied or reloaded. TensorRT-LLM with one engine per width is profiled as a comparison for speed and for its four-fold storage cost, not as the main runtime.

**Measurement protocol.**

- Batch size 1, 20 warm-up requests, 200 timed requests per point, greedy decoding.
- A fixed `max_new_tokens` sweep: 1, 16, 64 and 256.
- `torch.cuda.synchronize` timing per stage, reported as median and p95.
- Peak memory from the allocator.
- KV bytes computed analytically and checked against the allocator.
- Energy from the module input rail (`VDD_IN`) sampled with `tegrastats` or `jtop`, idle power subtracted, integrated per request over 200-request windows, and reported as approximate.
- Repeat on an A10 and an A40 so the frontier can be compared across devices.

| Exp. | Question | Output |
| --- | --- | --- |
| E4.1 | Do FLOP cuts become latency cuts? | Measured against analytic speed-up per phase and point |
| E4.2 | Switching overhead | Time to change point between requests, and to narrow during decode |
| E4.3 | KV memory | Bytes per request at each (N, w\_d), and the maximum batch size or context that fits in 8 GB |
| E4.4 | Predictability | The lookup-table latency model T = T\_enc + T\_pre(N, w\_p) + n x T\_dec(N, w\_d); report its p95 error on held-out requests |
| E4.5 | Optional: INT4 weight-only | Only if fp16 shows that memory bandwidth limits decode, and only after the main results |

**Gate G4.**

- Decode per token at w\_d = 0.5 is 0.70 or less of full width, and at 0.25 it is 0.50 or less, on the Orin Nano.
- Switching costs less than 1 ms.
- The latency model's p95 error is under 10%.
- **Status ([revision 2026-12-10](plan_revision_2026-12-10.md)):** met on random weights: 0.61 and 0.49; switching 0.26 µs; p95 error 0.25%. Width claims are scoped to batch 1: at B = 2 to 4 the middle widths lose their speed-up.

### Stage 5: controller integration (weeks 6 and 12 to 13)

The interface contract is frozen in week 6, before the controller code arrives. It is tested with a stub controller and taken over by the real one when it lands. The contract is specified in Deliverable 4 under "Controller interface contract". We supply a profiled cost table and a validation-set quality table per point. The model is never retrained for the controller.

### Evaluation protocol

Two benchmark groups are needed, because decode width cannot matter for one-word answers. With full-width prefill, the first answer token is produced by the prefill pass itself.

| Group | Benchmarks | Metric | Why |
| --- | --- | --- | --- |
| Short answer | VQAv2 (lite subset), GQA test-dev, TextVQA val, POPE, MMBench-en dev | Standard accuracy and F1 | Kept from the November plan; covers the token axis and hallucination |
| Long answer | COCO captions (Karpathy test) and NoCaps val, ChartQA with chain-of-thought prompting, MathVista testmini with chain of thought, MMMU val | CIDEr; relaxed accuracy; rule-based answer extraction | Decode width matters only here |
| Fidelity | 1,000 open-ended prompts (detailed description, LLaVA-Bench style) | Token-level KL and ROUGE-L against the full model's output | A cheap, judge-free measure of decode quality |

MathVista and MMMU are included even though a 1.7B model scores low. They are the only tasks where reasoning length, and so decode width, is large. The statistics protocol is the November plan's: paired bootstrap with 10,000 resamples, McNemar tests, five latency repeats, and one seed for the expensive training runs, stated as a limitation. On top of that, the 0.6B pilots that drive decisions are run with two seeds.

The drawn roadmap with gates is in Deliverable 4.

## Deliverable 3: Paper outline for ICCAD 2027

The paper should sell one trained artifact and one method idea, backed by hard edge measurements.

- **Artifact:** a frozen VLM that serves 16 (visual tokens, decode width) points from one copy of its weights.
- **Method idea:** phase-asymmetric nested training, which lets narrow decoders read a full-width multimodal cache.
- **Measurements:** on the Jetson Orin Nano.

Track 1.3 lists "AI algorithms and applications on edge or in the cloud" and "for embedded, CPS, IoT systems", which fits this work directly ([ICCAD 2026 call](https://iccad.com/2026/authors/call-for-papers)). Track 1.2 (embedded systems and runtimes) is the alternative if the runtime becomes the main contribution.

### Venue constraints that shape the paper

| Item | Value | Source and status |
| --- | --- | --- |
| Deadlines | 2026 cycle: abstract 7 April, paper 14 April. 2027 dates not yet announced | [2026 call](https://iccad.com/2026/authors/call-for-papers); check the 2027 call when it appears |
| Length at submission | 8 pages including figures, plus 1 page of references, double column | [2025 author rules](https://2025.iccad.com/authors/initial-author-information); 2026 not stated |
| Review | Double-blind; cite your own work in the third person; arXiv preprints allowed | 2025 rules |
| Camera-ready | 6 pages plus 1 of references, up to 2 extra pages at $150 each; ACM template | [2026 final instructions](https://iccad.com/2026/final-author-instructions) |
| Acceptance rate | 24.7% in 2025 | Snippet only |

So the submission can use 8 pages, but an accepted paper must fit 6 pages, or pay for 2 more. Write for 8 and mark in advance which 2 pages move to an appendix or are cut. If any author of the paper is also an author of HydraLLM, cite HydraLLM in the third person.

**Working title.** "One Model, Many Budgets: A Doubly Elastic Vision-Language Model with Phase-Asymmetric Width for Edge Inference." The provisional title in the brief is fine as a subtitle. Do not put "query-aware" in the title: the controller is not ours.

### Draft abstract (numbers are placeholders)

Vision-language models on edge devices must trade accuracy for latency, yet a deployed model usually offers a single operating point. We present a single VLM in which the visual-token budget and the LLM decode width are chosen per request, from a 3 x 4 grid, without reloading weights. Visual tokens are nested by multi-scale pooling and set prefill cost. Attention heads and FFN units are nested and set decode cost, which dominates batch-1 latency on memory-bound edge GPUs. The main difficulty is that a narrow decoder must read a key-value cache written at full width over a variable number of visual tokens. We train for this with phase-asymmetric width sampling, a masked single-pass objective that matches sliced inference exactly, combined with sandwich sampling over both axes and self-distillation. One Qwen3-1.7B-based model stays within \[x\] points of its full configuration down to \[N, w\]. It matches or beats independently trained models of equal cost at \[k\] of \[m\] points, and it matches a separately stored narrow decoder while storing one model instead of two. On a Jetson Orin Nano, its operating points span \[a\] to \[b\] ms and \[c\] to \[d\] J per request, and a lookup table predicts latency within \[e\]%.

### Section plan (8 pages)

| Section | Pages | Main message | Content | Figures and tables | Evidence needed |
| --- | --- | --- | --- | --- | --- |
| 1. Introduction | 1.0 | Edge VLMs need several operating points; tokens and width act on different phases, and one model can expose both | Motivation with measured Orin numbers; the gap; three contributions | **Fig. 1:** accuracy against measured Orin latency, our grid against baselines. **Table 1:** property comparison against M3, HydraLLM, OverFill, Prefix-LM and SmartVL | Week 2 microbenchmark; final grid |
| 2. Related work | 0.6 | Each part exists; no single model has them all | Four paragraphs: nested tokens; elastic LLMs; phase-asymmetric decoding; edge VLMs | None (Table 1 carries it) | Literature, re-checked in March |
| 3. Problem formulation | 0.4 | Define the operating point and the cost model | c = (N, w\_p, w\_d); latency T = T\_enc + T\_pre(N, w\_p) + n x T\_dec(N, w\_d); the objective of serving every point from one set of weights | One equation block | None |
| 4. Architecture | 0.8 | Where elasticity lives and why the residual stays full | Pooling after the projector; head-group and FFN nesting; shared projector; KV-cache rules (narrowing allowed, widening not) | **Fig. 2:** architecture with the two phases | Code and equivalence test |
| 5. Joint elastic training | 0.9 | Making all points good at once | Three-stage schedule; masked phase-asymmetric objective; sandwich over (N, w\_p, w\_d); self-distillation; importance reordering | **Fig. 3:** the masked training pass beside sliced inference. **Algorithm 1** | Stage 2 and 3 runs |
| 6. Inference implementation | 0.6 | Switching costs nothing and needs no custom kernels | Contiguous weight layout; views; static KV with per-width views; one CUDA graph per point; the controller interface in one paragraph | **Table 2:** storage and switching cost against alternatives | E4.2 |
| 7. Experimental setup | 0.5 | Fair and controlled | Data, backbones, baselines, benchmarks in two groups, hardware and power method, statistics | None (details in appendix or artifact) | Protocol |
| 8. Main results | 1.3 | The grid is usable and weight sharing does not hurt | Grid quality; comparison with independent, OverFill, dense 0.6B and VisionZip at matched latency; the interaction term | **Fig. 4:** grid heat map with I(N, w) overlaid. **Table 3:** matched-latency comparison | E3.1, E3.2, E2.9, E1.4 |
| 9. Ablations | 0.8 | Each training choice is needed | Asymmetric against uniform against untrained-asymmetric; sandwich; distillation; reordering; joint against independent sampling; teacher choice | **Table 4:** ablations at 0.6B, two seeds, with intervals | E2.3 to E2.7, E3.3 to E3.5 |
| 10. Edge evaluation | 0.8 | FLOP cuts become latency and energy cuts, predictably | Per-phase latency against answer length; achieved bandwidth; memory; energy; predicted against measured latency | **Fig. 5:** stacked latency per phase against answer length. **Fig. 6:** predicted against measured. **Table 5:** per-point median and p95, memory, energy | E4.1 to E4.4 |
| 11. Limitations and conclusion | 0.3 | Honest scope | One backbone; a frozen encoder whose cost is not elastic; width speed-ups at batch 1 only; LLaVA-scale data; single seed at 1.7B; no learned controller | None | None |

### Claims: essential and secondary

| Claim | Status | Supported by |
| --- | --- | --- |
| One frozen model serves 12 points, each within a stated margin of full | **Essential** | E3.1 |
| Weight sharing is no worse than independent training of equal cost at most points | **Essential** | E3.2 |
| Phase-asymmetric training beats uniform-narrow decoding and untrained asymmetric reuse at equal decode cost | **Essential** | E2.2, E2.3, E2.10 |
| It matches a separately stored OverFill-style decoder with less storage | **Essential** | E2.9 |
| Width cuts decode latency and tokens cut prefill latency on the Orin Nano, and per-point latency is predictable | **Essential** | E4.1, E4.4 |
| The two axes interact, which justifies joint training | Secondary; promoted only if significant | E3.1 interaction term |
| Energy per request falls with the operating point | Secondary; label approximate | Stage 4 |
| KV memory falls with decode width | Secondary; scoped to batching and long context | E4.3 |
| A per-example oracle over the grid shows room for any per-query policy | Secondary, one sentence plus a curve in the appendix; no controller claims | Sweep table |

### Claims to avoid

- "First elastic VLM." HydraLLM and M3 exist.
- "First prefill/decode width split." OverFill and Prefix-LM exist.
- "Query-aware." The controller is not ours.
- Any speed-up quoted only in FLOPs.

## Deliverable 4: Execution plan

Results freeze on Mar 7, 2027, which leaves five weeks to write before the abstract (about Apr 7, 2027, by the 2026 pattern) and the paper (Apr 14, 2027). The schedule needs about 2,250 A40-hours of training, plus 250 optional, and about 600 A10/L4-hours of evaluation. That is about 30 A40-hours a day, the equivalent of one or two GPUs running full time. It fits DAS-6 and hipster with room for queueing. The estimates are from LLaVA-1.5-scale throughput and may be off by 50%; recalibrate them from the measured reference run in week 3.

![Execution timeline: 9 workstreams, 5 gates](execution_timeline.png)

The week 2 Orin test and gate G2 at the end of January are the two decisions that can change the paper's claim. Everything after G3 is measurement and writing.

### Week by week

| Week | Dates | Work | Deliverable | GPU-hours | Gate or decision |
| --- | --- | --- | --- | --- | --- |
| 1 | 7 to 13 Dec | Environment on DAS-6 and hipster; data (LCS-558K, LLaVA-665K, evaluation sets); licences; Jetson flashed with JetPack 6, power mode fixed; check the harness on `llava-v1.5-7b-m3` | Backbone decision record; harness check | 10 eval | Backbone confirmed |
| 2 | 14 to 20 Dec | Sliced runtime prototype; **Orin microbenchmark with random weights**; 0.6B reference (align and SFT); 1.7B align | Orin cost table for the untrained model; 0.6B reference | 55 | **G0 systems** |
| 3 | 21 to 27 Dec | 1.7B reference SFT (runs over the holiday); 0.6B token pilots E1.1 and E1.2 chained behind it | 1.7B reference; throughput measured, budget recalibrated | 190 | None |
| 4 | 28 Dec to 3 Jan | 1.7B token-only M3 SFT; evaluate the reference | Token-only model | 190 | **G0 quality** |
| 5 | 4 to 10 Jan | Evaluate the token-only model (E1.3, E1.4); implement Qwen3 slicing, per-token masks, the equivalence test and reordering | Token-axis results; elastic code with passing tests | 60 eval | **G1** |
| 6 | 11 to 17 Jan | 0.6B width pilots E2.1, E2.2 and E2.4 to E2.8, two seeds for the deciding ones; **freeze interface contract v1**; test it with a stub controller | Pilot table; interface v1 | 400 | Recipe chosen for 1.7B |
| 7 | 18 to 24 Jan | 1.7B width-only runs E2.1 and E2.2; 0.6B joint pilots E3.3 to E3.7; **controller code expected**: smoke-test it on a 0.6B checkpoint | Width-axis results; first controller run end to end | 650 | None |
| 8 | 25 to 31 Jan | Evaluate E2.1 to E2.3 and E2.10; OverFill baseline E2.9; **launch the main 1.7B joint run** | Width and asymmetry results | 350 | **G2** decides the main run's sampler |
| 9 | 1 to 7 Feb | Main run finishes; full grid evaluation; interaction analysis; launch the independent baselines E3.2 | Main checkpoint, frozen; grid tables | 350 | None |
| 10 | 8 to 14 Feb | **G3**; load the main checkpoint into the existing Orin runtime (built and profiled on random weights on 10 Dec); rerun the cost table; confirm at 1.7B any ablation whose 0.6B gap exceeded 1 point | Orin build of the final model | 250 (optional) | **G3** |
| 11 | 15 to 21 Feb | Orin: real answer lengths per benchmark, energy recheck on trained weights, final E4.1 to E4.4 tables (all already measured on random weights); INT4 check E4.5; long-answer evaluations | Edge tables and figures | 100 eval | **G4** |
| 12 | 22 to 28 Feb | Controller integration with the real controller; hand over the cost table, quality table and sweep file; A10/A40 cross-device runs | Integration report | 150 eval | Interface v1 holds or v1.1 is needed |
| 13 | 1 to 7 Mar | Fill gaps; second seeds if the budget allows; literature re-check; **results freeze** | Frozen result tables | 100 | **Freeze** |
| 14 to 15 | 8 to 21 Mar | Draft sections 1 to 7, then 8 to 11; all figures | Full draft | 0 | None |
| 16 | 22 to 28 Mar | Internal review against Deliverable 5; anonymise the code and artifact | Revised draft | 0 | None |
| 17 | 29 Mar to 4 Apr | Polish; final abstract text; cut plan for a 6-page camera-ready | Submission-ready PDF | 0 | None |
| 18 | 5 to 14 Apr | Abstract registration; submission with a buffer | Submitted paper | 0 | **Submitted** |

### Compute budget

| Item | Experiments | A40-hours |
| --- | --- | --- |
| References, 0.6B and 1.7B | Stage 0 | 145 |
| Token axis | 1.7B token-only, plus 0.6B pilots with two seeds | 380 |
| Width axis | 0.6B pilots (about 8 arms, deciding ones with two seeds), plus 1.7B E2.1 and E2.2 | 700 |
| OverFill baseline | E2.9 | 100 |
| Main joint run | Stage 3 | 250 |
| Independent baselines | E3.2, three runs | 350 |
| Joint ablations at 0.6B | E3.3 to E3.8 | 350 |
| **Required training** |  | **about 2,250** |
| Optional | 1.7B confirmation ablation or a second seed of the main run | 250 |
| Evaluation | Full grids on about 8 models, plus reduced suites on pilots, on A10/L4 | about 600 A10/L4-hours |
| Edge | Orin Nano | about 10 device-days, no GPU-hours |

**Placement.** Follows the cluster rules.

- Two-GPU training on DAS-6 node205 or on hipster `performance`.
- 0.6B pilots on DAS-6 node206 or hipster `performance`, one GPU each.
- Evaluation on DAS-6 node207 and node208, and on hipster `capacity`. Qwen3's 152k vocabulary may need an A40 for long-answer generation at batch sizes above 1, so check memory at 24 GB first.
- Never submit duplicate jobs, and chain stages with `--dependency=afterok`.

### Dependencies, blockers and fallbacks

| Blocker | Hits | Fallback |
| --- | --- | --- |
| Hipster `performance` queue is long | Weeks 6 to 9 | Run the pilots on DAS-6 node206; shrink the 0.6B ablations to one seed except for E2.2 against E2.1 |
| The Orin microbenchmark shows no width speed-up (G0 systems fails) | Week 2 | Fix the weight layout and graphs first. If still flat, pivot the width claim to INT4 runtimes, or narrow the claim to prefill and tokens |
| The equivalence test fails (masked training does not equal sliced inference) | Week 5 | Do not train. Fix RoPE and GQA indexing and the cache views; this blocks Stage 2 |
| The controller code is late or has an incompatible interface | Weeks 7 and 12 | Interface v1 and the stub keep our work independent; integration is not on the paper's critical path |
| G2 fails (asymmetry does not help) | Week 8 | Run the main model with uniform sampling only; reposition the paper as contributions A, B and E; report asymmetry as a negative finding |
| Concurrent work appears (SmartVL follow-up, or a multimodal Prefix-LM) | Any time | Bi-weekly literature check; Table 1 positioning updated; strengthen the edge evaluation |

### Controller interface contract (frozen in week 6)

The model is loaded once, stays frozen and is thread-confined: one instance per worker, one request at a time. The operating point is a per-request argument, so there is no hidden global state. `set_operating_point` only sets the default.

```python
@dataclass(frozen=True)
class OperatingPoint:
    visual_tokens: int            # one of 576, 144, 36 (9 dropped, revision 2026-12-10)
    decode_width: float           # one of 0.25, 0.5, 0.75, 1.0
    prefill_width: float = 1.0    # fixed at 1.0 in deployment; < 1 only if E2.11 adopts narrow prefill

class DoublyElasticVLM:
    @classmethod
    def load(cls, ckpt_dir, device="cuda", dtype="float16", capture_graphs=True): ...
    def operating_points(self) -> list[OperatingPoint]: ...
    def cost_table(self, device: str) -> dict[OperatingPoint, CostProfile]: ...   # profiled once per device
    def quality_table(self) -> dict[OperatingPoint, dict[str, float]]: ...        # validation accuracy per benchmark
    def encode(self, image) -> VisionFeatures: ...                                # CLIP features, reusable by the controller
    def set_operating_point(self, op: OperatingPoint) -> None: ...                # default for later calls
    def generate(self, image_or_features, prompt: str, op: OperatingPoint | None = None,
                 generation_config: GenerationConfig | None = None) -> GenerationResult: ...
```

- **Valid points.** All 16 (N, w\_d) pairs with w\_p = 1, plus the uniform pairs with w\_p = w\_d.
- **Validation.**
  - Default: strict. Exact grid membership is required. Otherwise `UnsupportedOperatingPoint` is raised before any GPU work.
  - Optional: the `floor` policy already in `hydram3-vlm` (largest supported value not above the request). The result then records both the requested and the executed point.
  - A request with w\_d > w\_p is always rejected.
- **Switching.** Changing point between requests swaps weight views and CUDA graphs only. Nothing is reloaded or copied. The measured switching time is part of the cost table.
- **KV cache.**
  - One cache per request, allocated at full size, with views per width.
  - w\_d is constant within a request in v1. A narrowing-only call during decoding is planned for v2. Widening is unsupported, because it needs a re-prefill.
  - N is fixed per request, since a new N means a new prefill.
- **Controller hook point.**
  - The controller may call `encode` first and pass the features into `generate`, so the encoder runs once.
  - This is decision point D1 in the November plan, and it matches the existing `QBSMInputs` seam in `hydram3-vlm`. The features become CLIP (1, 576, 1024) instead of SigLIP.
  - Its time is reported as `budget_decision`.
- **One-time calibration artifacts we hand over.**
  - The per-device cost table: prefill ms by (N, w\_p), decode ms per token by (N, w\_d), median and p95, energy in J, peak memory, switching time.
  - The per-benchmark quality table on validation splits.
  - The per-example correctness sweep over the grid on a split the controller student chooses.
  - No model weights change.
- **Code reuse.** `hydram3-vlm` keeps its request, budget, pipeline, timing and QBSM modules. The HydraGemma adapter is replaced by a Qwen3 elastic backend. W changes meaning from a head count to a decode-width fraction, and timing gains separate prefill and decode stages.

### Week 1 checklist

- [ ] Confirm the Qwen3-1.7B and 0.6B configs (heads, KV heads, FFN size, tied embeddings) and licences.
- [ ] Confirm which Jetson is available (Orin Nano 8 GB original or Super) and fix its power mode for all runs.
- [ ] Download LCS-558K, LLaVA-665K and the evaluation sets to `/var/scratch`; symlink them into the repo.
- [ ] Evaluate `mucai/llava-v1.5-7b-m3` on MMBench and TextVQA at five scales (harness check).
- [ ] Write the sliced Qwen3 module with contiguous weight blocks and the random-weight Orin benchmark script.
- [ ] Get TinyLLaVA and MobileVLM numbers at about 1.5B for the G0 reference target.
- [ ] Start a two-weekly literature log: SmartVL, Prefix-LM, BridgeKV and HydraLLM follow-ups.
- [ ] Confirm with the controller student the input contract (CLIP features at D1) and the January date.

## Deliverable 5: Reviewer simulation

The three simulated reviews judge the paper as planned, on the assumption that every gate passes at its threshold. Even so, the likely outcome is borderline. The deciding issues are novelty against OverFill, Prefix-LM and SmartVL, decode width mattering only for long answers, and fair compute matching against the independently trained baselines. The meta-review lists the changes that move the paper to an accept.

### Reviewer 1: architecture and ML methodology

**Summary.** The paper trains a Qwen3-1.7B LLaVA-style model in which M3 token pooling and nested head-and-FFN width are sampled jointly, and decode can run narrower than prefill. The engineering is careful and the grid evaluation is thorough. The method is a recombination of sandwich training, self-distillation, M3 multi-scale training and OverFill-style asymmetric decoding. The paper must show that the combination needed new ideas to work.

| Weakness | Evidence that would resolve it | Where the plan covers it |
| --- | --- | --- |
| "Doubly elastic" is two mechanisms on separate phases. Width never reduces prefill at the default point | Show the uniform points are also trained and usable, and report the full (N, w\_p, w\_d) frontier | E3.1 |
| The training method is known parts: sandwich, KD, M3 | Show that each part is needed: removing any one loses at least 1 point on some region of the grid | E2.5 to E2.7, E3.3 to E3.5 |
| The 25% point is probably weak, and the fixed LM head limits its speed-up to about 2.6x | Show it beats the dense 0.6B VLM at the same measured latency, or drop it openly | Gate G2 |
| A 576-token teacher may teach the 36-token student (the smallest budget after N = 9 was dropped) to guess details it cannot see, which means hallucination | POPE at low N with the global teacher against the matched-N teacher | E3.5 |
| One seed for the 1.7B runs, so 1-point differences may be noise | Two seeds on every 0.6B pilot; paired bootstrap intervals; a second seed of the main run if the budget allows | Evaluation protocol |
| The fidelity metric (KL to the full model) favours distillation-trained students, so it is circular | Report task metrics on long-answer benchmarks as primary, and fidelity only as secondary | Evaluation protocol |
| The encoder is frozen whereas M3's was not, so the comparison with M3 is not like for like | State the difference; compare to our own token-only model, not to M3's numbers | Answers to the twelve questions, item 2 |

**Missing experiments.** Generality on a second backbone (for example Qwen2.5-1.5B on a 3 x 3 grid). Sensitivity to the asymmetric sampling probability (0.75).

**Rating.** Borderline (3 of 5), confidence 4 of 5.

**Recommended before submission.** Make the masked phase-asymmetric training and its equivalence guarantee the explicit method contribution, with a figure. Report every grid point, including the weak ones.

### Reviewer 2: efficiency and systems

**Summary.** The Jetson Orin Nano evaluation is the paper's strongest part for this venue, if the measurements are rigorous. Three things worry me: savings that appear only for long answers, poor kernel efficiency at small widths, and a KV-memory claim that is small in absolute terms.

| Weakness | Evidence that would resolve it | Where the plan covers it |
| --- | --- | --- |
| For short answers the encoder and prefill dominate, so decode width saves almost nothing end to end | Latency breakdown by phase against answer length (1 to 256 tokens), plus the measured answer-length distribution of each benchmark | E4.1 |
| Sliced GEMV at 25% width may not use the bandwidth | Achieved memory bandwidth (GB/s) per point against the device peak | E4.1 |
| The KV saving is about 50 MiB against 3.4 GB of weights | Limit the claim to batching, several images or long context, and show the largest batch that fits in 8 GB per point | E4.3 |
| PyTorch fp16 is not how people deploy on an Orin Nano; INT4 runtimes are | INT4 weight-only at two widths, and a llama.cpp or TensorRT-LLM dense 0.6B and 1.7B as reference speeds | E4.5 |
| Energy from `tegrastats` is coarse (rail sampling of about 100 ms or more), and `VDD_IN` includes the whole board | Fixed clocks, 200-request windows, idle subtraction, confidence intervals; label it approximate | Stage 4 protocol |
| One CUDA graph per point costs memory and load time | Report graph memory and capture time for all points (measured: ~0.5 s and 14 MB per prefill graph; all prefill widths do not fit, hence full-width prefill only) | E4.2 |
| The storage claim needs a fair reference | A table: one elastic model, against 16 separate models, against the 4 OverFill decoders, against the dense 0.6B and 1.7B | Main results |

**Missing experiments.** A second device (AGX Orin, or a desktop A10 as a reference). Batched serving at batch size 4 to 8.

**Rating.** Weak accept (3.5 of 5) if the Jetson data are solid, otherwise reject. Confidence 4 of 5.

**Recommended before submission.** Lead the results with measured latency, not FLOPs. Show the predicted-against-measured latency plot to back the "predictable cost" claim.

### Reviewer 3: novelty and experimental rigour

**Summary.** The paper sits between M3, HydraLLM and MatFormer, OverFill and Prefix-LM, and SmartVL. The authors are candid about this, which helps, but the contribution risks reading as "apply OverFill to a nested VLM". The fairness of the independently trained baselines needs work.

| Weakness | Evidence that would resolve it | Where the plan covers it |
| --- | --- | --- |
| Overlap with prior work makes this a combination | Show that the naive combinations fail: uniform-trained run asymmetrically (E2.3), width trained at full tokens only (E3.4), and Prefix-LM masking without training (E2.10) | Stages 2 and 3 |
| The elastic model received more training compute (four forward passes per step) than the independent baselines | Match training FLOPs or tokens, or report both and give the independent models the same budget | E3.2 |
| SmartVL and AdaLLaVA are compared only by citing 7B numbers on another backbone | Say so plainly; add same-backbone baselines (training-free pruning plus a Minitron-style pruned and retrained model) at matched latency | E1.4, E3.2 |
| Ablations change several things at once; for example, asymmetric sampling also changes how often each width is trained | Hold the number of updates per width fixed across ablation arms | Stage 2 and 3 design |
| Implied claims about per-query adaptivity are not tested, since the controller is not ours | Do not claim query-awareness. At most, report the per-example oracle over the grid as an upper bound for any controller, as M3 did | Paper outline, Section 9 |
| Contamination: VQAv2 and GQA training data are in LLaVA-665K | Label them in-domain; base the main claims on ChartQA, MMBench, POPE, MathVista and MMMU | Evaluation protocol |
| One backbone and one encoder | A second backbone on a small grid, or a clear limitation statement | Reviewer 1 |

**Rating.** Weak reject (2.5 of 5) unless the asymmetric decode training clearly beats OverFill's storage-heavy alternative at matched quality. Confidence 4 of 5.

**Recommended before submission.** Put a precise comparison table against M3, HydraLLM, OverFill, Prefix-LM and SmartVL in the introduction, with one column per property. Keep the novelty claim to what that table shows.

### Meta-review: minimum changes for a publication-ready paper

1. **Position against the text-only phase-asymmetric work and SmartVL from the first page.** Include the direct OverFill-style baseline (E2.9) and the Prefix-LM masking baseline (E2.10).
2. **Make long-answer tasks primary for the decode-width claims.** Show end-to-end latency as a function of answer length, so readers see where the savings come from.
3. **Compute-matched independent baselines at two grid points, plus the dense Qwen3-0.6B VLM.** Without these, weight sharing is not shown to help.
4. **Rigorous Jetson numbers:** fixed clocks, achieved bandwidth, p95, energy with intervals, and an INT4 sanity check.
5. **Two seeds on every pilot that drives a decision, and bootstrap intervals on every comparison in the paper.**
6. **Limit the KV-memory and query-aware claims** to what was measured.

Items 1 to 5 are already in the roadmap. The plan's added cost is about 300 A40-hours (OverFill decoder, compute matching, second seeds), included in Deliverable 4.

## References and verification status

Sources were opened on 8 December 2026 unless marked. The November plan's reference list (items 1 to 28) still applies to the controller project and is not repeated.

### Opened (primary pages)

**Nested and elastic models**

1. Cai, Yang, Gao, Lee. Matryoshka Multimodal Models. ICLR 2025. [arXiv:2405.17430](https://arxiv.org/abs/2405.17430). Code in `matryoshka-mm/` (`ec30cd3`).
2. Kemme, Haberer, Hojjat, Landsiedel. HydraLLM: Adaptive Width Slicing for Elastic Text and Vision-Language Models. BabyLM at EMNLP 2026. [arXiv:2610.23455](https://arxiv.org/abs/2610.23455); [code](https://github.com/tuhh-ncps/hydrallm), in `hydrallm/` (`64c15ff`).
3. Devvrit et al. MatFormer. NeurIPS 2024. [arXiv:2310.07707](https://arxiv.org/abs/2310.07707).
4. Cai et al. Flextron. ICML 2024, [PMLR 235](https://proceedings.mlr.press/v235/cai24e.html). [arXiv:2406.10260](https://arxiv.org/abs/2406.10260).
5. Kuzucu et al. PARCEL. 2026 preprint. [arXiv:2605.30126](https://arxiv.org/abs/2605.30126).
6. Hu et al. MQT-LLaVA. [arXiv:2405.19315](https://arxiv.org/abs/2405.19315).
7. Xu et al. AdaLLaVA. ICCV 2025. [arXiv:2503.10905](https://arxiv.org/abs/2503.10905).
8. Wang et al. SmartVL: Look Less, Think Faster. 2026 preprint. [arXiv:2607.20357](https://arxiv.org/html/2607.20357).
9. Google. Gemma 3n developer guide. [Blog](https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/), 2025.
10. Taghibakhshi et al. Nemotron Elastic. [arXiv:2511.16664](https://arxiv.org/abs/2511.16664).
11. NVIDIA. Star Elastic. [arXiv:2605.07182](https://arxiv.org/abs/2605.07182). ICML 2026 status is snippet only.
12. Godey, Artzi. Matryoshka Language Model Suites. [arXiv:2608.09703](https://arxiv.org/abs/2608.09703).
13. Muralidharan et al. Minitron. [arXiv:2407.14679](https://arxiv.org/abs/2407.14679).
14. Kavehzadeh et al. Sorted LLaMA. EACL 2024 Findings. [arXiv:2309.08968](https://arxiv.org/abs/2309.08968).

**Phase-asymmetric decoding**

15. Kim et al. OverFill. COLM 2025. [arXiv:2508.08446](https://arxiv.org/abs/2508.08446); [code](https://github.com/friendshipkim/overfill).
16. BridgeKV. 2026 preprint. [arXiv:2611.11761](https://arxiv.org/abs/2611.11761).
17. Zaccone et al. Prefix-LM. 2026 preprint. [arXiv:2611.41819](https://arxiv.org/abs/2611.41819).
18. PrefillShare. [arXiv:2602.12029](https://arxiv.org/abs/2602.12029).
19. Elhoushi et al. LayerSkip. ACL 2024. [arXiv:2404.16710](https://arxiv.org/abs/2404.16710).

**Joint training and distillation**

20. Yu et al. Slimmable Neural Networks. ICLR 2019. [arXiv:1812.08928](https://arxiv.org/abs/1812.08928).
21. Yu, Huang. Universally Slimmable Networks. [arXiv:1903.05134](https://arxiv.org/abs/1903.05134).
22. Cai et al. Once-for-All. ICLR 2020. [arXiv:1908.09791](https://arxiv.org/abs/1908.09791).
23. Yu et al. BigNAS. [arXiv:2003.11142](https://arxiv.org/abs/2003.11142).
24. Wang et al. AlphaNet. ICML 2021. [arXiv:2102.07954](https://arxiv.org/abs/2102.07954).
25. LLaVA-KD. ICCV 2025. [arXiv:2410.16236](https://arxiv.org/abs/2410.16236).
26. LLaVA-MoD. [arXiv:2408.15881](https://arxiv.org/abs/2408.15881).
27. Switch-KD. [arXiv:2604.14629](https://arxiv.org/abs/2604.14629).
28. LLAVADI. [arXiv:2407.19409](https://arxiv.org/abs/2407.19409).

**Token reduction**

29. Chen et al. FastV. ECCV 2024. [arXiv:2403.06764](https://arxiv.org/abs/2403.06764).
30. Yang et al. VisionZip. CVPR 2025. [arXiv:2412.04467](https://arxiv.org/abs/2412.04467).
31. Feng et al. VisionWeave. [arXiv:2610.07987](https://arxiv.org/abs/2610.07987).

**Edge, runtimes and venue**

32. Small VLMs used for context: [SmolVLM](https://arxiv.org/abs/2504.05299), [TinyLLaVA](https://arxiv.org/abs/2402.14289), [MobileVLM V2](https://arxiv.org/abs/2402.03766), [InternVL3](https://arxiv.org/abs/2504.10479), [FastVLM](https://arxiv.org/abs/2412.13303).
33. Shortened LLaMA. [arXiv:2402.02834](https://arxiv.org/abs/2402.02834). AmoebaLLM, NeurIPS 2024: [arXiv:2411.10606](https://arxiv.org/abs/2411.10606). SHARD, ASP-DAC 2027: [arXiv:2612.11081](https://arxiv.org/abs/2612.11081).
34. NVIDIA. [Orin Nano Super announcement](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/); [Orin power and performance guide](https://docs.nvidia.com/jetson/archives/r35.6.1/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html); [TensorRT refitting](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/refitting-engines.html); [TensorRT Edge-LLM](https://nvidia.github.io/TensorRT-Edge-LLM/overview.html).
35. Community Orin Nano decode benchmark (not peer-reviewed): [jetson-llm-speed-ladder](https://github.com/Keval-P/jetson-llm-speed-ladder).
36. ICCAD: [2026 call for papers](https://iccad.com/2026/authors/call-for-papers); [2026 final author instructions](https://iccad.com/2026/final-author-instructions); [2025 initial author information](https://2025.iccad.com/authors/initial-author-information).

### Seen in search results only, or not verified

- Align-KD (CVPR 2025); SparseVLM numbers; ZOO-Prune; MaskLLM.
- MM-Matryoshka, AdaVSkip, SPIDER, AsymVLM, MM-ShiftKV.
- The 2025 ICCAD acceptance rate.
- The ICCAD 2024 venue for ProPD and AdapMoE.
- Qwen3-1.7B and 0.6B config values; check them in week 1.
- Not searched individually: AdaptInfer, Dynamic-LLaVA, FlexVLM, SlimLM. Search them in week 1.
