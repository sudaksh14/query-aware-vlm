# Plan revision, 10 December 2026: the inference pipeline after the Orin measurements

This note changes [doubly_elastic_vlm_research_plan.md](doubly_elastic_vlm_research_plan.md) and
[plan_revision_2026-12-08.md](plan_revision_2026-12-08.md). The plan has been edited to match where a line would
otherwise be wrong; the annotated PDF stays untouched. Where this note and an older document disagree, this note wins.

**Evidence.** All numbers are from the Jetson Orin Nano Super runs of 10 December. All are random-weight timings
through the planned single-copy runtime (`experiments/orin/elastic_runtime.py`, checked against the HF + delvlm
sliced reference to 6.5e-7). Full tables:
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), "Stage 4 on the Orin without checkpoints". Latency, memory and switching do
not depend on training. Accuracy can still overturn the two decisions marked *(accuracy check)*.

## 1. The pipeline: what each phase does

| | Prefill | Decode |
| --- | --- | --- |
| Vision encoder | Full CLIP-L/336, once per image (~65 ms MAXN; not elastic) | none |
| Visual tokens N | **Chosen per query** from {576, 144, 36} | **Fixed** by prefill (already in the KV cache) |
| LLM width | **Always full (w_p = 1)** | **Elastic**, w_d in {1, 0.75, 0.5, 0.25}; may step down mid-request, never up |
| KV cache | Written at full width | Read through views of its first groups(w_d) heads |
| Weights | One fp16 copy | The same copy, through prefix views |

The controller interface stays (N, w_d) with w_p = 1. The rule of thumb for the controller:
- a TTFT budget or a short expected answer sets N;
- a total latency or energy budget, or a long answer, sets w_d;
- a budget that tightens mid-answer narrows w_d on the fly.

**Why, in numbers** (MAXN_SUPER, Qwen3-1.7B):

| Finding | Value | Consequence |
| --- | --- | --- |
| Decode cost does not depend on N | 43.4 ms/token at full width for every N from 4 to 576 (within 1 ms) | N is a prefill-only knob; varying it during decode would buy nothing |
| N sets prefill | 347 / 135 / 66 ms at N = 576 / 144 / 36; floor ~50 ms for N <= 16 | N is the cheap TTFT lever: TTFT 413 / 200 / 132 ms |
| Decode width sets decode | 43.4 / 35.7 / 26.7 / 21.5 ms/token (ratios 1 / 0.82 / 0.61 / 0.49) | The main lever: decode is >= 49% of a 16-token request and >= 76% of a 64-token one |
| Prefill width at equal TTFT | (N = 576, w_p = 0.5): 253 ms; (N = 144, w_p = 1): 200 ms | Narrow prefill is dominated by a smaller N *(accuracy check, §3)* |
| Narrow prefill on a 64-token request | 0.92x at N = 576, 0.97 to 1.00x at N <= 36 | Its only gain is TTFT at high N |
| Narrowing mid-decode | ~0 ms (−7 to +1 ms per 127-token request) | Free, as claimed |
| Widening | re-prefill 351 / 402 / 489 ms at N = 576 after 16 / 64 / 256 tokens | A narrow prefill would lose the free narrowing path from a wide cache |
| Graph memory | 16 prefill (N, w_p) + 16 decode graphs + CLIP: OOM; with prefill at w_p = 1 only (21 graphs): fits, 0.71 GB free | Full-width prefill is also what fits on 8 GB |
| KV saved by a narrow prefill | ~0.1 GB per request at N = 576 | Matters only for batching, where width does not pay anyway (§5) |

## 2. Decisions

| # | Topic | Was | Now |
| --- | --- | --- | --- |
| D1 | Prefill width | w_p = 1 for the controller; uniform points "trained and exposed as an optional third knob" | **w_p = 1 always in deployment.** Uniform-narrow points become a training baseline (E2.1) and the E2.11 ablation, not an exposed knob, unless E2.11 adopts them (§3) |
| D2 | Token grid | N in {576, 144, 36, 9} (4 x 4 = 16 points) | **N in {576, 144, 36} (3 x 4 = 12 points).** N = 9 saves 15 ms TTFT over N = 36 (117 vs 132 ms) and nothing once the answer is >= 16 tokens. It stays in the M3 SFT runs already going (no change to running jobs) and is reported once in G1 for completeness, but leaves the elastic stage's sampler and the deployed grid. E3.8 becomes 3 x 3 vs 3 x 4 |
| D3 | G0 encoder-swap rule | Swap CLIP if it exceeds 35% of end to end at (36, w = 0.5) | **No swap before training.** CLIP is 50% of a 1-token request but 13% at 16 tokens and 4% at 64. The rule is restated on the benchmarks' answer-length mix, evaluated once the trained model's answer lengths exist. Encoder priority as decided on 10 December (§6) |
| D4 | G2, the 25% point | Must beat the dense 0.6B VLM at the same measured decode latency | **Must match or beat the dense 0.6B on accuracy.** In the runtime the dense 0.6B is faster: 18.9 vs 21.5 ms/token; prefill at 576: 159 vs 347 ms. Yet 1.7B + 0.6B cannot both be resident (OOM), so the 0.6B is a separate-model point in the matched-latency table, not a co-deployable fallback. If w = 0.25 loses on accuracy, drop it openly; the grid becomes 3 x 3 |
| D5 | Batch scope | Implicitly batch 1 | **All width claims are scoped to batch 1.** At B = 2 to 4, w = 0.75 is slower than full width (56.5 vs 46.6 ms/step at B = 4, both weight layouts) and w = 0.5 saves only 10%. Max batch with CLIP resident: 4. Stated as a limitation, with the numbers |
| D6 | Weight layout | Store o_proj/down_proj transposed so slices are contiguous | **Not required.** The HF layout is as fast: 0.65 vs 0.61 at w = 0.5, 0.47 vs 0.49 at w = 0.25. Either layout; no training impact |
| D7 | "One model instead of two" (E2.9 OverFill, E3.2, Table 2) | Storage argument | **Memory-fit argument as well.** Next to CLIP + 1.7B + KV + graphs, every alternative runs out of memory on the 8 GB Orin Nano: an OverFill 50% decoder (shared or own embeddings), 1.7B + dense 0.6B, one copy per width. Ours peaks at 4.25 GB with 1.46 GB free. Caveat to settle before the claim goes in the paper: measured with the desktop session running (see §7) |
| D8 | SSA, merged and switched in place (encoder priority 4) | Option kept | Its 180 ms per budget switch exceeds a whole N = 36 TTFT (132 ms), against 0.26 µs for our point switch. Priorities 1 and 2 (CLIP frozen or trained) are preferred unless SSA wins E1.6 clearly |
| D9 | G4 | Measured in week 11 on the final checkpoint | **Already met on random weights.** w = 0.5: 0.61; w = 0.25: 0.49 (thin margin); switching 0.26 µs; lookup-table latency model p95 error 0.25% over 200 held-out requests. Week 11 only remeasures with the checkpoint: real answer lengths, an energy recheck, the final cost table |
| D10 | Energy | Secondary, approximate | Net power is nearly constant (16 to 19 W MAXN, 8.4 to 9.7 W at 15W), so energy follows latency and the lookup table predicts it. w = 0.25 halves J/request. 15W uses 16% less energy per request than MAXN |

## 3. E2.11 restated *(accuracy check)*

Per comment 4, E2.11 asked whether narrowing prefill too (narrow KV) costs accuracy. The Orin numbers change the
question. Narrow prefill only pays off as TTFT at high N, and a smaller N reaches the same TTFT. So the decision rule is
now at **matched TTFT**: compare (N = 576, w_p = w_d = 0.5) against (N = 144, w_p = 1, w_d = 0.5), and similarly
(576, 0.75) against (144, 1), on the short-answer group.
- If the narrow-prefill point is more accurate, offer it as an optional TTFT mode for high-N, short-answer queries.
  It then needs its own prefill graphs or an eager prefill (all prefill graphs do not fit).
- Otherwise prefill stays at full width and uniform points remain a baseline only.

Run on the 0.6B pilot, where uniform-narrow samples already occur (`--p_uniform_narrow 0.25`). For the 1.7B main run,
**set `--p_uniform_narrow 0` unless E2.11 adopts narrow prefill**: the sampler then spends no samples on points that
are not deployed. E2.1 (uniform training) stays as H2b's baseline.

**H2b *(accuracy check)*:** latency shows prefill-wide/decode-narrow costs nothing extra at decode, so asymmetric only
has to match uniform at equal w_d on the long-answer group to be the right design. G2's interval test is unchanged.

## 4. Stage 4 runtime: done in its planned form

- `elastic_runtime.py`: one fp16 copy; width = prefix views; static KV with per-width views; one autoregressive CUDA
  graph per (N, w_d) (token and position fed back on the GPU); exactness test against the training path.
- Resident set on the device: encoder graph + prefill at w_p = 1 per N + decode per (N, w_d). For the 3 x 4 grid that
  is 1 + 3 + 12 = 16 graphs, captured in about 10 s at load (~0.5 s each).
- Runtime efficiency: 82 GB/s at full width, 80% of the 102 GB/s peak (plan bar: 60%). The runtime is also faster than
  G0's HF-based harness (43.4 vs 48.1 ms/token).
- Decode attention reads a fixed window (N + prompt + 256), so the cost per token is constant and the lookup table is
  exact to within 0.25%.

## 5. Scope and limitations to state in the paper

- Batch 1 (D5); the width speed-up disappears at B >= 2 with stock cuBLAS.
- The encoder is fixed cost (~65 ms MAXN, 90 ms at 15W) and dominates only 1-token answers.
- PyTorch fp16 with CUDA graphs; no INT4 (E4.5 optional) and no TensorRT/llama.cpp reference yet.

## 6. Vision encoder (decided 10 December, recorded here for the plan)

1. CLIP frozen, if its accuracy is similar to the trained variants.
2. CLIP trained (`--unfreeze_vision`), only if clearly more accurate (training overhead +9% vs SSA's +32%).
3. MobileNetV5 at 256 px, frozen: one ablation at the end (IvI all6000). Orin encoder 41.9 ms (0.64x CLIP).
4. CLIP + SSA, merged and switched in place; drift measured at the end.

Avoided because of the OOM risk on the 8 GB Orin Nano: SSA unmerged, SSA merged with a base copy, and MobileNetV5 at
512/768 px. E1.6 decides between 1, 2 and 4.

## 7. Does the project need the Jetson now?

**No, not until the trained checkpoints exist.** Every decision above is made, and none of the open Orin items blocks
training or the pilots.

| Orin item | Needs a checkpoint? | When |
| --- | --- | --- |
| Final cost table (12 points), real answer lengths, energy recheck on trained weights | Yes | Weeks 10 to 11 (8 to 21 Feb), as planned |
| SSA in-place drift and MobileNetV5-256 end to end | Yes (E1.6 result / the final recipe) | End of project |
| Headless memory fit (the D7 caveat): stop the desktop session, rerun `altmem` | No, ~15 min | Any time before the paper's Table 2; needs the user's OK to stop the GUI on the board |
| llama.cpp / TensorRT dense reference speeds (reviewer request) | No, ~2 h incl. build | Optional, any time |
| INT4 speed (E4.5) | No for speed, yes for accuracy | After the main results (plan) |
| Batched-decode kernel anomaly (D5) | No | Optional; only if batching enters the paper |
| Gemma 3 1B in the new runtime | No | Optional; G0 standalone numbers exist for the secondary table |

The controller student can work from the random-weight cost table now (`results/orin_stage4/`). It equals the trained
model's except for answer length.
