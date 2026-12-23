# How others train elastic LLMs, and what we take from it

23 December 2026. Kept up to date as papers are read. Purpose: borrow training recipes for the elastic model that the
query-aware controller will steer ([initial roadmap](query_aware_elastic_vlm_research_plan.md), Phase 1a).

**How each paper was read.** LLaMaFlex: pages 3 to 10 of the PDF. The others: arXiv HTML, through a reading agent. For
Flextron and Star Elastic some appendix details come from summaries, so check a number in the PDF before citing it.
IrekoGPT: abstract only.

## 1. Recipes side by side

| Paper | Start | What is elastic | Sub-models per update | Loss and teacher | Learning rate | Training length |
| --- | --- | --- | --- | --- | --- | --- |
| [Matryoshka LM Suites](https://arxiv.org/abs/2608.09703) (Aug 2026) | From scratch | Width and depth: 0.5B, 1.5B, 3B | **All**, equal weights | 0.7 CE + 0.3 KD; teacher is the **live largest model** | 4e-4 | ~35B tokens |
| [LLaMaFlex](https://openreview.net/forum?id=685d249ad59836727be209032f082bd7) (ICLR 2025) | Llama 3.1 8B | Heads, FFN, hidden size, layers | **All 4** budgets, each on its own data | Task loss; no KD described in the pages read | 4e-5, cosine | 60B tokens |
| [Flextron](https://arxiv.org/abs/2406.10260) (2024) | Llama 2 7B, GPT-3 8B | Heads, FFN, per layer | Full model + 3 random | CE; no KD described | not stated | 90B tokens |
| [Star Elastic](https://arxiv.org/abs/2605.07182) (2026) | Nemotron Nano v3 30B | Embedding, heads, FFN, experts | One per batch. Uniform first, then 50% full model | KD only; frozen original | 1e-4 | 160B tokens |
| [HydraLLM](https://arxiv.org/abs/2610.23455) (2026), text | Gemma 3 270M | Heads, FFN, embedding together | One per batch, full model 3x as often | CE + 0.1 KD; frozen original | 3e-4 | ~1B tokens |
| HydraLLM, image + text | same, Gemma 3 4B vision tower | same | One per batch, uniform | CE + 0.2 KD; Gemma 3 4B | 2e-5 | 2,500 to 16,000 steps |
| [PTMO](https://arxiv.org/abs/2612.05351) (Dec 2026) | Any | FFN and attention, by rotating and sorting | No training | none | none | calibration only |
| **Ours (r1)** | Qwen3-0.6B VLM | Heads and FFN, **decode only** | One per batch, uniform | CE + 0.2 KD; frozen dense VLM | **2e-5**, cosine | **0.5 epoch: 333K samples**, 2,599 steps |

We estimate our run at 0.1 to 0.3B tokens. That is several times shorter than the shortest text run above and hundreds
of times shorter than the industrial ones.

## 2. What this says about our narrow widths

1. **Our training is very short, so weak narrow widths are not yet evidence against the approach.**
2. **More steps alone may not be enough: our loss stops falling halfway.** Mean training loss over 13 equal parts of the
   0.6B sandwich run, which trains full, smallest and two random points at every step and so has the least noisy curve:

   | Part | 1 | 2 | 3 | 5 | 7 | 9 | 11 | 13 |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | Loss | 3.531 | 2.409 | 2.276 | 2.189 | 2.155 | 2.135 | 2.129 | 2.142 |

   - The two HydraLLM-style runs flatten in the same way.
   - Limits: the learning rate decays over the same period, which also flattens a curve, and the loss mixes all widths.
     Loss per width was not logged. **It should be, from the next run on.**
3. **The learning rate is the first suspect.** We use 2e-5, the lowest in the table together with HydraLLM's image-text
   run. HydraLLM tested exactly this value on text; the narrow widths suffer and the full model does not:

   | ARC-Easy, % | 25% heads | 50% | 75% | full |
   | --- | --- | --- | --- | --- |
   | default, 3e-4 | 39.0 | 46.3 | 51.9 | 56.4 |
   | 2e-5 | **30.4** | **34.4** | **42.1** | 57.4 |

   That is text pretraining data at 270M, so it may not carry over to our instruction data.
4. **The only test of length gives a mixed answer.** HydraLLM went from 20,000 to 1M steps. ARC-Easy rose by 4 to 5
   points at every width, narrow and full alike. TriviaQA fell at 75% and full width (5.5 to 3.6 for the full model).
   Longer training helped narrow widths, but did not close their gap to the full model.
5. **A small per-width correction helps cheaply.** LLaMaFlex adds a learned scale and shift after each elastic layer,
   chosen by the width. Validation loss falls by 0.08 on average and by 0.13 at 50%, after 800 iterations. At run time this
   costs one small vector operation per layer. It fits our finding that sampling is not the bottleneck and that what a
   narrow layer can represent probably is.
6. **Others also find attention heads hard to cut.** LLaMaFlex's learned router keeps 75% of the heads at every budget
   and removes hidden size and layers instead. Our 0.6B diagnostic agrees below half width: heads alone at 25% gave a KL of
   2.55, FFN alone 1.95.
7. **The full model is protected by sampling it more often.** Star Elastic reports that uniform sampling degrades the
   full model on long contexts and moves to 50% full-model batches. We have not seen this loss (r2 stays within 0.2 points
   of its start), so no change is needed.
8. **A better teacher helps.** HydraLLM's full model gains on TriviaQA with a 4B teacher (7.3 against 5.1). For us this
   supports letting the better 1.7B model be the teacher.
9. **Training several widths per update is worth a second look.** Three of these papers do it. Our sandwich run trains the
   full model, the smallest and two random points at every step:

   | 0.6B run | Cost | Full model, change from start | KL at 75% | 50% | 25% |
   | --- | --- | --- | --- | --- | --- |
   | HydraLLM style (r1) | 1x | -0.3 to -0.4 | **0.241** | **0.604** | 1.443 |
   | Sandwich | 4.3x | **+0.7 to +1.0** | 0.285 | 0.700 | **1.275** |

   - It gave the best full model and the best 25% width, and the worst 50% and 75% of the three reordered runs.
   - The two runs also differ in KD weight (0.5 against 0.2), and each KL is measured against that run's own full model,
     so this is a hint and not a clean comparison.

## 3. What we adopt

| Idea | From | Decision |
| --- | --- | --- |
| Log the loss per width | our own gap | **Done** (`train_elastic.py`), used from job 28843 on |
| Higher learning rate (1e-4) | Star Elastic, HydraLLM | **First test**, 0.6B, everything else as r1: job 28843 |
| Longer training (2 epochs or more) | all | **Second test**, at the better learning rate: IvI job 345843 |
| Per-width scale and shift | LLaMaFlex | Third, only if narrow widths stay weak after both |
| All widths in every update, live full model as teacher | Matryoshka LM Suites, LLaMaFlex | **Back on the list** for the long run. Our sandwich run is close to it; we set it aside for its 4.3x cost, which no longer decides (§2, point 9) |
| Rotate before sorting (value and output projections) | PTMO | Parked. A free improvement of the starting point, but training may wash it out |
| Elastic hidden size, learned router, skipped layers | LLaMaFlex, Star Elastic | No. They break the full-width KV cache that our wide-prefill, narrow-decode design needs, or add a second search problem |
| Train from scratch | Matryoshka LM Suites | No. We need a pretrained LLM to build a VLM |
