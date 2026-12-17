User: Is there any work that do something like this for LLMs? Take the user prompt - apply some sort of SLM or early-exit-LLM to decide if the prompt is easy or difficult - then decide on appropriate token length for adaptive computation

Yes. There is already a growing research area around exactly this idea, usually called difficulty-aware test-time compute allocation, adaptive reasoning budgets, or adaptive inference-time computation.

Your proposed architecture is:

User prompt

Small language model / early-exit classifier

Predict difficulty, required reasoning, or expected compute benefit

Easy

### 0–256

tokens

Medium

### 256–2K

tokens

Hard

### 2K–8K+

tokens

Reasoning LLM with allocated token budget

Illustrative budgets, not values prescribed by a specific paper.

Several papers implement something very close to this, including lightweight predictors, difficulty classification, and learned token-budget allocation.

## 1. Papers most relevant to your idea

| Paper                                                                            | Approach                                                                                                 | Relevance |
| -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | --------- |
| Predictive Scheduling for Efficient Inference-Time Reasoning (2026)              | Lightweight difficulty classifiers and hidden-state predictors allocate token budgets before generation. | Very high |
| SelfBudgeter (2025)                                                              | Predict required reasoning cost from the query and train the model to respect its budget.                | Very high |
| Adaptive Test-Time Compute Allocation via Constrained Policy Optimization (2026) | Lightweight classifier chooses a compute action under a global budget.                                   | Very high |
| Token-Budget-Aware LLM Reasoning (ACL 2025)                                      | Dynamically sets token budgets according to problem complexity.                                          | Very high |
| DAST: Difficulty-Adaptive Slow-Thinking (EMNLP 2025)                             | Trains reasoning models to use fewer tokens on easy queries and more on hard ones.                       | High      |
| Learning When to Think (2026)                                                    | Model chooses NoThink, Short, or Long as its first output token.                                         | High      |

Sources:&#x20;

[image](https://www.google.com/s2/favicons?domain=https://bytez.com\&sz=32)

bytez.com+5



## 2. The three papers I would read first

1\. [Predictive Scheduling for Efficient Inference-Time Reasoning](https://arxiv.org/abs/2602.01237?utm_source=chatgpt.com)

Brown et al., February 2026

This is probably the closest match to your exact proposed architecture. It uses a lightweight MLP on transformer hidden states or a LoRA-fine-tuned classifier on question text, before full reasoning generation.

The paper reports up to 7.9 percentage points higher accuracy at equal token cost on GSM8K compared with uniform allocation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



2\. [SelfBudgeter: Adaptive Token Allocation for Efficient LLM Reasoning](https://arxiv.org/abs/2505.11274?utm_source=chatgpt.com)

Li et al., May 2025; revised April 2026

Instead of a separate SLM, the reasoning model learns to predict its own token budget. The method combines budget estimation with budget-guided GRPO.

It reports 61% average response-length compression on mathematical reasoning tasks while maintaining accuracy.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



3\. [Learning When to Think: Adaptive Reasoning for Test-Time Compute Allocation](https://arxiv.org/abs/2608.20256?utm_source=chatgpt.com)

Kassenaar et al., August 2026

A particularly interesting alternative: the LLM chooses between `NoThink`, `Short`, and `Long` as its first generated token, eliminating the need for an external classifier.

It reports 41% fewer tokens on MATH500, with a modest accuracy decrease from 79.6% to 78.2%.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.alphaxiv.org\&sz=32)

alphaXiv



## 3. How this differs from early-exit LLMs

There are actually three closely related research directions:

| Approach                       | Decision point        | Mechanism                                                                |
| ------------------------------ | --------------------- | ------------------------------------------------------------------------ |
| Prompt-level budget prediction | Before reasoning      | SLM or classifier predicts token allocation                              |
| Dynamic reasoning termination  | During reasoning      | Confidence or stopping predictor decides whether more thinking is useful |
| Layer-wise early exit          | Within a forward pass | Exit transformer layers early to save computation                        |

Your idea is primarily the first. A related paper for the second is [Dynamic Early Exit in Reasoning Models (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8df90a1440ce782d1f5607b7a38f2531-Abstract-Conference.html?utm_source=chatgpt.com), which monitors reasoning behavior and stops when the model is sufficiently confident.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.iclr.cc\&sz=32)

Proceedings



Layer-wise early exit is different: it reduces the number of transformer layers evaluated, rather than primarily controlling the number of reasoning tokens.

## 4. Where I think there's still room for research

The basic question "Can we predict difficulty and allocate reasoning tokens?" has already been explored. But there are several potentially valuable extensions.

A. Use a genuinely independent SLM as a budget predictor. Rather than having the expensive model perform its own difficulty assessment, train a 0.5B–1.5B model to predict the optimal budget for a specific target LLM. Compare routing cost against tokens saved. This is related to existing lightweight classifiers but could be interesting with a strong cost-aware training objective.

B. Predict the marginal benefit of additional tokens, not just difficulty. A difficult question is not necessarily one that benefits from longer reasoning. Some questions remain unsolvable even at high budgets. Instead, learn:

\\[ \Delta p(x,b) = P(\text{correct}\mid x,2b) - P(\text{correct}\mid x,b) \\]

Then allocate more tokens when the expected accuracy gain justifies their cost.

C. Combine pre-generation prediction with adaptive stopping. Let an SLM predict the initial budget, but use hidden-state signals or confidence estimates during generation to decide whether to stop, continue, or expand the budget.

D. Evaluate cross-domain generalization. Many methods are evaluated primarily on mathematical reasoning. A router trained on math might not generalize to coding, planning, scientific QA, or complex instruction following.

A practical research formulation would be:

\\[ b^\*(x) = \underset{b\in\mathcal B}{\arg\max} \left[ P(\text{correct}\mid x,b) - \lambda C(b) \right] \\]

where \\(x\\) is the user prompt, \\(b\\) is the allocated reasoning-token budget, \\(C(b)\\) includes inference and router cost, and \\(\lambda\\) controls the accuracy–compute tradeoff.

The SLM learns to approximate this budget-selection policy.

One important experimental detail: a maximum token cap is not necessarily the same thing as actual tokens consumed. I'd measure both, along with total latency, accuracy, and the router's own inference cost.

## 5. A useful survey

[Reasoning on a Budget: A Survey of Adaptive and Controllable Test-Time Compute in LLMs](https://arxiv.org/abs/2507.02076?utm_source=chatgpt.com) (2025) provides a broader taxonomy of controllable and adaptive reasoning methods, including input-difficulty-aware approaches.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



My assessment: Your overall direction has clear prior art, especially Predictive Scheduling and SelfBudgeter. The more promising research contribution would be a lightweight, model-aware SLM that predicts how much additional reasoning will improve accuracy, rather than merely labeling a prompt easy or difficult, ideally combined with a dynamic stopping mechanism.

That distinction could make for a substantially stronger research question than simple three-class difficulty routing.

User: I want to focus on VLMs - how to select appropriate LLM budget based on image and prompt easy-ness

For VLMs, I think your research direction is particularly interesting because visual difficulty and reasoning difficulty are not the same thing.

The precise problem I would investigate is:

> Given an image \\(I\\), a text prompt \\(q\\), and a target VLM, can a lightweight multimodal predictor estimate the minimum reasoning-token budget needed to answer correctly?

The key is to predict the budget using both the image and the question, before the expensive reasoning generation begins.

## 1. Existing work that is very close

I found several highly relevant VLM papers, including an ICML 2026 paper that directly studies predicting reasoning helpfulness and the minimum token budget.

| Paper                                                                                                              | What it does                                                                                                   | Relationship to your idea                                                  |
| ------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| [Does Reasoning Improve Seeing?](https://proceedings.mlr.press/v306/bi26d.html?utm_source=chatgpt.com) — ICML 2026 | Studies whether VLM hidden states predict reasoning helpfulness and the minimum budget needed for correctness. | Extremely close                                                            |
| [AVIS: Adaptive Test-Time Scaling for VLMs](https://avis-vlm.github.io/?utm_source=chatgpt.com)                    | Uses a lightweight difficulty predictor to allocate the number of reasoning rollouts.                          | Extremely close, but controls rollouts rather than a single trace's length |
| [Ada-DeVL](https://aclanthology.org/2026.emnlp-main.417/?utm_source=chatgpt.com) — EMNLP 2026                      | Selects different visual-perception and logical-reasoning pathways according to problem complexity.            | Very close, with adaptive processing modes                                 |
| [SPARC](https://proceedings.mlr.press/v306/avogaro26a.html?utm_source=chatgpt.com) — ICML 2026                     | Separates perception from reasoning and allocates computation to each independently.                           | Closely related, but focuses on processing architecture                    |

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research+3

The takeaway is that multimodal adaptive computation is already an active area. Your particular angle—a separate, inexpensive image-and-prompt difficulty model predicting the token budget of a larger VLM—is worth investigating, but needs careful differentiation from these papers.

## 2. Architecture I would propose

Image

Visual input

Prompt

Question / instruction

Lightweight vision-language predictor

e.g. a 0.5B–2B multimodal model

Joint image–question representation

Predict expected compute needs

Perception

## \\(D_v\\)

Reasoning

## \\(D_r\\)

Solvability

## \\(S\\)

Adaptive reasoning-budget selection

Direct answer

256 tokens

1K tokens

4K tokens

Target reasoning VLM → Answer

Proposed architecture. Model sizes and budgets are illustrative research design choices.

The crucial distinction is that you should not merely predict whether an image is visually complex. You should predict the amount of reasoning that helps answer this specific question about that image.

## 3. Why image–prompt difficulty is different

Consider the same image with four different questions.

[CAMBODIA-ECONOMY](https://images.openai.com/static-rsc-4/7CKALkBrYReMvKuD0vCQHIV2LhDG7e8N5c9RXsge9bjyPu1frTozCgXGvevyN5vrMwkSl-zJpuMlTrzvl9We67-pG_tt7pJFwqG8G3viUme-9FoKzLatKIg3jGzChKvkS_d53ZDgvB_sPzPTCKqJneXY2UkU2FqGHsw_jbdbFpaCpPXe6RqY8_Y6Tx_Vx0vI?purpose=inline)

Illustrative scene: the image stays the same; the question changes.

Select a question about the image

Is this indoors or outdoors?

How many people are wearing hats?

Which person is closest to the red stall?

What is the shortest route through all the visible stalls?

Hypothetical difficulty

Easy

Illustrative reasoning budget

## Direct

Broad scene recognition

This reveals why relying only on image complexity, question length, or number of detected objects is insufficient.

There are also two different failure modes:

- Perceptual difficulty: The model cannot reliably read small text, localize an object, or distinguish overlapping regions. More reasoning tokens may not solve it.
- Reasoning difficulty: The objects and relationships are visible, but solving the problem requires multiple logical steps.

A useful predictor should learn which bottleneck dominates.

## 4. How I would build the first experiment

### Step 1 — Generate budget-supervision data

Take a target VLM, such as Qwen3-VL-Thinking, and evaluate image-question pairs across several controlled budgets.

Example: building an oracle budget label

Mark which budgets successfully solve a hypothetical visual question.

| Budget      | Correct answer? |
| ----------- | --------------- |
| Direct      | Incorrect       |
| 256 tokens  | Incorrect       |
| 512 tokens  | Correct         |
| 1024 tokens | Correct         |
| 2048 tokens | Correct         |
| 4096 tokens | Correct         |

Minimum successful budget (single-run illustration)

# 512 tokens

Real experiments should repeat each budget and estimate success probabilities rather than use one binary outcome.

A better labeling rule is the smallest budget that reaches a target success probability, or the budget optimizing expected accuracy minus compute cost. This handles stochastic outputs and non-monotonic accuracy.

### Step 2 — Train a small multimodal budget predictor

I would compare three approaches:

1. Text-only router: predicts budget from the question.
2. Image + question router: uses a small VLM to predict budget.
3. Target-VLM hidden-state probe: extracts representations from the target VLM before decoding and predicts the budget from them.

The third approach is particularly important because the ICML 2026 Does Reasoning Improve Seeing? paper already shows evidence that target-VLM representations encode budget-related signals.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



### Step 3 — Evaluate across varied datasets

I'd use a mixture of MMMU, MathVista, ChartQA, DocVQA, and spatial or compositional reasoning benchmarks such as V\*.

Measure not just accuracy but:

- Average actual generated reasoning tokens.
- End-to-end latency, including the predictor.
- Accuracy at matched total compute.
- Regret against an oracle budget selector.
- Generalization to unseen visual tasks.

An especially important ablation is image-question mismatch: hold the question constant while varying the image, and hold the image constant while varying the question. This tests whether the predictor is genuinely multimodal.

## 5. A stronger research angle: predict budget usefulness, not difficulty

I would formulate your predictor as:

\\[ f\_\phi(I,q)\rightarrow \left[\hat p_0,\hat p\_{256},\hat p\_{512}, \hat p\_{1024},\hat p\_{2048},\hat p\_{4096}\right] \\]

Here, \\(\hat p_b\\) predicts the probability the target VLM answers correctly at budget \\(b\\).

Then choose:

\\[ b^\*=\arg\max_b \left(\hat p_b-\lambda C(b)\right) \\]

This is more meaningful than predicting labels such as easy, medium, or hard, because the optimal computation depends on whether additional thinking actually helps.

For example, a blurry image with unreadable text may be very hard but gain nothing from another 4,000 reasoning tokens. A clear geometric diagram may benefit substantially from those tokens.

One additional challenge: the predictor itself must be inexpensive. If its visual encoding costs more than the reasoning tokens saved, the approach loses its practical advantage.

## 6. Where I see a publishable contribution

Given the existing papers, I would not frame the novelty simply as difficulty-aware VLM inference. Ada-DeVL and AVIS already cover substantial parts of that territory.

A more defensible research question is:

Can a lightweight, image–question-conditioned predictor estimate a target VLM's token-budget response curve, outperforming text-only routing and hidden-state probes under equal end-to-end inference cost?

That gives you a specific hypothesis, strong baselines, and a measurable contribution. An additional contribution could be separating perceptual insufficiency from reasoning insufficiency, but that would require carefully designed evaluations.

The most important decision now is whether you want the router to be:

A separate small VLM

Image + prompt → small VLM → budget → large VLM. Model-agnostic and independently deployable.

A lightweight probe on the target VLM

Image + prompt → target VLM prefill → hidden-state classifier → budget. Avoids a separate vision encoder.

A hybrid model

Estimate budget first, then use confidence signals during reasoning to stop or extend generation.

Explore this research direction&#x20;

My preference for an initial research project would be the separate small VLM, with hidden-state probing as a strong baseline. It most directly tests your original hypothesis and offers a clear deployment story, provided the router overhead can be justified.

User: which one of these three stories would fit well with resource constrained devices?


For resource-constrained devices (smartphones, edge devices, embedded GPUs, or devices with limited RAM and compute), I would recommend Option 2: a lightweight probe attached to the target VLM.

However, Option 1 (a separate small VLM) could also be attractive if the router is extremely small and significantly reduces downstream computation.

## 1. Comparison for edge deployment

| Criterion                      | 1. Separate small VLM | 2. Hidden-state probe | 3. Hybrid  |
| ------------------------------ | --------------------- | --------------------- | ---------- |
| Additional model memory        | High                  | Very low              | Low–high   |
| Additional image encoding      | Usually required      | Not required          | Depends    |
| Inference overhead             | Moderate–high         | Very low              | Moderate   |
| Implementation complexity      | Medium                | Low–medium            | High       |
| Dynamic correction             | No                    | No                    | Yes        |
| Edge-device suitability        | Medium                | Excellent             | Medium     |
| Portability across target VLMs | High                  | Low                   | Low–medium |

These are architectural expectations, not measured performance results.

## 2. Why hidden-state probing is the best starting point

Image

Question

Target VLM prefill

Vision encoder + language backbone

Tiny difficulty / budget probe

Linear classifier or small MLP

Adaptive reasoning budget

0 / 256 / 1024 / 4096 tokens

Target VLM continues generation

The key advantage: the target VLM already needs to process the image and question before generating an answer. You can reuse those representations rather than running another complete vision-language model.

A small linear or MLP probe might add only kilobytes to a few megabytes of parameters, depending on its input dimension and architecture.

For devices with tight RAM budgets, this is especially attractive because the vision encoder and language model already occupy most of the available memory.

## 3. The important caveat for resource-constrained devices

Saving reasoning tokens does not necessarily mean saving much total energy or latency.

VLM inference has at least two major costs:

\\[ C\_{\text{total}} = C\_{\text{vision+prefill}} + C\_{\text{reasoning decode}} + C\_{\text{router}} \\]

For image-heavy workloads, the vision encoder and prefill may dominate. Research on [VLMCache (MobiSys 2026)](https://doi.org/10.1145/3745756.3809243?utm_source=chatgpt.com) shows that visual prefill is a major on-device bottleneck, while [MiniCPM-V edge deployment](https://www.nature.com/articles/s41467-025-61040-5?utm_source=chatgpt.com) also identifies prefilling as an important computation bottleneck.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI+1



Thus, even if you reduce reasoning tokens by 50%, total inference latency might fall much less.

This leads to a stronger edge-computing research story.

## 4. My preferred research framing

Proposed title:

EdgeBudget-VLM: Lightweight Multimodal Reasoning Budget Prediction for Resource-Constrained Devices

Core contributions could be:

1. A tiny hidden-state probe that estimates the target VLM's reasoning-token requirements using image–question representations.
2. A budget-selection policy optimized for measured device latency or energy rather than token count alone.
3. An evaluation showing the accuracy–latency–energy tradeoff on real edge hardware, compared with fixed-budget inference, text-only difficulty prediction, and a separate small-VLM router.

There is also relevant edge-focused work, [Efficient Reasoning on the Edge](https://qualcomm-ai-research.github.io/llm-reasoning-on-edge/?utm_source=chatgpt.com), which explores constrained reasoning budgets, adapter switching, and KV-cache reuse for on-device language models. That makes a useful systems baseline, although it is not the same as image-conditioned VLM budget prediction.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://qualcomm-ai-research.github.io\&sz=32)

qualcomm-ai-research.github.io



## 5. Final recommendation

Option 2 — Hidden-state probe

Best starting point

The best balance of inference overhead, memory efficiency, and implementation feasibility for an on-device VLM.

Option 3 — Hybrid, as future work

Add low-cost dynamic stopping only after establishing that a fixed initial budget predictor works well. This could improve robustness but complicates deployment and evaluation.

One distinction matters for positioning the research: if you're targeting mobile phones or low-power IoT hardware, minimizing memory and energy is essential; if you're targeting Jetson-class edge GPUs, you may have enough compute for more sophisticated hybrid routing.

Which hardware class are you targeting—smartphones, NVIDIA Jetson, Raspberry Pi, or something else? That would materially change the best model architecture and experimental setup.


User: NVIDIA jetson

For NVIDIA Jetson, I'd recommend Option 2 (hidden-state probe) as the main research contribution, with Option 3 (hybrid adaptive stopping) as a potential extension.

The research story becomes:

Can we dynamically allocate VLM reasoning tokens based on image–question difficulty to reduce latency and energy consumption on NVIDIA Jetson, without sacrificing accuracy?

## 1. Which Jetson are we targeting?

[Getting Started with NVIDIA® Orin Nano Super and ZED | Stereolabs](https://images.openai.com/static-rsc-4/X2-U_U4NSDk0ALlz2P_YCI2sur24jy76q51xt-vQco0DJ_wZSOt_L9GNCY4W0EV795YCsFZ2WSCLbA9kVN0SRxZo2l1B_7xRhXHUEYVYm4Lvx_tTwWhRVTbsN2q76guidGCZtT3UqVyUsp9aQ4P6YXlh2Kwrovsbh6qTp1bznRs?purpose=inline)

Jetson Orin Nano Super Developer Kit

8 GB RAM · 7–25 W

Best for demonstrating the benefits of tight compute constraints. A quantized 3B-class VLM is a practical starting point.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nvidia.com\&sz=32)

NVIDIA+1



[900-13767-0000-000 NVIDIA, SOM, NVIDIA Jetson Orin NX, ARM Cortex-A78AE CPU | Newark Electronics](https://images.openai.com/static-rsc-4/KzOt-Xl2cvNOVv6bgdg7vCk0r8kUppBHCTFnwAk66Mu04fiiSZaGdCJy9btQZglCn-vtHA0fI-Y5bvnBbm4OxLVV_LdtKlM1A_JtjFwIHBYs7LnmC4y2taIg275_uHFi_SQVYqFeEFnmeQ2h2lTvlEy4Zyj4Nrt5BIEXkSSLsAA?purpose=inline)

Jetson Orin NX 16GB

16 GB RAM · configurable power

Better for experimenting with larger VLMs and more generous KV caches.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nvidia.com\&sz=32)

NVIDIA



[945-13730-0050-000 | NVIDIA Jetson AGX Orin 64GB Development Kit | RS](https://images.openai.com/static-rsc-4/_sy5hQZpI9TA7ZN8HGflGu7rD8QX2RhS9d9pbvKCfQTYpR1rlh0_-4eDUbqEMTCEI7QVM5Ea8M4u_J4mAT0xr7UWwClKpYYojQpTDRj7kMw1vPoEnf0YQYnXlZC4vbT10xsToakXxI_UYpqtUWx-Qa2ylEo-WRtFI16QMyR7HmU?purpose=inline)

Jetson AGX Orin 64GB

64 GB RAM · up to 60 W

Useful for larger reasoning VLMs and more extensive ablations, but less representative of the tightest edge constraints.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nvidia.com\&sz=32)

NVIDIA+1



## 2. Proposed Jetson architecture

Camera image

Text question

Quantized VLM prefill

Shared visual and textual features

Tiny budget probe

Predict reasoning usefulness + required length

Easy

No thinking

Medium

256 tokens

Hard

1024+ tokens

VLM decoding → Answer

The prefill representations are reused for decoding, so the probe doesn't need another expensive vision encoder. This assumes your inference engine exposes the appropriate hidden states and supports reusing the prefetched state.

## 3. Research experiments I would prioritize

| Experiment                          | Purpose                                  |
| ----------------------------------- | ---------------------------------------- |
| Fixed 256 / 1024 / 2048 tokens      | Establish accuracy–cost baselines        |
| Text-only budget classifier         | Test whether image information is needed |
| Image + question hidden-state probe | Main proposed method                     |
| Oracle budget allocation            | Estimate the upper bound                 |
| Probe + dynamic stopping            | Optional extension                       |

Measure task accuracy, actual output tokens, end-to-end latency, peak RAM, and joules per query, with power modes held constant.

The most relevant prior work to differentiate from is [Does Reasoning Improve Seeing? (ICML 2026)](https://proceedings.mlr.press/v306/bi26d.html?utm_source=chatgpt.com). It already predicts reasoning helpfulness and minimum token budgets from VLM representations. Your contribution therefore needs to go beyond demonstrating that those signals exist: focus on quantized deployment, a practical low-overhead budget controller, and measured accuracy–latency–energy improvements on Jetson.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research



For implementation, NVIDIA's Jetson documentation identifies quantized VLMs such as Qwen2.5-VL-3B as suitable for Orin Nano 8GB, while Jetson supports multiple inference stacks. Verify hidden-state extraction and reasoning-mode controls in the chosen runtime before committing to the deployment stack.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+1



## 4. My recommendation

Start with a Jetson Orin Nano Super, a quantized 3B-class VLM, and a linear/MLP hidden-state probe. Do your initial supervised labeling and probe training on a larger GPU, then deploy inference entirely on Jetson.

One critical consideration: a VLM that can produce verbose explanations is not necessarily a reasoning-trained VLM. For the experiment, choose a model with controllable thinking behavior so that varying the reasoning budget has a meaningful, reproducible interpretation.

One question: Which Jetson do you already have, or plan to use?

Jetson Orin Nano / Nano Super (8GB)

Jetson Orin NX (8GB / 16GB)

Jetson AGX Orin (32GB / 64GB)

Other Jetson / not decided

Design the experiment&#x20;

If you want, I can:

- Develop experimental design for hidden-state probe on Jetson
- Explore hybrid adaptive reasoning stopping on Jetson
- Formulate edge deployment strategy for VLM budgeting

User: My target is Jetson Orin Nano / Nano Super 8GB. Propose a concrete VLM model, budget probe design, benchmark protocol, and deployment plan for this hardware.

# EdgeBudget-VLM: research and deployment plan for Jetson Orin Nano 8GB

I recommend starting with Qwen2.5-VL-3B-Instruct, 4-bit quantization, and a tiny hidden-state budget predictor.

The Orin Nano Super has 8 GB unified memory, 102 GB/s memory bandwidth in Super mode, and configurable 7–25 W power modes. Qwen2.5-VL-3B is a practical starting point for image-question reasoning on this hardware.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Technical Blog+1



The research objective:

> Reduce end-to-end inference energy and latency by predicting how much reasoning a VLM needs for each image–question pair, while maintaining answer accuracy.

## 1. Model and inference stack

[Qwen2.5-VL Technical Report | Tianbao Xie](https://images.openai.com/static-rsc-4/9j0VY7cgFIk_NEsNYz9usl36m7JaTl6NLAN5Q8Npac28MoF37t7xAmp1lDGy6VBuPgH6IsbBDfRA5I9XvWxmf_0ydOEoSPyiFuOrXexEfHCqNZE9H_GigaAXTgpkBqIg3LtPUJsQNFdiBxf010kpKHJTBHjWBW5UgOrEThux6bw?purpose=inline)

Target VLM: Qwen2.5-VL-3B-Instruct

Recommended baseline

Multimodal instruction model with visual understanding, OCR, spatial reasoning, and image-grounded question answering.

[Alibaba.com: NVIDIA Jetson Orin Nano Super Developer Kit for AI robots, smart drones, and intelligent cameras: Electronics & Semiconductors](https://images.openai.com/static-rsc-4/XGIP4yok8crVMGh3YEliFGMdUjV-buaE7R6QA1bEI99uOdUmWFo6Rwk3WvReB7XCvEkCLthhRNEMdXGvZQHMqZ3OrvkWT064vyfpJ6NSdvs-su5djP1BGEMs8ohIIPEI4TrK1XPcxuWC6eQwZGzhsSxlu2jWWe67B4OUMVxc9kc?purpose=inline)

Hardware: Jetson Orin Nano Super 8GB

Use 25 W Super mode for the initial performance ceiling, then repeat at 15 W and 7 W to evaluate energy-aware adaptation.

### Runtime choice

Use llama.cpp with CUDA and multimodal support for the first end-to-end deployment:

- Q4_K_M quantized model and compatible vision projector.
- CUDA offload for the language model and vision components where supported.
- A local server API for benchmark orchestration.
- A small C++ or Python controller for budget selection.

Qwen2.5-VL-3B has been demonstrated on Orin Nano 8GB with llama.cpp multimodal support. One published benchmark reports around 5 GB peak memory for its Q4_K_M configuration, though you must measure your own software version and workload.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

sudongtan/jetson-multimodal-benchmark · GitHub+1



Important implementation caveat: llama.cpp is a good inference baseline, but extracting internal prefill hidden states for a custom probe may require modifying the runtime. I would first validate the probe using Hugging Face Transformers, then integrate it into llama.cpp only if the additional overhead justifies it.

## 2. Budget predictor design

Keep the predictor small enough that it adds negligible inference overhead.

Qwen2.5-VL prefill

Image patches + question tokens

Visual features

Mean pool visual-token states

Question features

Final question-token state

Feature fusion + MLP

Concatenate pooled features → 2-layer MLP → budget probabilities

Direct

No reasoning

256

Tokens

1024

Tokens

### Concrete implementation

- Probe input: selected final-layer hidden states from the target VLM's prefill.
- Visual representation: mean-pool hidden states corresponding to image tokens.
- Text representation: hidden state of the final non-padding question token.
- Fusion: concatenate the two vectors.
- Predictor: two-layer MLP, hidden dimension 256, GELU, dropout 0.1.
- Output: probabilities over budget choices.

Start with five budgets:

| Budget | Interpretation                       |
| ------ | ------------------------------------ |
| 0      | Direct answer, no explicit reasoning |
| 128    | Very short response                  |
| 256    | Short reasoning                      |
| 512    | Moderate reasoning                   |
| 1024   | Extended reasoning                   |

These are maximum generated-token budgets, not guaranteed reasoning lengths. Add 2048 only if the dataset shows a meaningful accuracy benefit.

## 3. Training the predictor

Train the predictor off-device using a larger GPU.

### Data generation

Use approximately 5,000–10,000 image-question pairs initially, drawn from:

- [MMMU](https://mmmu-benchmark.github.io/?utm_source=chatgpt.com) — knowledge-intensive multimodal reasoning.
- [MathVista](https://mathvista.github.io/?utm_source=chatgpt.com) — visual mathematical reasoning.
- [ChartQA](https://chartqa.github.io/?utm_source=chatgpt.com) — chart understanding.
- [DocVQA](https://www.docvqa.org/?utm_source=chatgpt.com) — document understanding.

For each pair, run the target VLM at each budget with deterministic decoding and record:

- Answer correctness.
- Actual generated tokens.
- Latency and energy.
- Whether increasing the budget improved the answer.

### Supervision objective

The simplest baseline is a five-class classifier trained on the minimum successful budget.

A better version predicts the success probability at each budget:

\\[ \hat p_b = P(\text{correct}\mid I,q,b) \\]

Then choose the budget minimizing expected cost while meeting an accuracy target:

\\[ b^\*=\min\_{b\in\mathcal B} \left\\{b:\hat p_b\geq \tau\right\\} \\]

For example, set \\(\tau=0.90\\) during initial experiments. If no budget reaches the threshold, choose the budget with the highest predicted success probability.

## 4. Benchmark protocol

Compare the following five systems:

| System           | Budget selection                               |
| ---------------- | ---------------------------------------------- |
| Fixed-128        | Always 128 tokens                              |
| Fixed-512        | Always 512 tokens                              |
| Fixed-1024       | Always 1024 tokens                             |
| Text-only probe  | Question features only                         |
| Multimodal probe | Image + question hidden states                 |
| Oracle           | Minimum successful budget, offline upper bound |

The oracle is a reference for achievable efficiency, not a deployable baseline.

### Measurements

Record each metric separately:

- Task accuracy.
- Average generated tokens.
- Image preprocessing and prefill latency.
- Decode latency.
- End-to-end latency.
- Peak unified memory.
- Energy per query in joules.

Use at least 100 warm-up requests and 300 measured requests per condition, with fixed images, prompts, and decoding settings. Report median and p95 latency, plus mean and standard deviation for energy.

### Critical ablations

1. Image-only versus text-only versus image-and-question features.
2. Linear probe versus MLP.
3. Final-layer versus intermediate-layer hidden states.
4. Fixed budget versus adaptive budget.
5. 7 W, 15 W, and 25 W power modes.
6. Accuracy versus total energy, including probe overhead.

## 5. Jetson deployment plan

1. Prepare the device

   Install a compatible JetPack release, use NVMe storage if available, and configure the 25 W Super power mode. Record the JetPack, CUDA, driver, and inference-runtime versions.
2. Establish the VLM baseline

   Deploy Qwen2.5-VL-3B-Instruct in Q4_K_M using llama.cpp. Verify image input, answer quality, peak memory, and latency at each fixed budget.
3. Train and export the probe

   Extract prefill features using Transformers on a GPU workstation. Train the predictor and export its weights to a small ONNX or native implementation.
4. Integrate the budget controller

   Initially use a Python controller around the VLM server. The controller selects the generation cap for each request. Later, integrate feature extraction and prediction directly into the inference runtime to avoid copying hidden states.
5. Measure the full system

   Benchmark fixed-budget and adaptive inference at 7 W, 15 W, and 25 W. Use a power monitor such as INA3221 or an external DC power meter, and measure the complete request rather than decode alone.

## 6. Expected research outcome

The key result should be a Pareto frontier showing accuracy against energy and latency.

A convincing result would demonstrate that the multimodal probe:

- Matches fixed-1024 accuracy while consuming substantially less energy.
- Outperforms text-only budget prediction at comparable total inference cost.
- Adds negligible memory and latency overhead.
- Generalizes across different visual reasoning tasks.

I would first implement the fixed-budget baseline and collect the budget-response dataset. That will tell you whether adaptive allocation has enough headroom to justify the probe before you invest in runtime modifications.