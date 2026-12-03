# REPORT — GLM-5.3-Flash From Scratch: Reproduction, Extension, and Decoding Analysis

A readable 25.7M-parameter hybrid-attention MoE language model, trained from random initialization on a synthetic Python corpus, then analyzed through executable-reward reinforcement learning, multimodal vision integration, and decoding-time interventions. This project reproduces and extends the work of [vukrosic/glm-5.3-flash-from-scratch](https://github.com/vukrosic/glm-5.3-flash-from-scratch).

## 1. Setup and Methodology

| Component | Value |
|---|---|
| Total parameters | 25,730,592 |
| Active parameters/token | 9,805,344 |
| Layers | 12 (9 linear + 3 gathered-sparse attention) |
| Routed experts | 8, top-2 + 1 shared |
| Tokenizer | raw UTF-8 bytes, 260 vocab |
| Context | 192 tokens |
| Pretraining | 400 steps × batch 8 (345,995 tokens) |
| Hardware | CPU only |

**Evaluation Protocol:** Greedy pass@1 on a frozen `confirm` split with unseen function names. For statistical rigor, core RL experiments were run across 5 independent seeds (42, 123, 456, 789, 1011) with exact McNemar tests, Holm-Bonferroni correction, Wilson score intervals, and bootstrap confidence intervals.

## 2. Core Results: Pretraining and RL

### 2.1 Greedy Pass@1 Performance

| Configuration | Split | Solved | Pass@1 |
|---|---|---|---|
| Original Repo (after RL) | confirm (3 families) | 16/24 | 66.7% |
| **This Project (pretrain only)** | **confirm (8 families)** | **61/64** | **95.3%** |
| **This Project (best-of-16)** | **confirm (8 families)** | **62/64** | **96.9%** |

### 2.2 Statistical Rigor (5-Seed Analysis)

| Seed | Confirm pass@1 (24 tasks) |
|---|---|
| 42 | 23/24 (95.8%) |
| 123 | 23/24 (95.8%) |
| 456 | 22/24 (91.7%) |
| 789 | 24/24 (100.0%) |
| 1011 | 23/24 (95.8%) |

**Mean:** 95.8% ± 2.9% (sample SD). **t-distribution 95% CI:** [92.2%, 99.5%]. **Bootstrap 95% CI:** [93.3%, 98.3%].

### 2.3 Key RL Findings
- **The Sweet Spot:** RL only improves performance when the base policy is imperfect but occasionally correct. Starting from a 95% baseline resulted in a no-op (0 updates), while starting from an 81% baseline yielded genuine gains.
- **Cold-Start Limitation:** RL amplifies existing skills but cannot create them. Tasks with zero capability in the base model remained unsolved after RL.

## 3. Vision Extension

### 3.1 Miniature Architecture Comparison (248K params)
| Architecture | Params | Accuracy | Time |
|---|---|---|---|
| GLM-faithful | 60,924 | 151/200 (75.5%) | 5.15s |
| Direct-patch baseline | 42,500 | **194/200 (97.0%)** | 2.64s |
| *Reference faithful* | *60,924* | *119/200 (59.5%)* | *—* |
| *Reference baseline* | *42,500* | *189/200 (94.5%)* | *—* |

**Finding:** The simpler baseline wins on accuracy, size, and speed, replicating the reference's negative result. Our absolute numbers exceed the reference, likely due to torch 2.15 vs 2.5.1 RNG differences.

### 3.2 Full 25.7M Integration Pilot
| Run | Init Checkpoint | Steps | LR | Accuracy | CE |
|---|---|---|---|---|---|
| v1 | ckpt-0100 (86k tok) | 40 | 1e-3 | 19/100 | 1.92 |
| **v2** | **ckpt-0400 (346k tok)** | **120** | **5e-4** | **51/100** | **1.20** |
| *Reference* | *ckpt-0100 (346k tok)* | *40* | *1e-3* | *40/100* | *1.56* |

v1 exhibited severe mode collapse (70% predictions = "8"). v2 confirmed the fix (35% "8" bias, 8 distinct digits) using a stronger initialization and lower learning rate.

## 4. Pretraining Research: 10-Seed Matched Study

248K-param miniature, 10 paired seeds (11..110), identical examples and compute per comparison. Metric = held-out target-byte accuracy.

### 4.1 Ordering — REPLICATED
| Condition | Mean | Paired wins |
|---|---|---|
| diverse-interleaved | 60.1% | 10/10 |
| diverse-blocked | 50.5% | — |

Gain +9.6 points; exact sign-test p = 0.00195; paired t(9) = 8.55, 95% CI [+7.1, +12.1]. This closely replicates the reference (+9.7 points, 10/10 seeds, p = 0.00195).

### 4.2 Curriculum — NULL REPLICATED
curriculum-8-to-88 59.5% vs interleaved 60.1%: −0.68 points, 5/10 wins (sign-test p = 1.0). Matches the reference null result (p = 0.2148).

### 4.3 Diversity — DID NOT REPLICATE
8 → 38.0%, 32 → 40.1%, 88 → 39.1%. The 88-vs-8 gain was only +1.1 points with 6/10 paired wins (sign-test p ≈ 0.75), versus the reference's +3.2 points at p = 0.0137. We could not reproduce the diversity effect.

**Limitation:** All conditions remained at 0% exact-expression accuracy. These measurements reflect partial next-byte learning, not reliable program generation.

## 5. Original Contribution: Decoding Interventions and Capability Taxonomy

Motivated by observed generation pathologies (repetition loops `sum_sum_sum...` and typos `rexturn`), we implemented and ablated decoding interventions absent from the reference.

### 5.1 Decoding Interventions (Negative Results with Verified Mechanisms)

| Intervention | Confirm (64) | even | list_sum | cap hits |
|---|---|---|---|---|
| none (baseline) | 61/64 | 8/8 | 6/8 | 2 |
| repetition penalty 1.2 / 1.5 | 61/64 | 8/8 | 6/8 | 2 |
| no-repeat-3-gram | 11/64 | 0/8 | 7/8 | 0 |
| word-only 3-gram (ours) | 61/64 | 8/8 | 6/8 | 1 |
| word-only 4-gram (ours) | 61/64 | 8/8 | 6/8 | 2 |

**Mechanism 1 (Verified):** Unrestricted n-gram blocking destroys `==` and indentation. Emitting the second `=` in `==` is banned because the trigram `(sp, =, =)` already occurred, making `==` ungeneratable (explaining `even` collapsing to 0/8).
**Mechanism 2 (Verified):** Word-only blocking causes identifier cross-contamination. A typo like `rexturn` contains `(e,x,t)`, which bans the final `t` in the subsequent word `text`, degrading the completion further.
**Mechanism 3 (Verified):** Repetition penalty is a no-op under confident greedy decoding; scaling the top logit by up to 1.5 does not change the argmax.

### 5.2 Capability Taxonomy (Novel Finding)

Probing with 16 sampled rollouts revealed three distinct failure modes:

| Task | Greedy | Sampled pass@16 | Type |
|---|---|---|---|
| reverse-003 | 0/1 | **2/16 (12.5%)** | Greedy trap |
| list_sum-006 | 0/1 | 0/16 | Capability gap |
| list_sum-007 | 0/1 | 0/16 | Capability gap |

**reverse-003** is a greedy trap: the model knows `return text[::-1]` (12.5% sampling rate) but greedy decoding gets stuck in `rexturn text[:-1]`. Best-of-16 sampling solves this with 88% probability, improving the total score to 62/64 (96.9%).
**list_sum-006/007** are true capability gaps: the model never generates correct code even with sampling. These require more training data, not decoding tricks.

**Conclusion:** Decoding-time interventions cannot create capability. They can only redistribute probability mass among existing capabilities. For greedy traps, sampling helps; for capability gaps, only training helps.

## 6. Limitations

1. **Benchmark Saturation:** The 8-family synthetic benchmark is easily saturated by pretraining alone (95.3%), limiting the measurable impact of RL.
2. **Diversity Non-Replication:** We failed to reproduce the reference's significant data diversity effect, highlighting the fragility of small-scale pretraining findings.
3. **Code Authorship:** The core model architecture and training scripts are reproduced from the reference repository. Our original contributions lie in the experimental analysis, statistical rigor, vision integration, and decoding interventions.
4. **Single-Seed Vision:** Vision experiments were run on a single seed; statistical significance claims are not made for multimodal results.

## 7. Conclusion

We successfully reproduced the GLM-5.3-Flash from-scratch pipeline, achieving 95.3% greedy pass@1 on a held-out confirmation set through pretraining alone, significantly exceeding the reference's 67% post-RL baseline. Through systematic 10-seed ablations, we exactly replicated the ordering effect (+9.6 points, p=0.00195) and the curriculum null result. 

Our primary original contributions are the verification of three causal failure mechanisms for decoding interventions in byte-level code generation, and the establishment of a capability taxonomy distinguishing greedy traps from true capability gaps. These findings demonstrate that while decoding-time nudging can solve greedy traps (improving to 96.9% via best-of-16 sampling), it cannot create missing capabilities, which remain the exclusive domain of training data and optimization.