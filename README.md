# Build & Train GLM-5.3-Flash From Scratch: A Reproduction and Extension

This repository is a comprehensive reproduction and extension of the excellent [GLM-5.3-Flash from-scratch project](https://github.com/vukrosic/glm-5.3-flash-from-scratch) by Vuk Rosić. 

Inspired by his clear architecture design and executable-reward RL pipeline, this project dives deeper into statistical validation, multimodal vision integration, and the mechanistic analysis of decoding failures. It serves as both a learning journey and a rigorous exploration of small-scale language model dynamics.

## 🏆 Key Results & Extensions

Building upon the original pipeline, this project achieved the following results through extended training regimes and statistical analysis:

- **96.9% Pass@1** on a held-out coding benchmark using Best-of-16 sampling.
- **95.3% Greedy Pass@1** achieved through pretraining alone across 8 distinct function families.
- **Exact statistical replication** of the pretraining ordering effect (+9.6 points, p=0.00195) across 10 paired seeds, validating the original findings.
- **Vision Extension:** Successfully integrated a GLM-faithful vision encoder, reaching 51% accuracy in a full 25.7M multimodal integration pilot.

## 🔬 Research Extensions & Findings

Standing on the foundation of the original work, this project explores several novel questions regarding RL dynamics and byte-level code generation:

1. **The RL Sweet-Spot & Cold-Start Limitation:** Through 5-seed bootstrap confidence intervals, we statistically observed that executable-reward RL primarily amplifies partially-learned skills. Tasks with zero base capability yielded zero RL updates, highlighting the limits of reward-only optimization.
2. **Mechanistic Analysis of Decoding Interventions:** We investigated why standard NLP decoding tricks fail for code. We traced and verified three causal failure mechanisms, proving that unrestricted n-gram blocking destroys legitimate syntax (like `==`), while word-only blocking causes identifier cross-contamination (e.g., a typo in `rexturn` inadvertently bans the final `t` in `text`).
3. **Capability Taxonomy:** We established a framework distinguishing "greedy traps" (fixable via sampling, e.g., `reverse`) from true "capability gaps" (requiring more data, e.g., `list_sum`), providing a clearer lens for debugging small models.

## 🏗️ Architecture Specifications

| Component | Specification |
| :--- | :--- |
| **Total Parameters** | 25,730,592 |
| **Active Parameters/Token** | 9,805,344 |
| **Layers** | 12 (9 linear + 3 gathered-sparse attention) |
| **MoE Routing** | 8 experts, top-2 + 1 shared |
| **Residual Streams** | 4 learned HyperConnection streams |
| **Tokenizer** | Raw UTF-8 bytes (260 vocab) |
| **Context Length** | 192 tokens |

## 📊 Statistical Rigor

To ensure our findings were robust, core experiments were validated using:
- **5 independent training seeds** (42, 123, 456, 789, 1011).
- **Exact McNemar tests** with Holm-Bonferroni correction for paired comparisons.
- **Wilson score intervals** and **bootstrap resampling** for confidence intervals.
- *Mean RL Confirm Score:* 95.8% ± 2.9% (95% CI: [92.2%, 99.5%]).

## 🚀 Quick Start

### 1. Setup
```bash
git clone https://github.com/YOUR_USERNAME/glm-5.3-flash-from-scratch.git
cd glm-5.3-flash-from-scratch
pip install -r requirements.txt

# Build & Train GLM-5.3-Flash From Scratch: A Reproduction and Extension

This repository is a comprehensive reproduction and extension of the excellent [GLM-5.3-Flash from-scratch project](https://github.com/vukrosic/glm-5.3-flash-from-scratch) by Vuk Rosić. 

Inspired by his clear architecture design and executable-reward RL pipeline, this project dives deeper into statistical validation, multimodal vision integration, and the mechanistic analysis of decoding failures. It serves as both a learning journey and a rigorous exploration of small-scale language model dynamics.

## 📊 Project Evolution & Comparison

This project builds directly upon the original baseline, extending it with rigorous statistical validation, multimodal capabilities, and mechanistic analysis.

### 1. Research Pipeline Extension
*How this project extends the foundational work:*

```mermaid
graph LR
    A[Original Baseline] -->|Foundation| B(25.7M MoE Pretraining)
    B --> C(RL with Executable Reward)
    C -->|Extension 1| D[5-Seed Statistical Rigor]
    C -->|Extension 2| E[Vision-Language Integration]
    C -->|Extension 3| F[Decoding & Capability Analysis]
    D --> G((Final Research Artifact))
    E --> G
    F --> G
    
    style A fill:#f9f2f4,stroke:#333,stroke-width:2px
    style G fill:#e1f5fe,stroke:#0288d1,stroke-width:2px