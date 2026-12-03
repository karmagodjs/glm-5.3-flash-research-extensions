# Build & Train GLM-5.3-Flash From Scratch: A Reproduction and Extension

- **[Hugging Face Weights](https://huggingface.co/Dhruvnimesh/glm-5.3-flash-25m-from-scratch)**

This repository is a comprehensive reproduction and extension of the excellent [GLM-5.3-Flash from-scratch project](https://github.com/vukrosic/glm-5.3-flash-from-scratch) by Vuk Rosić. 

Inspired by his clear architecture design and executable-reward RL pipeline, this project dives deeper into statistical validation, multimodal vision integration, and the mechanistic analysis of decoding failures. It serves as both a learning journey and a rigorous exploration of small-scale language model dynamics.

## 🏆 Key Results & Extensions

Building upon the original pipeline, this project achieved the following results through extended training regimes and statistical analysis:

- **96.9% Pass@1** on a held-out coding benchmark using Best-of-16 sampling.
- **95.3% Greedy Pass@1** achieved through pretraining alone across 8 distinct function families.
- **Exact statistical replication** of the pretraining ordering effect (+9.6 points, p=0.00195) across 10 paired seeds, validating the original findings.
- **Vision Extension:** Successfully integrated a GLM-faithful vision encoder, reaching 51% accuracy in a full 25.7M multimodal integration pilot.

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