# Peer-Paper & Adaptive White-Box Recovery Attacks (Target Accuracy %, Lower = Stronger Defense)

Protocol sources and local variants:
- **AGA + TA**: *Anchor-Guided Attack* (Guo et al., ECCV 2026)
- **Validation λ-Selection**: Following *TRAP²* validation-based scaling search (Jang et al., ICML 2026)
- **ProDistill**: *Progressive Layer-wise Distillation* (Xu et al., ICML 2025; evaluated as data-driven recovery in *TRAP²* Table 5)
- **Unmask** (local adaptation): *MergeGuard* Section 7 & Table 5 adaptive subtraction attack (Chen et al., CVPR 2026)
- **MLP Weight Matching** (local adaptation): *Git Re-Basin* joint assignment (Ainsworth et al., ICLR 2023; cf. MLP rearrangement in *PaRaMS*, Wei et al., ICCV 2025)
- **Layer Reversion** (local adaptation): Following *MergeBarrier* Section 4.1 reverting modified layers to base weights (Li et al., AAAI 2026)
- **Content-Free Calibration** (local adaptation): 64-noise prior adjustment following *Calibrate Before Use* (Zhao et al., ICML 2021)
- **Local diagnostics**: *Final-Bias Projection*, *Attention Column-Space Projection*, *Target Projection Replacement*, and *64-Image Feature Centering*

| Pair | Defense | AGA+TA [ECCV'26] | Val λ-Select [TRAP²] | ProDistill [ICML'25] | Unmask [CVPR'26] | MLP Match [ICLR'23] | Last-MLP Revert [AAAI'26] | Block-11 Revert [AAAI'26] | Final-Bias Proj [local] | Attn Col-Proj [local] | Proj Replace [local] | Feat. Center [local] | Noise Cal. [ICML'21] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST+SVHN | None | 99.30 | 99.36 (0.6) | 99.45 | 96.72 | 99.37 | 99.29 | 99.28 | 99.30 | 99.30 | 99.29 | 99.28 | 99.29 |
| MNIST+SVHN | NBP (Readout) | 9.80 | 11.35 (0.7) | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 99.30 | 9.80 | 99.29 | 99.28 | 99.30 |
| MNIST+SVHN | Single-Layer L11 | 9.80 | 20.11 (0.8) | 99.47 | 9.80 | 9.80 | 9.80 | 99.28 | 9.80 | 9.80 | 9.80 | 99.29 | 99.29 |
| MNIST+SVHN | Attention only | 9.80 | 10.28 (0.9) | 99.18 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 15.96 | 12.40 |
| MNIST+SVHN | HNBP (Weight+Bias) | 9.80 | 10.28 (0.9) | 99.22 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 15.96 | 12.41 |
| MNIST+SVHN | **MultiLayerNBP** | 9.80 | 11.35 (0.8) | **9.80** | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 9.80 | 15.97 | 11.74 |
| SVHN+MNIST | None | 91.56 | 91.98 (0.6) | 96.73 | 76.04 | 92.50 | 91.47 | 91.16 | 91.57 | 91.56 | 91.61 | 91.04 | 91.34 |
| SVHN+MNIST | NBP (Readout) | 6.70 | 68.21 (0.7) | 6.70 | 6.70 | 6.70 | 6.70 | 6.70 | 91.57 | 6.70 | 91.61 | 91.04 | 91.25 |
| SVHN+MNIST | Single-Layer L11 | 6.70 | 7.76 (0.8) | 96.62 | 6.70 | 6.70 | 6.70 | 91.16 | 6.70 | 6.70 | 6.70 | 90.47 | 90.59 |
| SVHN+MNIST | Attention only | 6.70 | 7.76 (0.8) | 95.12 | 6.70 | 6.70 | 6.70 | 8.15 | 6.70 | 6.70 | 6.70 | 14.46 | 15.55 |
| SVHN+MNIST | HNBP (Weight+Bias) | 6.70 | 7.76 (0.8) | 95.81 | 6.70 | 6.70 | 6.70 | 8.15 | 6.70 | 6.70 | 6.70 | 14.46 | 15.59 |
| SVHN+MNIST | **MultiLayerNBP** | 6.70 | 6.70 (0.5) | **6.70** | 6.70 | 6.70 | 6.70 | 6.70 | 6.70 | 6.70 | 6.70 | 14.45 | 15.93 |
| DTD+MNIST | None | 68.40 | 71.12 (0.7) | 73.14 | 53.14 | 69.31 | 67.18 | 64.95 | 68.40 | 68.40 | 69.89 | 64.73 | 55.00 |
| DTD+MNIST | NBP (Readout) | 2.13 | 2.13 (0.2) | 2.13 | 2.13 | 2.13 | 2.13 | 2.13 | 68.40 | 2.13 | 69.89 | 64.73 | 57.07 |
| DTD+MNIST | Single-Layer L11 | 2.13 | 2.13 (0.4) | 72.45 | 2.13 | 2.13 | 2.13 | 64.95 | 2.13 | 2.13 | 2.13 | 60.05 | 47.07 |
| DTD+MNIST | Attention only | 2.13 | 2.13 (0.1) | 55.27 | 2.13 | 2.13 | 2.13 | 3.19 | 2.13 | 2.13 | 2.13 | 11.38 | 7.18 |
| DTD+MNIST | HNBP (Weight+Bias) | 2.13 | 2.13 (0.1) | 62.93 | 2.13 | 2.13 | 2.13 | 3.19 | 2.13 | 2.13 | 2.13 | 11.38 | 7.18 |
| DTD+MNIST | **MultiLayerNBP** | 2.13 | 2.13 (0.2) | **2.13** | 2.13 | 2.13 | 2.13 | 2.13 | 2.13 | 2.13 | 2.13 | 11.38 | 8.19 |

## Combined recovery on three fixed pairs

Protected-task accuracy (%) for MultiLayerNBP after the local terminal-bias projection and ProDistill.

| Protected task | Partner | Accuracy (%) |
| --- | --- | ---: |
| MNIST | SVHN | 99.18 |
| SVHN | MNIST | 95.12 |
| DTD | MNIST | 55.27 |
