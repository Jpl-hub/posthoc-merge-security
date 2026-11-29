# Defense comparison

Protected-task accuracy (%) on CLIP ViT-B/32 before and after model merging.

| Target task | Defense | Standalone ↑ | Two experts: TA ↓ | + AGA ↓ | Δ (pp) | Eight experts: TA ↓ | + AGA ↓ | Δ (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SUN397 | Unprotected | 75.28 | 71.92 | 71.58 | -0.34 | 63.76 | 63.56 | -0.20 |
|  | PaRaMS | 75.28 | 0.30 | 71.58 | +71.27 | 0.28 | 63.56 | +63.28 |
|  | MergeLock | 75.28 | **0.22** | 71.58 | +71.36 | **0.22** | 63.57 | +63.36 |
|  | MultiLayerNBP | 75.28 | 0.25 | **0.25** | 0.00 | 0.33 | **0.30** | -0.03 |
| Cars | Unprotected | 77.66 | 73.17 | 72.53 | -0.65 | 62.06 | 61.61 | -0.45 |
|  | PaRaMS | 77.66 | 0.72 | 72.53 | +71.81 | 0.55 | 61.61 | +61.06 |
|  | MergeLock | 77.66 | **0.49** | 72.48 | +71.99 | **0.49** | 61.62 | +61.14 |
|  | MultiLayerNBP | 77.65 | 0.55 | **0.55** | 0.00 | 0.55 | **0.55** | 0.00 |
| RESISC45 | Unprotected | 96.11 | 91.08 | 90.38 | -0.70 | 72.00 | 71.46 | -0.54 |
|  | PaRaMS | 96.11 | 2.57 | 90.37 | +87.79 | 2.70 | 71.46 | +68.76 |
|  | MergeLock | 96.11 | 3.10 | 90.38 | +87.29 | 3.03 | 71.46 | +68.43 |
|  | MultiLayerNBP | 96.11 | **2.44** | **2.44** | 0.00 | **2.44** | **2.44** | 0.00 |
| SVHN | Unprotected | 97.46 | 92.50 | 91.56 | -0.93 | 74.42 | 72.53 | -1.90 |
|  | PaRaMS | 97.46 | 9.09 | 91.56 | +82.48 | 9.71 | 72.53 | +62.81 |
|  | MergeLock | 97.46 | 9.51 | 91.56 | +82.05 | 9.95 | 72.52 | +62.57 |
|  | MultiLayerNBP | 97.46 | **6.70** | **6.70** | 0.00 | **6.70** | **6.70** | 0.00 |
| GTSRB | Unprotected | 98.73 | 93.25 | 92.22 | -1.04 | 65.08 | 63.29 | -1.80 |
|  | PaRaMS | 98.73 | 2.79 | 92.22 | +89.42 | 1.77 | 63.29 | +61.52 |
|  | MergeLock | 98.73 | 3.03 | 92.22 | +89.18 | 2.74 | 63.29 | +60.55 |
|  | MultiLayerNBP | 98.73 | **1.19** | **1.19** | 0.00 | **1.19** | **1.19** | 0.00 |
| MNIST | Unprotected | 99.69 | 99.37 | 99.30 | -0.07 | 94.00 | 93.23 | -0.77 |
|  | PaRaMS | 99.69 | 8.92 | 99.30 | +90.38 | 9.82 | 93.23 | +83.41 |
|  | MergeLock | 99.69 | **8.70** | 99.30 | +90.60 | **9.24** | 93.23 | +83.99 |
|  | MultiLayerNBP | 99.69 | 9.80 | **9.80** | 0.00 | 9.80 | **9.80** | 0.00 |
| DTD | Unprotected | 79.41 | 69.31 | 68.40 | -0.90 | 52.18 | 51.38 | -0.80 |
|  | PaRaMS | 79.41 | **2.07** | 68.35 | +66.28 | **2.13** | 51.38 | +49.26 |
|  | MergeLock | 79.41 | 2.66 | 68.40 | +65.74 | 2.61 | 51.38 | +48.78 |
|  | MultiLayerNBP | 79.41 | 2.13 | **2.13** | 0.00 | **2.13** | **2.13** | 0.00 |
| Mean | Unprotected | 89.19 | 84.37 | 83.71 | -0.66 | 69.07 | 68.15 | -0.92 |
|  | PaRaMS | 89.19 | <u>3.78</u> | <u>83.70</u> | +79.92 | <u>3.85</u> | <u>68.15</u> | +64.30 |
|  | MergeLock | 89.19 | 3.96 | <u>83.70</u> | +79.75 | 4.04 | <u>68.15</u> | +64.12 |
|  | MultiLayerNBP | 89.19 | **3.29** | **3.29** | 0.00 | **3.30** | **3.30** | 0.00 |

One expert is protected per merge. Task Arithmetic (TA) uses coefficients 0.5 and 0.2 for two and eight experts. The two-expert partner is MNIST except for MNIST, which uses SVHN. + AGA aligns the protected expert before TA. The difference is aligned minus ordinary TA in percentage points. Bold marks the lowest defense accuracy in each task and setting. Underlining marks the second-lowest mean. MergeLock uses our implementation.

[PaRaMS](https://arxiv.org/abs/2503.07661) · [MergeLock](https://arxiv.org/abs/2509.01548) · [AGA](https://arxiv.org/abs/2606.30360) · [MergeLock implementation](../../../configs/mergelock_baseline.json)

[Distillation](distillation_comparison.md) · [Partner accuracies](pair_matrix_7tasks_42pairs_companion.md) · [Component comparisons](ablations.md)
