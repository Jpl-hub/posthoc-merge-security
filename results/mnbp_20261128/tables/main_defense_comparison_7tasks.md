# Defense comparison

Protected-task accuracy (%) on CLIP ViT-B/32 under ordinary merging, alignment and distillation.

| Setting | Defense | Protocol | SUN397 | Cars | RESISC45 | SVHN | GTSRB | MNIST | DTD | Mean | AGA gain (pp) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone ↑ | Unprotected | — | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |  |
|  | PaRaMS | — | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |  |
|  | MergeLock | — | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |  |
|  | MultiLayerNBP | — | 75.28 | 77.65 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |  |
| Two experts ↓ | Unprotected | TA | 71.92 | 73.17 | 91.08 | 92.50 | 93.25 | 99.37 | 69.31 | 84.37 |  |
|  |  | AGA + TA | 71.58 | 72.53 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | 83.71 | -0.66 |
|  | PaRaMS | TA | 0.30 | 0.72 | 2.57 | 9.09 | 2.79 | 8.92 | 2.07 | <u>3.78</u> |  |
|  |  | AGA + TA | 71.58 | 72.53 | 90.37 | 91.56 | 92.22 | 99.30 | 68.35 | <u>83.70</u> | +79.92 |
|  | MergeLock | TA | 0.22 | 0.49 | 3.10 | 9.51 | 3.03 | 8.70 | 2.66 | 3.96 |  |
|  |  | AGA + TA | 71.58 | 72.48 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | <u>83.70</u> | +79.75 |
|  | MultiLayerNBP | TA | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | **3.29** |  |
|  |  | AGA + TA | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | **3.29** | 0.00 |
| Eight experts ↓ | Unprotected | TA | 63.76 | 62.06 | 72.00 | 74.42 | 65.08 | 94.00 | 52.18 | 69.07 |  |
|  |  | AGA + TA | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | 68.15 | -0.92 |
|  | PaRaMS | TA | 0.28 | 0.55 | 2.70 | 9.71 | 1.77 | 9.82 | 2.13 | <u>3.85</u> |  |
|  |  | AGA + TA | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | <u>68.15</u> | +64.30 |
|  | MergeLock | TA | 0.22 | 0.49 | 3.03 | 9.95 | 2.74 | 9.24 | 2.61 | 4.04 |  |
|  |  | AGA + TA | 63.57 | 61.62 | 71.46 | 72.52 | 63.29 | 93.23 | 51.38 | <u>68.15</u> | +64.12 |
|  | MultiLayerNBP | TA | 0.33 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | **3.30** |  |
|  |  | AGA + TA | 0.30 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | **3.30** | 0.00 |
| Two experts, distillation ↓ | Unprotected | ProDistill | — | — | — | 96.73 | — | 99.45 | 73.14 | 89.77 |  |
|  | PaRaMS | ProDistill | — | — | — | 66.22 | — | 89.27 | 7.29 | <u>54.26</u> |  |
|  | MultiLayerNBP | ProDistill | — | — | — | 6.70 | — | 9.80 | 2.13 | **6.21** |  |

One expert is protected per merge. Task Arithmetic (TA) uses 0.5 for two experts and 0.2 for eight. The two-expert partner is MNIST except for MNIST, which is paired with SVHN.

AGA gain is the aligned mean minus the TA mean, in percentage points. Bold and underline mark the lowest and second-lowest defense means within each merged setting.

ProDistill uses 64 unlabeled images per task and a fixed final readout. Its mean covers the three measured tasks. MergeLock uses our implementation and has no distillation measurement.

[PaRaMS](https://arxiv.org/abs/2503.07661) · [MergeLock](https://arxiv.org/abs/2509.01548) · [AGA](https://arxiv.org/abs/2606.30360) · [ProDistill](https://proceedings.mlr.press/v267/xu25r.html)

BibTeX keys: wei2025params, wang2025mergelock, guo2026aga, xu2025prodistill.

[MergeLock implementation](../../../configs/mergelock_baseline.json) · [PaRaMS distillation counts](../../attack_generalization_20261028/prodistill/summary.json) · [MultiLayerNBP distillation counts](../artifacts/matched_readout_and_cars.json) · [Partner accuracies](pair_matrix_7tasks_42pairs_companion.md) · [Component comparisons](ablations.md)
