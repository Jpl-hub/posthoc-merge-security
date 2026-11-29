# Defense comparison

Protected-task accuracy (%) before and after merging on CLIP ViT-B/32. Mean gives equal weight to each task.

| Setting | Defense | Protocol | SUN397 | Cars | RESISC45 | SVHN | GTSRB | MNIST | DTD | Mean |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone ↑ | Unprotected | — | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
|  | PaRaMS | — | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
|  | MergeLock | — | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
|  | MultiLayerNBP | — | 75.28 | 77.65 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
| Two experts ↓ | Unprotected | TA | 71.92 | 73.17 | 91.08 | 92.50 | 93.25 | 99.37 | 69.31 | 84.37 |
|  |  | AGA + TA | 71.58 | 72.53 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | 83.71 |
|  | PaRaMS | TA | 0.30 | 0.72 | 2.57 | 9.09 | 2.79 | 8.92 | 2.07 | 3.78 |
|  |  | AGA + TA | 71.58 | 72.53 | 90.37 | 91.56 | 92.22 | 99.30 | 68.35 | 83.70 |
|  | MergeLock | TA | 0.22 | 0.49 | 3.10 | 9.51 | 3.03 | 8.70 | 2.66 | 3.96 |
|  |  | AGA + TA | 71.58 | 72.48 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | 83.70 |
|  | MultiLayerNBP | TA | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
|  |  | AGA + TA | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
| Eight experts ↓ | Unprotected | TA | 63.76 | 62.06 | 72.00 | 74.42 | 65.08 | 94.00 | 52.18 | 69.07 |
|  |  | AGA + TA | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | 68.15 |
|  | PaRaMS | TA | 0.28 | 0.55 | 2.70 | 9.71 | 1.77 | 9.82 | 2.13 | 3.85 |
|  |  | AGA + TA | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | 68.15 |
|  | MergeLock | TA | 0.22 | 0.49 | 3.03 | 9.95 | 2.74 | 9.24 | 2.61 | 4.04 |
|  |  | AGA + TA | 63.57 | 61.62 | 71.46 | 72.52 | 63.29 | 93.23 | 51.38 | 68.15 |
|  | MultiLayerNBP | TA | 0.33 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.30 |
|  |  | AGA + TA | 0.30 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.30 |

Task Arithmetic (TA) uses coefficients 0.5 for two experts and 0.2 for eight. Each defense protects one expert. AGA aligns the target expert before merging. The two-expert partner is MNIST except when protecting MNIST, which uses SVHN.

MergeLock uses the [local implementation](../../../configs/mergelock_baseline.json). [All seven-task partner pairs](pair_matrix_7tasks_42pairs_companion.md) · [Internal comparison and component ablations](ablations.md)
