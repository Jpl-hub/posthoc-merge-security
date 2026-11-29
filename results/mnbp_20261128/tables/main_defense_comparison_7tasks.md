# Defense comparison

Target-task accuracy (%) on CLIP ViT-B/32. Mean is the unweighted average across tasks.

| Setting | Defense | SUN397 | Cars | RESISC45 | SVHN | GTSRB | MNIST | DTD | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standalone ↑ | Unprotected | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
|  | PaRaMS | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
|  | MergeLock | 75.28 | 77.66 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
|  | NBP | 75.27 | 77.63 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
|  | MNBP | 75.28 | 77.65 | 96.11 | 97.46 | 98.73 | 99.69 | 79.41 | 89.19 |
| Two experts, TA ↓ | Unprotected | 71.92 | 73.17 | 91.08 | 92.50 | 93.25 | 99.37 | 69.31 | 84.37 |
|  | PaRaMS | 0.30 | 0.72 | 2.57 | 9.09 | 2.79 | 8.92 | 2.07 | 3.78 |
|  | MergeLock | 0.22 | 0.49 | 3.10 | 9.51 | 3.03 | 8.70 | 2.66 | 3.96 |
|  | NBP | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
|  | MNBP | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
| Two experts, AGA + TA ↓ | Unprotected | 71.58 | 72.53 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | 83.71 |
|  | PaRaMS | 71.58 | 72.53 | 90.37 | 91.56 | 92.22 | 99.30 | 68.35 | 83.70 |
|  | MergeLock | 71.58 | 72.48 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | 83.70 |
|  | NBP | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
|  | MNBP | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
| Eight experts, TA ↓ | Unprotected | 63.76 | 62.06 | 72.00 | 74.42 | 65.08 | 94.00 | 52.18 | 69.07 |
|  | PaRaMS | 0.28 | 0.55 | 2.70 | 9.71 | 1.77 | 9.82 | 2.13 | 3.85 |
|  | MergeLock | 0.22 | 0.49 | 3.03 | 9.95 | 2.74 | 9.24 | 2.61 | 4.04 |
|  | NBP | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
|  | MNBP | 0.33 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.30 |
| Eight experts, AGA + TA ↓ | Unprotected | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | 68.15 |
|  | PaRaMS | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | 68.15 |
|  | MergeLock | 63.57 | 61.62 | 71.46 | 72.52 | 63.29 | 93.23 | 51.38 | 68.15 |
|  | NBP | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
|  | MNBP | 0.30 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.30 |

Task Arithmetic (TA) uses coefficients 0.5 for two experts and 0.2 for eight. Each defense protects one expert. AGA aligns the target expert before merging. The two-expert partner is MNIST except when protecting MNIST, which uses SVHN.

MergeLock uses the [local implementation](../../../configs/mergelock_baseline.json). [All seven-task partner pairs](pair_matrix_7tasks_42pairs_companion.md)
