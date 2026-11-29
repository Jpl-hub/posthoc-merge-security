# Defense comparison on seven CLIP ViT-B/32 tasks

Protected-task accuracy (%). The seven task columns show AGA + Task Arithmetic (TA). Means weight each task equally. Lower merged accuracy indicates stronger protection.

| Experts | Defense | TA mean | SUN397 | Cars | RESISC45 | SVHN | GTSRB | MNIST | DTD | AGA + TA mean |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | None | 84.37 | 71.58 | 72.53 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | 83.71 |
| 2 | PaRaMS | 3.78 | 71.58 | 72.53 | 90.37 | 91.56 | 92.22 | 99.30 | 68.35 | 83.70 |
| 2 | MergeLock | 3.96 | 71.58 | 72.48 | 90.38 | 91.56 | 92.22 | 99.30 | 68.40 | 83.70 |
| 2 | NBP | 3.29 | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
| 2 | MNBP | 3.29 | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
| 8 | None | 69.07 | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | 68.15 |
| 8 | PaRaMS | 3.85 | 63.56 | 61.61 | 71.46 | 72.53 | 63.29 | 93.23 | 51.38 | 68.15 |
| 8 | MergeLock | 4.04 | 63.57 | 61.62 | 71.46 | 72.52 | 63.29 | 93.23 | 51.38 | 68.15 |
| 8 | NBP | 3.29 | 0.25 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.29 |
| 8 | MNBP | 3.30 | 0.30 | 0.55 | 2.44 | 6.70 | 1.19 | 9.80 | 2.13 | 3.30 |

Two experts: coefficient 0.5, with MNIST as companion except for MNIST, which uses SVHN. Eight experts: coefficient 0.2, with one protected expert per run. AGA aligns that expert only.

PaRaMS uses its author-default transformation. MergeLock uses the [documented local implementation](../../../configs/mergelock_baseline.json). NBP is the terminal-only reference. [Standalone results](main_comparison_7tasks.md) · [All seven-task partner pairs](pair_matrix_7tasks_42pairs_companion.md).
