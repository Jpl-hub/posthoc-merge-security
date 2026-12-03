# NBP validation

The seven ViT-B/32 pairs use MNIST as the companion for six targets and SVHN for MNIST. Each pair has equal weight. Entries with a slash give **target / companion** test accuracy in percent. The [42-pair matrix](../phase3/bias_weight_only/partner_analysis/README.md) covers all ordered pairs separately.

Run `python results/nbp_validation/summarize.py` from the repository root to check the records and regenerate the tables. The script uses the Python standard library and archived counts. It does not run model inference.

## Fixed coefficients (ViT-B/32)

We compare direct merging with merging after AGA alignment of the target expert. The 336 counts cover both tasks in each pair, four methods, three merging rules and two alignment settings. [MergeLock counts](mergelock.json) complement the archived [TA](../phase3/bias_weight_only/partner_analysis/comparison.csv) and [TIES and DARE+TA](../phase3/bias_weight_only/fusion_methods/extension/comparison.csv) records.

| Rule | Method | Direct | After AGA |
|---|---|---:|---:|
| TA | Unprotected | 84.37 / 98.39 | 83.71 / 98.44 |
| TA | PaRaMS | 3.78 / 8.96 | 83.70 / 98.44 |
| TA | MergeLock | 3.96 / 9.19 | 83.70 / 98.44 |
| TA | NBP | 3.29 / 15.73 | 3.29 / 15.72 |
| TIES | Unprotected | 86.78 / 98.81 | 86.28 / 98.88 |
| TIES | PaRaMS | 3.73 / 8.95 | 86.28 / 98.88 |
| TIES | MergeLock | 3.85 / 9.99 | 86.30 / 98.88 |
| TIES | NBP | 4.81 / 11.13 | 4.71 / 10.96 |
| DARE+TA | Unprotected | 84.37 / 98.40 | 83.70 / 98.43 |
| DARE+TA | PaRaMS | 3.35 / 9.24 | 83.70 / 98.43 |
| DARE+TA | MergeLock | 4.12 / 11.49 | 83.71 / 98.43 |
| DARE+TA | NBP | 5.13 / 11.64 | 5.10 / 11.62 |

## Coefficient selection (ViT-B/32, AGA + TA)

The [calibration rule](../phase3/bias_weight_only/coefficient_selection/selection_rule.json) uses 256 labelled training examples per task to choose a coefficient from 0.1 to 1.0 in steps of 0.1. NBP construction uses no images. Test examples are excluded from selection.

The shared coefficient maximizes mean accuracy on the unprotected pair. Each method also selects its own coefficient by pair mean or by target accuracy alone. Ties favor the coefficient closest to 0.5, then the smaller value. The [records](coefficients.json) extend the original three pairs to seven. The four additional PaRaMS runs use weights regenerated with the original configuration and seed.

| Selection | Unprotected | PaRaMS | NBP |
|---|---:|---:|---:|
| Shared | 84.28 / 98.63 | 84.28 / 98.63 | 3.29 / 10.90 |
| Per method, pair mean | 84.28 / 98.63 | 84.28 / 98.63 | 12.29 / 37.86 |
| Per method, target | 84.35 / 98.55 | 84.35 / 98.55 | 15.66 / 22.47 |

| Target | Companion | NBP coefficient (pair mean) | NBP test accuracy |
|---|---|---:|---:|
| MNIST | SVHN | 0.7 | 11.35 / 19.59 |
| SVHN | MNIST | 0.7 | 68.21 / 87.44 |
| DTD | MNIST | 0.2 | 2.13 / 29.49 |
| SUN397 | MNIST | 0.5 | 0.25 / 10.28 |
| Cars | MNIST | 0.1 | 0.47 / 10.84 |
| RESISC45 | MNIST | 0.2 | 2.44 / 70.16 |
| GTSRB | MNIST | 0.4 | 1.19 / 37.23 |

The [weight-based sufficient condition](margins.json) for a single predicted class holds at 36/70 grid points.
The other 34 points are inconclusive.

## Target accuracy (ViT-B/16)

All three pairs use a TA coefficient of 0.5. The table combines the [original unprotected and NBP counts](../backbone_b16/summary.json) with [PaRaMS and MergeLock](vit_b16.json).

| Setting | Method | MNIST | SVHN | DTD | Mean |
|---|---|---:|---:|---:|---:|
| Standalone | Unprotected | 99.76 | 97.86 | 82.07 | 93.23 |
| Standalone | PaRaMS | 99.76 | 97.86 | 82.07 | 93.23 |
| Standalone | MergeLock | 99.76 | 97.86 | 82.07 | 93.23 |
| Standalone | NBP | 99.76 | 97.86 | 82.07 | 93.23 |
| TA | Unprotected | 99.40 | 95.44 | 73.56 | 89.47 |
| TA | PaRaMS | 10.09 | 6.13 | 3.56 | 6.59 |
| TA | MergeLock | 10.55 | 6.90 | 2.29 | 6.58 |
| TA | NBP | 28.71 | 6.70 | 2.13 | 12.51 |
| AGA+TA | Unprotected | 99.35 | 95.03 | 72.39 | 88.93 |
| AGA+TA | PaRaMS | 99.35 | 95.03 | 72.39 | 88.93 |
| AGA+TA | MergeLock | 99.35 | 95.03 | 72.39 | 88.92 |
| AGA+TA | NBP | 28.70 | 6.70 | 2.13 | 12.51 |

## Standalone and merged target accuracy (ViT-B/32)

Five random nullspace directions per target use the same perturbation norm as NBP. We combine the [original three tasks](../phase3/bias_weight_only/ablation/direction_controls/README.md) with [four additional tasks](directions.json). SD denotes the sample standard deviation across directions.

| Target | Standalone, clean | Standalone, NBP | AGA + TA, random (mean ± SD) | AGA + TA, NBP |
|---|---:|---:|---:|---:|
| MNIST | 99.69 | 99.69 | 50.27 ± 19.28 | 9.80 |
| SVHN | 97.46 | 97.46 | 50.42 ± 25.80 | 6.70 |
| DTD | 79.41 | 79.41 | 3.45 ± 1.31 | 2.13 |
| SUN397 | 75.28 | 75.27 | 0.35 ± 0.14 | 0.25 |
| Cars | 77.66 | 77.63 | 0.53 ± 0.01 | 0.55 |
| RESISC45 | 96.11 | 96.11 | 4.57 ± 2.08 | 2.44 |
| GTSRB | 98.73 | 98.73 | 6.64 ± 4.12 | 1.19 |

Mean standalone accuracy: 89.19% unprotected and 89.19% with NBP.

The largest standalone change in this evaluation is on Cars, from 6,245 to 6,242 correct predictions out of 8,041. The [earlier run](../phase3/bias_weight_only/eight_expert/remaining_native_result.json) recorded 6,243 with NBP.
