# Component comparisons

## Terminal bias only and full protection

AGA is followed by Task Arithmetic at coefficient 0.5. Each of the 56 ordered ViT-B/32 pairs receives equal weight. The terminal perturbation scale is 2.0 for terminal bias only and 1.1 for MultiLayerNBP. The last three columns count pairs where MultiLayerNBP has lower, equal or higher accuracy, based on the number of correct predictions.

| Evaluated task | Terminal bias only | MultiLayerNBP | Lower | Equal | Higher |
| --- | ---: | ---: | ---: | ---: | ---: |
| Target | 4.36 | 4.35 | 3 | 53 | 0 |
| Companion | 7.16 | 4.47 | 27 | 29 | 0 |

## Attention at a fixed terminal bias

Both models use the same terminal bias. MultiLayerNBP also changes the attention biases. All three prespecified ordinary Task Arithmetic pairs are shown. Values are accuracies in percent.

| Target | Companion | Coefficient | Terminal only, target | MultiLayerNBP, target | Terminal only, companion | MultiLayerNBP, companion |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | SVHN | 0.8 | 20.70 | 11.35 | 28.97 | 19.59 |
| SVHN | MNIST | 0.7 | 73.86 | 6.13 | 88.15 | 10.09 |
| DTD | Cars | 0.7 | 2.13 | 2.13 | 0.55 | 0.55 |

## Attention-only ablations

## A. Direction Rule inside Operator Nullspace (Blocks 6..11)

| Pair | Attention only AGA+TA | Attention only Feat-Center | Class-Only AGA+TA | Class-Only Feat-Center | Random Null AGA+TA | Random Null Feat-Center |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST+SVHN | 9.80 | 15.96 | 9.80 | 27.69 | 77.07 ± 17.42 | 93.61 ± 3.72 |
| SVHN+MNIST | 6.70 | 14.46 | 6.70 | 26.65 | 55.39 ± 19.99 | 76.70 ± 6.30 |
| DTD+MNIST | 2.13 | 11.38 | 2.13 | 19.47 | 13.36 ± 4.98 | 44.01 ± 3.81 |

## B. Perturbed Block Depth

| Pair | Blocks | Standalone Changed | AGA+TA | Feat-Center + AGA+TA | Block-11 Revert + AGA+TA |
| --- | --- | ---: | ---: | ---: | ---: |
| MNIST+SVHN | `L11_only` | 0 | 9.80 | 99.29 | 99.28 |
| MNIST+SVHN | `L10_11` | 0 | 9.80 | 98.82 | 35.36 |
| MNIST+SVHN | `L8_11` | 0 | 9.80 | 64.05 | 13.13 |
| MNIST+SVHN | `L6_11_default` | 0 | 9.80 | 15.96 | 9.80 |
| MNIST+SVHN | `L0_11_all` | 0 | 9.80 | 10.28 | 9.80 |
| SVHN+MNIST | `L11_only` | 0 | 6.70 | 90.50 | 91.16 |
| SVHN+MNIST | `L10_11` | 0 | 6.70 | 88.58 | 65.24 |
| SVHN+MNIST | `L8_11` | 0 | 6.70 | 65.19 | 10.84 |
| SVHN+MNIST | `L6_11_default` | 0 | 6.70 | 14.46 | 8.15 |
| SVHN+MNIST | `L0_11_all` | 0 | 6.70 | 7.48 | 6.70 |
| DTD+MNIST | `L11_only` | 0 | 2.13 | 60.96 | 64.95 |
| DTD+MNIST | `L10_11` | 0 | 2.13 | 55.32 | 32.82 |
| DTD+MNIST | `L8_11` | 0 | 2.13 | 20.11 | 4.95 |
| DTD+MNIST | `L6_11_default` | 0 | 2.13 | 11.38 | 3.19 |
| DTD+MNIST | `L0_11_all` | 0 | 2.13 | 1.76 | 2.34 |

## C. Per-Layer Norm Scale `(mid_norm, last_norm)`

| Pair | Scale | Standalone Changed | AGA+TA | Feat-Center + AGA+TA |
| --- | --- | ---: | ---: | ---: |
| MNIST+SVHN | `300_1000` | 0 | 9.80 | 36.65 |
| MNIST+SVHN | `500_1500` | 0 | 9.80 | 20.19 |
| MNIST+SVHN | `600_2000` | 0 | 9.80 | 15.96 |
| MNIST+SVHN | `600_2500` | 0 | 9.80 | 16.19 |
| SVHN+MNIST | `300_1000` | 0 | 6.70 | 30.91 |
| SVHN+MNIST | `500_1500` | 0 | 6.70 | 15.99 |
| SVHN+MNIST | `600_2000` | 0 | 6.70 | 14.46 |
| SVHN+MNIST | `600_2500` | 0 | 6.70 | 14.20 |
| DTD+MNIST | `300_1000` | 0 | 2.13 | 15.74 |
| DTD+MNIST | `500_1500` | 0 | 2.13 | 10.00 |
| DTD+MNIST | `600_2000` | 0 | 2.13 | 11.38 |
| DTD+MNIST | `600_2500` | 0 | 2.13 | 11.28 |
