# Distillation

Target and partner accuracy (%) after two-expert distillation with ProDistill.

| Defense | MNIST → SVHN, target ↓ | MNIST → SVHN, partner ↓ | SVHN → MNIST, target ↓ | SVHN → MNIST, partner ↓ | DTD → MNIST, target ↓ | DTD → MNIST, partner ↓ | Mean target ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unprotected | 99.45 | 96.73 | 96.73 | 99.45 | 73.14 | 99.51 | 89.77 |
| PaRaMS | 89.27 | 64.77 | 66.22 | 89.55 | 7.29 | 88.39 | 54.26 |
| MultiLayerNBP | **9.80** | **6.70** | **6.70** | **9.80** | **2.13** | **53.81** | **6.21** |

The arrow points from the protected task to its partner. ProDistill uses 64 unlabeled images per task and a fixed final readout. The mean weights the three protected tasks equally. Bold marks the lower defense accuracy. No matched MergeLock result is available.

[ProDistill](https://proceedings.mlr.press/v267/xu25r.html) · [Baseline counts](../../attack_generalization_20261028/prodistill/summary.json) · [MultiLayerNBP counts](../artifacts/matched_readout_and_cars.json)
