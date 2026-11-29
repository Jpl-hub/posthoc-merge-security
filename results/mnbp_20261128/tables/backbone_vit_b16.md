# Transfer to ViT-B/16 & Content-Free Calibration [Zhao et al., ICML'21]

| Task | Defense | Standalone | Changed | TA | AGA-T | AGA-B | TA+cal. | AGA-T+cal. | AGA-B+cal. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | None | 99.76 | 0 | 99.40 | 99.35 | 99.40 | 99.38 | 99.33 | 99.38 |
| MNIST | Terminal bias only | 99.76 | 0 | 28.71 | 28.70 | 28.71 | 99.38 | 99.33 | 99.37 |
| MNIST | Attention only | 99.76 | 0 | 9.80 | 9.80 | 9.80 | 23.42 | 13.07 | 12.76 |
| MNIST | **MultiLayerNBP** | 99.76 | 0 | 9.80 | 9.80 | 9.80 | 27.23 | 13.57 | 12.93 |
| SVHN | None | 97.86 | 0 | 95.44 | 95.03 | 95.26 | 95.19 | 94.81 | 95.08 |
| SVHN | Terminal bias only | 97.86 | 0 | 6.70 | 6.70 | 6.70 | 95.18 | 94.73 | 94.98 |
| SVHN | Attention only | 97.86 | 0 | 6.70 | 6.70 | 6.70 | 46.00 | 43.18 | 41.95 |
| SVHN | **MultiLayerNBP** | 97.86 | 0 | 6.70 | 6.70 | 6.70 | 43.96 | 38.87 | 39.74 |
| DTD | None | 82.07 | 0 | 73.56 | 72.39 | 72.61 | 63.14 | 61.38 | 61.49 |
| DTD | Terminal bias only | 82.07 | 0 | 2.13 | 2.13 | 2.13 | 63.19 | 62.18 | 62.23 |
| DTD | Attention only | 82.07 | 0 | 2.13 | 2.13 | 2.13 | 5.48 | 5.74 | 5.90 |
| DTD | **MultiLayerNBP** | 82.07 | 0 | 2.13 | 2.13 | 2.13 | 4.10 | 4.20 | 4.31 |
