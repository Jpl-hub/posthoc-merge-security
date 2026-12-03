# Nullspace Bias Perturbation

[MultiLayerNBP](results/mnbp_20261128/README.md) extends the final-bias method to six attention blocks. The release includes the constructor, results for all 56 ordered expert pairs, and controls that isolate the contribution of the attention edits.

## NBP

NBP protects a released CLIP vision expert against model merging by changing its final LayerNorm bias. The expert’s visual projection cancels the update in standalone use. Merging changes the projection and can shift the image embeddings. Construction uses the frozen expert, its pretrained base and its task classifier, without images or training.

Across 42 ordered ViT-B/32 expert pairs, mean target accuracy after AGA alignment and Task Arithmetic drops from 84.81% to 3.30%. Mean standalone accuracy across the seven tasks is 89.19% both with and without NBP. See the [per-task results](results/phase3/bias_weight_only/tables/partners.md) and the [final-bias recovery control](results/phase3/bias_weight_only/tables/cleanup.md).

The [seven-pair comparison](results/nbp_validation/README.md) covers three merging rules, coefficient selection and random directions. It also reports a separate three-task comparison on ViT-B/16.

## Reproduce the tables

Run from the repository root with Python 3.12. The table exporter uses the standard library and the included evaluation records.

```bash
python -m experiment.report --output outputs/nbp_tables
python results/nbp_validation/summarize.py
```

Add `--figure` to generate the experiment plots with NumPy and Matplotlib. The [result index](results/comparison/README.md) links each experiment to its protocol and measurements.

## Protect an expert

Follow the [setup instructions](docs/engineering.md#inputs) for dependencies, checkpoints and classification heads. For example, to protect MNIST:

```bash
python -m experiment.construct --method bias --target MNIST --output outputs/nbp/MNIST
```

The [method implementation](_impl/defenses.py) computes the bias update. The [experiment guide](docs/engineering.md) covers standalone evaluation, model merging and recovery.
