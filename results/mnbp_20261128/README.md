# MultiLayerNBP

MultiLayerNBP changes paired value and output biases in six CLIP attention blocks and a bias in the final LayerNorm. Construction uses the frozen expert, its pretrained base and its classifier. It uses no images or optimizer steps and adds no inference modules.

**Results.** Across 56 ordered ViT-B/32 expert pairs, AGA alignment followed by Task Arithmetic at coefficient 0.5 gives mean protected-task accuracy of 86.23% without protection and 4.35% with MultiLayerNBP. Companion-task accuracy falls from 86.95% to 4.47%. In standalone evaluation, seven of 87,433 predictions change, all on Cars (6,245 correct before protection, 6,244 after).

## Read the results

| Question | Record |
| --- | --- |
| How does MultiLayerNBP compare with PaRaMS and MergeLock? | [Seven-task defense comparison](tables/main_defense_comparison_7tasks.md) · [LaTeX table](tables/main_defense_comparison_7tasks.tex) |
| What remains after distillation on three matched task pairs? | [Target and companion accuracy](tables/distillation_comparison.md) · [LaTeX table](tables/distillation_comparison.tex) |
| What changes when attention biases are also protected? | [56-pair comparison and three pairs with matched terminal biases](tables/ablations.md) · [LaTeX table](tables/component_comparison.tex) |
| How does each expert behave with every partner? | [Protected task](tables/pair_matrix_8tasks_56pairs_target.md) · [Companion](tables/pair_matrix_8tasks_56pairs_companion.md) |
| What changes with the merging rule or backbone? | [Fixed partners and eight-expert TA](tables/main_comparison_8tasks.md) · [Other two-expert merging rules](tables/fusion_rules_8tasks.md) · [Eight-expert TIES](artifacts/eight_expert_ties.json) · [ViT-B/16](tables/backbone_vit_b16.md) |
| What does each component contribute? | [Identical terminal bias with and without attention edits](artifacts/matched_readout_and_cars.json) · [One, six and twelve blocks at the same attention budget](artifacts/fixed_budget_depth.json) · [DTD–Cars ProDistill](artifacts/dtd_cars_prodistill.json) |
| How does each individual recovery protocol affect target accuracy? | [Three ordered pairs](tables/adaptive_attacks.md) |

The eight-task results include the 2,700-image EuroSAT community test split. The [seven-task matrix](tables/pair_matrix_7tasks_42pairs_target.md) omits EuroSAT. Its 42 pairs are a subset of the 56 above. Each row in the fixed-partner comparison uses one partner per target.

## Reproduce

From the repository root, regenerate the Markdown and LaTeX tables from the archived JSON records with the Python standard library:

```bash
python results/mnbp_20261128/export_tables.py
```

With PyTorch installed, run the CPU algebra checks:

```bash
python results/mnbp_20261128/test_mnbp.py
```

To construct a protected expert, prepare the [pinned inputs](../../docs/engineering.md#inputs) and run the following from the repository root in the project environment:

```python
from _impl.models import checked_models
from results.mnbp_20261128.mnbp import apply_edits, construct_unified_mnbp

anchor, expert, head, _ = checked_models("MNIST")
edits, metadata = construct_unified_mnbp(expert, anchor, head)
protected = apply_edits(expert, edits)
```

The [constructor](mnbp.py) calls the existing NBP implementation for the terminal bias. Historical records retain their original method keys. `MNBP` in the stage files and `construct_mnbp` denote the attention-only ablation; `Unified`, `unified` and `construct_unified_mnbp` denote the full method. The [eight-expert TIES driver](eight_expert_ties.py) and [DTD–Cars ProDistill driver](dtd_cars_prodistill.py) use the GPU environment, datasets and pinned upstream implementations. ProDistill uses 64 training images per task during merging.

The [depth comparison](fixed_budget_depth.py) uses the same terminal bias and total attention perturbation norm at each depth. From the repository root in the Linux GPU environment, run `PYTHONPATH=. python results/mnbp_20261128/fixed_budget_depth.py --output outputs/fixed_budget_depth/results.json`. It evaluates one and twelve blocks and reads the six-block counts from the archived release. Under ordinary TA, six and twelve blocks give the same target and companion correct counts on the three specified pairs.
