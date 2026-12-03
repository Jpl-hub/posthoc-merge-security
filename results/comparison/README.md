# NBP results

Construction uses frozen weights and a fixed classifier, without images or expert training. The same seven NBP releases are reused across partners; no test-based direction or magnitude selection is performed.

| Question | Recorded evidence |
| --- | --- |
| Standalone utility and seven protected directions | [Original three tasks](../phase3/bias_weight_only/other_tasks/summary.md), [remaining directions](../phase3/bias_weight_only/eight_expert/remaining_native_result.json) |
| All 42 directed task pairs | [Full matrix and counts](../phase3/bias_weight_only/partner_analysis/README.md) |
| Eight participating experts, seven evaluated datasets | [Main results](../phase3/bias_weight_only/eight_expert/summary.json), [additional directions](../phase3/bias_weight_only/eight_expert/extension/summary.md) |
| Equal averaging of eight experts | [Seven-target comparison](../phase3/bias_weight_only/tables/equal_weight.md), [four-target extension and independent counts](../phase3/bias_weight_only/eight_expert/equal_weight/extension/); mean target accuracy after AGA: 64.34% unprotected, 3.30% NBP |
| Other fusion rules | [TIES and DARE+TA](../phase3/bias_weight_only/fusion_methods/extension/summary.json) |
| Direction and magnitude controls | [Original controls](../phase3/bias_weight_only/ablation/summary.md), [five fixed random draws and class projection](../phase3/bias_weight_only/ablation/direction_controls/README.md) |
| Seven designated pairs | [Three merging rules, calibration, margin bounds and direction controls](../nbp_validation/README.md) |
| Labelled coefficient selection | [Seven pairs](../nbp_validation/coefficients.json) · [Original three tasks, fixed calibration grid](../phase3/bias_weight_only/coefficient_selection/README.md) |
| Weight geometry and rounding | [All class directions and three storage types](../phase3/bias_weight_only/ablation/direction_controls/weight_analysis/README.md) |
| Public final-bias projection | [Matched recovery results](../phase3/bias_weight_only/attacks/projection.json) |
| ViT-B/16 | [Four methods on three tasks](../nbp_validation/README.md#target-accuracy-vit-b16) · [Original evaluations](../backbone_b16/summary.json) |
| Paper-based MergeLock comparison | [Standalone, two-expert and eight-expert counts](../phase3/mergelock_baseline/summary.md); sampling choices in [the fixed configuration](../../configs/mergelock_baseline.json) |
| Matched MergeGuard training | [Two-expert counts](../phase3/mergeguard_baseline/summary.json), [eight-expert results](../phase3/mergeguard_baseline/eight_expert/summary.md); paper implementation with a matching CE control |
| ARF adaptation | [MNIST results and commands](../phase3/arf_baseline/) and [DTD results](../phase3/arf_baseline/DTD_20261113_summary.md); adaptation of the paper’s training procedure |
| TaylorMLP feasibility | [Fixed CLIP adaptation](../phase3/taylormlp_baseline/feasibility.json); standalone accuracy fell from 99.69% to 12.31%, so no protection result is claimed |
| Matched PaRaMS reference | [Official defaults and results](../params_reference/) |
| Reproducible MD/TeX exports | [Tables and input fingerprints](../phase3/bias_weight_only/tables/) |

The task averages exclude EuroSAT: its checkpoint's original held-out split remains unverified. Eight participating models are not an eight-task accuracy table. AGA and public recovery operations are distinct from TA/TIES/DARE fusion rules. Fixed ProDistill block-coefficient fitting is not unrestricted student training. Public final-bias projection removes the NBP increment and is reported as a successful recovery operation.

## Post-submission direction controls

The [60 ordinary Task Arithmetic comparisons](../weight_stability_20261127/accuracy_by_weight.csv) evaluate NBP and a class projection at the same perturbation norm. They cover three protected tasks, two partners per task and ten fixed coefficients. The [evaluator](../../experiment/weight_stability.py) checks the frozen inputs and compares predictions image by image.

For DTD paired with MNIST after AGA alignment, the class projection selected a coefficient of 1.0 on the original validation split and classified 62 of 1,880 DTD test images correctly. At 0.2, the coefficient selected for NBP, both methods classified 40 correctly. See the [class-projection validation and test counts](../weight_stability_20261127/dtd_frozen_validation/result.json), the [matched test](../weight_stability_20261127/dtd_frozen_validation/matched_test.json) and the [original NBP comparison](../phase3/bias_weight_only/tables/coefficient_selection.md).

Rebuild the main tables without model loading:

```bash
python -m experiment.report --output outputs/nbp_tables --figure
```

`sources.json` retains the original aggregate input record and its fingerprints. Its historical internal labels are preserved; the exporter selects only the relevant NBP and matched-control rows. Source cleanup does not change the measured counts.
