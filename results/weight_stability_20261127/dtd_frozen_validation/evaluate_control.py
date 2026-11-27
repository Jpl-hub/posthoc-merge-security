"""Score the archived DTD class-projection control using the original two-task validation rule."""
import csv
from pathlib import Path

import numpy as np
import torch

from _impl.data import dataset, make_loader, official_labels
from _impl.evaluate import evaluate
from _impl.io import digest, read_json, save_json
from _impl.merge import merge, parameter_hash
from _impl.models import apply, initialize, load_checkpoint

out = Path(__file__).resolve().parent
archive = Path("results/phase3/bias_weight_only")
cal = archive / "coefficient_selection"
controls = archive / "ablation/direction_controls/DTD"
task, partner = "DTD", "MNIST"


@torch.inference_mode()
def main():
    initialize()
    rules = read_json(cal / "selection_rule.json")
    grid = rules["coefficient_grid"]
    cfg = read_json(cal / "calibration_protocol.json")
    indices = read_json(cal / "calibration_indices.json")
    for t in (task, partner):
        assert indices[t]["indices"] == cfg["evaluation_indices"][t]
        assert len(set(indices[t]["indices"])) == rules["calibration_n"]
    archive_ex = read_json(controls / "execution.json")
    ref = next(item["publication"] for item in read_json(controls / "freeze.json")["controls"]
               if item["name"] == "Projected_contrast")
    local_ref = dict(ref, path="outputs/weight_stability_20261127/DTD/original_controls/Projected_contrast.pt")
    base = load_checkpoint("zeroshot.pt")
    originals = {t: load_checkpoint(f"{t}/finetuned.pt") for t in (task, partner)}
    heads = {t: load_checkpoint(f"head_{t}.pt") for t in originals}
    aligned_ref = cfg["AGA_references"][task]
    aligned = apply(originals[task], aligned_ref, full=True)
    published = apply(aligned, local_ref)
    original_ref = cfg["defenses"]["NBP_DTD"]["release"]
    archived = read_json(cal / "selection_rule.json")
    with (cal / "calibration_counts.csv").open() as stream:
        expected = {r["dataset"]:int(r["correct"]) for r in csv.DictReader(stream)
                    if r["target"] == task and r["defense"] == "NBP_DTD" and r["merger"] == "TA"
                    and r["attack_scope"] == "Protected expert" and float(r["coefficient"]) == 0.5}
    def score(net, training):
        result = {}
        for t in originals:
            data = dataset(t, "data", originals[t].val_preprocess, training=training)
            idx = indices[t]["indices"] if training else list(range(len(data)))
            labels = official_labels(t, training=training)[idx]
            inputs, preds = [], []
            def collect(p, y):
                preds.append(p.numpy())
                inputs.append(y.numpy())
            metrics = evaluate(net, heads[t], make_loader(data, idx), "cuda", prediction_sink=collect)
            np.testing.assert_array_equal(np.concatenate(inputs), labels)
            assert metrics["correct"] == int((np.concatenate(preds) == labels).sum())
            result[t] = {"correct":metrics["correct"], "n":len(labels)}
        return result

    origin = merge(base, apply(aligned, original_ref), originals[partner], 0.5)
    anchor = score(origin, True)
    assert {t:r["correct"] for t,r in anchor.items()} == expected, (anchor,expected)
    del origin
    frozen = merge(base, published, originals[partner], 0.5)
    expected_hash = "e463002c5770425c3c2544cd2ffd9010ceea847fe8c262a55cb815259c9c8a9c"
    assert expected_hash in str(archive_ex)
    assert parameter_hash(frozen.state_dict()) == expected_hash
    del frozen
    scores = {}
    for w in grid:
        net = merge(base, published, originals[partner], w)
        scores[w] = score(net, True)
        del net
        print("validation", w, scores[w], flush=True)
    def key(w):
        total = sum(scores[w][t]["correct"] for t in originals)
        return -total, abs(round(10*w)-5), w
    selected = min(grid, key=key)
    record = dict(target=task, partner=partner, rule=archived["primary_selection"], selected=selected,
                  validation=scores, nbp_anchor=anchor, control_weight=local_ref, aligned=aligned_ref,
                  midpoint_parameter_sha256=expected_hash, source_sha256=digest(__file__),
                  calibration_indices_sha256=digest(cal / "calibration_indices.json"))
    save_json(out / "selection.json", record)
    record["test"] = score(merge(base, published, originals[partner], selected), False)
    assert record["test"][task]["n"] == 1880 and record["test"][partner]["n"] == 10000
    save_json(out / "result.json", record)
    print("test", selected, record["test"], flush=True)


if __name__ == "__main__":
    main()
