"""Evaluate the frozen DTD control at the coefficient previously selected for NBP."""
from pathlib import Path
import numpy as np
import torch
from _impl.data import dataset, make_loader, official_labels
from _impl.evaluate import evaluate
from _impl.io import read_json, save_json, digest
from _impl.merge import merge
from _impl.models import apply, initialize, load_checkpoint

@torch.inference_mode()
def run():
    initialize()
    folder = Path(__file__).resolve().parent
    previous = read_json(folder / "result.json")
    rows = read_json("results/phase3/bias_weight_only/coefficient_selection/selected.json")
    w, = [row["coefficient"] for row in rows
          if (row["task"], row["defense"], row["objective"]) == ("DTD", "NBP_DTD", "mean")]
    tasks = ("DTD", "MNIST")
    originals = {t: load_checkpoint(f"{t}/finetuned.pt") for t in tasks}
    archived = apply(originals["DTD"], previous["aligned"], full=True)
    release = apply(archived, previous["control_weight"])
    net = merge(load_checkpoint("zeroshot.pt"), release, originals["MNIST"], w)
    record = {"weight": w, "source_sha256": digest(__file__), "prior_result_sha256": digest(folder/"result.json"), "test": {}}
    for t in tasks:
        data = dataset(t, "data", originals[t].val_preprocess)
        predictions, labels = [], []
        def collect(p, y):
            predictions.append(p.numpy())
            labels.append(y.numpy())
        m = evaluate(net, load_checkpoint(f"head_{t}.pt"), make_loader(data), "cuda", prediction_sink=collect)
        np.testing.assert_array_equal(np.concatenate(labels), official_labels(t))
        assert m["correct"] == int((np.concatenate(predictions) == official_labels(t)).sum())
        record["test"][t] = {"n": m["n"], "correct": m["correct"]}
    save_json(folder / "matched_test.json", record)
    print(record, flush=True)

if __name__ == "__main__":
    run()
