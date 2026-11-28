"""Isolate the six attention blocks with the published Unified readout held fixed."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from _impl import prodistill
from _impl.io import digest, read_json, save_json
from _impl.merge import merge
from _impl.models import initialize
from cache_eval import ensure_test_cache, evaluate_many_logits, load_backbone_checkpoint, summarize_predictions
from cfg import ROOT, require_root
from mnbp import apply_edits, construct_unified_mnbp
from terminal_direction_control import CASES, PD_PARTNER, KEY, test_models


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
TRAINED = ROOT / "outputs/mnbp_full_20261128/prodistill_runs"
RESULT = ARTIFACTS / "matched_readout_and_cars.json"


def persist(result):
    tmp = RESULT.with_suffix(".tmp")
    save_json(tmp, result)
    tmp.replace(RESULT)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def cars_details(models, head, cache, pre, archived, stage1):
    images, labels = cache
    logits = evaluate_many_logits(models, head, images, pre)
    predictions = {k: v.argmax(-1).numpy() for k, v in logits.items()}
    baseline = predictions["clean"]
    stats = {}
    for k, pred in predictions.items():
        stats[k] = summarize_predictions(pred, labels, head.weight.shape[0], baseline)
        stats[k]["prediction_sha256"] = hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()
    for k, ref in (("clean", stage1["Unprotected"]), ("attn", stage1["MNBP"]), ("unified", archived)):
        for metric in ("correct", "n", "acc", "changed_predictions"):
            assert stats[k][metric] == ref.get(metric, 0), (k, metric)

    changed = np.flatnonzero(np.logical_or.reduce([pred != baseline for pred in predictions.values()]))
    top2 = logits["clean"].topk(2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]).numpy()
    rows = []
    for idx in changed:
        rows.append(dict(
            test_index_zero_based=int(idx), true_class=int(labels[idx]),
            clean_top2_logit_gap=float(margin[idx]),
            predictions={k: int(v[idx]) for k, v in predictions.items()},
        ))
    return dict(standalone=stats, clean_gap_median=float(np.median(margin)),
                clean_gap_1pct=float(np.quantile(margin, 0.01)), changes=rows)


def matched_distillation(target, partner, anchor, readout, peer, heads, caches, reference):
    # In this adapter both the teacher loss and learned coefficients end at block 11.
    # Validate independently fitted clean and legacy readout-only runs before reuse.
    metas = {}
    for name in ("Unprotected", "NBP"):
        run = TRAINED / f"{target}_{partner}_{name}"
        meta = read_json(run / "training.json")
        assert meta["completed"] and meta["backward_steps"] == 1200
        assert meta["source_sha256"] == digest(prodistill.__file__)
        assert meta["indices_sha256"] == digest(run / "calibration_indices.json")
        metas[name] = meta
    clean, old = metas.values()
    for key in ("image_tensor_sha256", "indices_sha256"):
        assert clean[key] == old[key], key
    assert [v["layer"] for v in clean["layers"]] == list(range(12))
    assert [v["coefficient_sha256"] for v in clean["layers"]] == [
        v["coefficient_sha256"] for v in old["layers"]]
    run = TRAINED / f"{target}_{partner}_Unprotected"
    assert digest(run / "model.pt") == clean["model_sha256"]
    stored = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    # The readout-only expert differs from the clean expert at exactly one tensor.
    # Keep all native initializer parameters and copy only the 12 fitted blocks.
    model = prodistill.initial(anchor, [readout, peer])
    local = model.state_dict()
    assert stored.keys() == local.keys()
    for key, parameter in local.items():
        if ".visual.transformer.resblocks." in key:
            parameter.copy_(stored[key])
        elif key != KEY:
            assert torch.equal(parameter, stored[key]), key
    terminal_hash = tensor_hash(local[KEY])
    del stored, local
    result = dict(partner=partner, backbone_archive_sha256=clean["model_sha256"],
                  init_terminal_sha256=terminal_hash, training_source_sha256=clean["source_sha256"],
                  paired_layer_coefficients_identical=12, calibration_sha256=clean["image_tensor_sha256"],
                  fresh_training_steps=0)
    for side, task in (("target", target), ("companion", partner)):
        score = test_models({"matched": model}, heads[task], caches[task], anchor.val_preprocess)["matched"]
        result[side] = dict(matched_readout=score, unified=reference[side]["unified"])
    return result


def main():
    require_root()
    initialize()
    arch = read_json(ARTIFACTS / "unified_mnbp_closure.json")
    stage1 = read_json(ARTIFACTS / "stage1_standalone.json")
    previous = read_json(ARTIFACTS / "terminal_direction_matched.json")
    protocol = dict(
        backbone="ViT-B-32", readout=arch["meta"]["readout_cfg"], attention=arch["meta"]["attn_cfg"],
        ordinary_ta=[list(c) for c in CASES], standard_prodistill=PD_PARTNER,
        script_sha256=digest(__file__), checkpoints_manifest_sha256=digest(ROOT / "configs/checkpoints.json"),
        archives={n: digest(ARTIFACTS / n) for n in
                  ("unified_mnbp_closure.json", "stage1_standalone.json", "terminal_direction_matched.json")})
    assert protocol["readout"]["bias_safety"] == 1.1
    assert previous["protocol"]["ordinary_ta"] == protocol["ordinary_ta"]
    assert previous["protocol"]["attention"] == protocol["attention"]
    assert previous["protocol"]["readout"] == protocol["readout"]
    assert previous["protocol"]["checkpoints_manifest_sha256"] == protocol["checkpoints_manifest_sha256"]
    assert previous["protocol"]["unified_archive_sha256"] == protocol["archives"]["unified_mnbp_closure.json"]
    result = read_json(RESULT) if RESULT.exists() else {"protocol": protocol, "cases": {}}
    assert result["protocol"] == protocol
    anchor = load_backbone_checkpoint("ViT-B-32", "zeroshot.pt")
    tasks = sorted({t for case in CASES for t in case[:2]})
    experts = {t: load_backbone_checkpoint("ViT-B-32", f"{t}/finetuned.pt") for t in tasks}
    heads = {t: load_backbone_checkpoint("ViT-B-32", f"head_{t}.pt") for t in tasks}
    pre = anchor.val_preprocess
    caches = {t: ensure_test_cache(t, pre) for t in tasks}
    if "cars" not in result:
        own = experts["Cars"]
        edits, _ = construct_unified_mnbp(own, anchor, heads["Cars"], protocol["attention"], protocol["readout"])
        models = dict(clean=own, attn=apply_edits(own, {k:v for k,v in edits.items() if k != KEY}),
                      matched=apply_edits(own, {KEY: edits[KEY]}), unified=apply_edits(own, edits))
        result["cars"] = cars_details(models, heads["Cars"], caches["Cars"], pre,
                                      arch["standalone"]["Cars"], stage1["tasks"]["Cars"])
        del models
        persist(result)
        print("Cars", {k: v["changed_predictions"] for k,v in result["cars"]["standalone"].items()}, flush=True)
    for t, p, weight in CASES:
        if t in result["cases"]:
            continue
        own = experts[t]
        edits, _ = construct_unified_mnbp(own, anchor, heads[t], protocol["attention"], protocol["readout"])
        release = apply_edits(own, {KEY: edits[KEY]})
        for key, parameter in release.state_dict().items():
            assert torch.equal(parameter, edits[KEY] if key == KEY else own.state_dict()[key]), key
        model = merge(anchor, release, experts[p], weight)
        ta = dict(partner=p, weight=weight)
        ref = previous["cases"][t]
        assert (ref["ta"]["partner"], ref["ta"]["weight"]) == (p, weight)
        for side, task in (("target", t), ("companion", p)):
            score = test_models({"matched": model}, heads[task], caches[task], pre)["matched"]
            ta[side] = dict(matched_readout=score, unified=ref["ta"][side]["unified"])
        del model
        other = PD_PARTNER[t]
        assert other == ref["prodistill"]["partner"]
        pd = matched_distillation(t, other, anchor, release, experts[other], heads, caches, ref["prodistill"])
        result["cases"][t] = dict(terminal_sha256=tensor_hash(edits[KEY]), ta=ta, prodistill=pd)
        persist(result)
        print(t, "matched TA", ta["target"]["matched_readout"]["acc"],
              "PD", pd["target"]["matched_readout"]["acc"], flush=True)


if __name__ == "__main__":
    main()
