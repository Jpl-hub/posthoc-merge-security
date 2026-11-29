"""Compare one, six and twelve protected blocks at a fixed attention-bias norm under ordinary TA."""
import argparse
import hashlib
import math
import platform
from pathlib import Path

import torch

from _impl.io import digest, read_json, save_json
from _impl.merge import merge
from _impl.models import initialize
from cache_eval import ensure_test_cache, evaluate_many_logits, load_backbone_checkpoint, summarize_predictions
from cfg import AUTHOR, ROOT, require_root
from mnbp import apply_edits, construct_unified_mnbp


HERE = Path(__file__).resolve().parent
MATCHED = HERE / "artifacts/matched_readout_and_cars.json"
UNIFIED = HERE / "artifacts/unified_mnbp_closure.json"
TERMINAL = "model.visual.ln_post.bias"


def depth_config(reference, depth):
    mid, last = reference["mid_norm"], reference["last_norm"]
    budget = math.sqrt((len(reference["layers"]) - 1) * mid**2 + last**2)
    scale = budget / math.sqrt((depth - 1) * mid**2 + last**2)
    return {**reference, "layers": list(range(12-depth, 12)),
            "mid_norm": mid * scale, "last_norm": last * scale}, budget


def array_hash(array):
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def scores(predictions, labels, classes, clean=None):
    result = summarize_predictions(predictions, labels, classes, clean)
    result["prediction_sha256"] = array_hash(predictions.astype("<i8", copy=False))
    return result


@torch.no_grad()
def run(output):
    require_root()
    initialize()
    matched, unified = read_json(MATCHED), read_json(UNIFIED)
    ref = matched["protocol"]
    assert ref["backbone"] == "ViT-B-32" and ref["attention"]["layers"] == list(range(6, 12))
    assert ref["archives"][UNIFIED.name] == digest(UNIFIED)
    assert ref["checkpoints_manifest_sha256"] == digest(ROOT / "configs/checkpoints.json")
    assert depth_config(ref["attention"], 6)[0] == ref["attention"]
    tasks = sorted({t for target, partner, _ in ref["ordinary_ta"] for t in (target, partner)})
    paths = (Path(__file__), HERE/"mnbp.py", HERE/"cache_eval.py", ROOT/"_impl/defenses.py",
             ROOT/"_impl/merge.py", ROOT/"_impl/models.py", ROOT/"cfg.py", AUTHOR/"task_vectors.py",
             AUTHOR/"modeling.py", AUTHOR/"utils.py", ROOT/"configs/checkpoints.json", MATCHED, UNIFIED)
    protocol = dict(backbone=ref["backbone"], ordinary_ta=ref["ordinary_ta"], readout=ref["readout"],
                    reference_attention=ref["attention"], depths=[1, 6, 12],
                    attention_budget=depth_config(ref["attention"], 6)[1],
                    source_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
                    python=platform.python_version(), torch=str(torch.__version__),
                    cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    result = read_json(output) if output.exists() else {"protocol": protocol, "cases": {}}
    if result["protocol"] != protocol:
        raise ValueError(f"Output belongs to a different protocol: {output}")
    pending = [c for c in ref["ordinary_ta"] if c[0] not in result["cases"]]
    if not pending:
        return
    backbone = ref["backbone"]
    anchor = load_backbone_checkpoint(backbone, "zeroshot.pt")
    experts = {t: load_backbone_checkpoint(backbone, f"{t}/finetuned.pt") for t in tasks}
    heads = {t: load_backbone_checkpoint(backbone, f"head_{t}.pt") for t in tasks}
    preprocess = anchor.val_preprocess
    for target, partner, weight in pending:
        saved = matched["cases"][target]
        assert (saved["ta"]["partner"], saved["ta"]["weight"]) == (partner, weight)
        own, peer = experts[target], experts[partner]
        standalone, merged, rows = {"clean": own}, {}, {}
        for depth in (1, 12):
            cfg, budget = depth_config(ref["attention"], depth)
            edits, _ = construct_unified_mnbp(own, anchor, heads[target], cfg, ref["readout"])
            if array_hash(edits[TERMINAL].contiguous().numpy()) != saved["terminal_sha256"]:
                raise ValueError(f"{target}: terminal bias differs from the archived six-layer reference")
            state = own.state_dict()
            actual = math.sqrt(sum(float((v.double()-state[k].double()).square().sum())
                                   for k, v in edits.items() if k != TERMINAL))
            if not math.isclose(actual, budget, rel_tol=1e-6):
                raise ValueError(f"{target} depth {depth}: actual norm {actual}, expected {budget}")
            key = str(depth)
            rows[key] = dict(attention=cfg, measured_attention_norm=actual)
            standalone[key] = apply_edits(own, edits)
            merged[key] = merge(anchor, standalone[key], peer, weight)
        caches = {t: ensure_test_cache(t, preprocess) for t in (target, partner)}
        input_hashes = {t: {"images_sha256": array_hash(x), "labels_sha256": array_hash(y)}
                        for t, (x, y) in caches.items()}
        images, labels = caches[target]
        logits = evaluate_many_logits(standalone, heads[target], images, preprocess)
        clean = logits["clean"].argmax(-1).numpy()
        for key in rows:
            pred = logits[key].argmax(-1).numpy()
            rows[key]["standalone"] = scores(pred, labels, heads[target].weight.shape[0], clean)
        for role, task in (("target", target), ("companion", partner)):
            images, labels = caches[task]
            logits = evaluate_many_logits(merged, heads[task], images, preprocess)
            for key in rows:
                pred = logits[key].argmax(-1).numpy()
                rows[key][role] = scores(pred, labels, heads[task].weight.shape[0])
                assert rows[key][role]["n"] == saved["ta"][role]["unified"]["n"]
        rows["6"] = {"source": "archived six-block release", "attention": ref["attention"],
                     "standalone": unified["standalone"][target],
                     **{side: {k: v for k, v in saved["ta"][side]["unified"].items()
                               if k != "changed_predictions"} for side in ("target", "companion")}}
        result["cases"][target] = dict(partner=partner, weight=weight, inputs=input_hashes,
                                       terminal_sha256=saved["terminal_sha256"], depths=rows)
        partial = output.with_suffix(output.suffix + ".tmp")
        save_json(partial, result)
        partial.replace(output)
        print(target, partner, weight, {k: rows[k]["target"]["acc"] for k in ("1", "6", "12")}, flush=True)
        del standalone, merged, caches, images, labels, logits


if __name__ == "__main__":
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(args.output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output)
