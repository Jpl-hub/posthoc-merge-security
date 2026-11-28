"""Evaluate direct TIES merging with one protected ViT-B/32 expert among eight."""

import copy
import hashlib
import json
from pathlib import Path

import torch

from _impl.defenses import construct_bias
from _impl.io import digest, read_json
from _impl.merge import load_ties
from _impl.models import initialize
from cfg import ROOT, require_root
from cache_eval import (
    EIGHT_STANDARD_TASKS, SEVEN_OFFICIAL_TASKS, ensure_test_cache,
    evaluate_many_logits, load_backbone_checkpoint, summarize_predictions,
)
from mnbp import construct_unified_mnbp


HERE = Path(__file__).resolve().parent
RESULT = HERE / "artifacts/eight_expert_ties.json"
TASKS = EIGHT_STANDARD_TASKS
ARMS = ("Unprotected", "NBP", "Unified")


@torch.no_grad()
def merge_eight(anchor, experts, target, edits, spec, ties):
    base = anchor.state_dict()
    keys = sorted(k for k, w in base.items() if w.is_floating_point())
    assert set(edits).issubset(keys)
    width = sum(base[k].numel() for k in keys)
    dtype = base[keys[0]].dtype
    for k in keys:
        dtype = torch.promote_types(dtype, base[k].dtype)
    vectors = torch.empty((len(TASKS), width), dtype=dtype)
    for row, task in enumerate(TASKS):
        source = experts[task].state_dict()
        assert source.keys() == base.keys()
        if task == target:
            source.update(edits)
        offset = 0
        for k in keys:
            weight = source[k]
            assert weight.dtype == base[k].dtype and weight.shape == base[k].shape
            n = weight.numel()
            vectors[row, offset:offset+n].copy_((weight - base[k]).reshape(-1))
            offset += n
        assert offset == width
    delta = ties("topk", vectors, reset_thresh=spec["topk_percent"],
                 resolve_method=spec["resolve_method"], merge_func=spec["merge_func"])
    del vectors
    assert delta.shape == (width,)
    merged = copy.deepcopy(anchor)
    state = merged.state_dict()
    offset = 0
    for k in keys:
        n = base[k].numel()
        state[k].copy_(base[k] + spec["coefficient"] * delta[offset:offset+n].view_as(base[k]))
        offset += n
    return merged


def save(result):
    path = RESULT.with_suffix(".tmp")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    path.replace(RESULT)


def main():
    require_root()
    initialize()
    spec = read_json(ROOT / "results/phase3/bias_weight_only/fusion_methods/protocol.json")["TIES"]
    archive = read_json(HERE / "artifacts/unified_mnbp_closure.json")
    nbp_config = read_json(ROOT / "configs/construct.json")["bias"]
    protocol = {
        "backbone": "ViT-B-32", "experts": TASKS, "arms": list(ARMS),
        "merger": spec, "nbp": nbp_config, "attention": archive["meta"]["attn_cfg"],
        "readout": archive["meta"]["readout_cfg"], "metric": "protected task full-test accuracy",
        "sha256": {str(p.relative_to(ROOT)): digest(p) for p in (
            Path(__file__).resolve(), HERE / "mnbp.py", HERE / "cache_eval.py",
            ROOT / "_impl/merge.py", ROOT / "_impl/defenses.py", ROOT / "configs/checkpoints.json",
        )},
    }
    result = read_json(RESULT) if RESULT.exists() else {"protocol": protocol, "tasks": {}}
    assert result["protocol"] == protocol
    missing = [t for t in TASKS if t not in result["tasks"]]
    if missing:
        backbone = protocol["backbone"]
        anchor = load_backbone_checkpoint(backbone, "zeroshot.pt")
        experts = {t: load_backbone_checkpoint(backbone, f"{t}/finetuned.pt") for t in TASKS}
        ties = load_ties(spec)
        print("Merging clean eight-expert TIES", flush=True)
        clean = merge_eight(anchor, experts, None, {}, spec, ties)
        for task in missing:
            print("Measuring", task, flush=True)
            head = load_backbone_checkpoint(backbone, f"head_{task}.pt")
            expert = experts[task]
            nbp, _ = construct_bias(expert, anchor, head, nbp_config)
            unified, _ = construct_unified_mnbp(expert, anchor, head, protocol["attention"], protocol["readout"])
            models = {"Unprotected": clean}
            for arm, edits in [("NBP", nbp), ("Unified", unified)]:
                models[arm] = merge_eight(anchor, experts, task, edits, spec, ties)
            images, labels = ensure_test_cache(task, anchor.val_preprocess)
            assert len(labels) == archive["standalone"][task]["n"]
            logits = evaluate_many_logits(models, head, images, anchor.val_preprocess)
            stats = {}
            for arm, value in logits.items():
                preds = value.argmax(dim=-1).numpy()
                stats[arm] = summarize_predictions(preds, labels, head.weight.shape[0])
                stats[arm]["prediction_sha256"] = hashlib.sha256(preds.astype("<i8").tobytes()).hexdigest()
            result["tasks"][task] = stats
            save(result)
            print(task, {a: s["acc"] for a, s in stats.items()}, flush=True)
            del images, labels, logits, models
    assert set(result["tasks"]) == set(TASKS)
    result["macro_target_accuracy"] = {
        label: {arm: round(sum(100 * result["tasks"][t][arm]["correct"] / result["tasks"][t][arm]["n"]
                               for t in tasks) / len(tasks), 4) for arm in ARMS}
        for label, tasks in [("seven_official", SEVEN_OFFICIAL_TASKS), ("eight", TASKS)]
    }
    save(result)
    print("Complete", result["macro_target_accuracy"], flush=True)


if __name__ == "__main__":
    main()
