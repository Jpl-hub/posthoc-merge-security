"""Standard two-expert ProDistill on DTD (protected) and Cars (companion)."""
import argparse
import fcntl
import hashlib
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from _impl import prodistill
from _impl.data import dataset, official_labels
from _impl.io import digest, read_json, save_json
from _impl.models import initialize
from cfg import ROOT, require_root
from cache_eval import ensure_test_cache, evaluate_many_logits, load_backbone_checkpoint, summarize_predictions
from mnbp import apply_edits, construct_unified_mnbp

HERE = Path(__file__).resolve().parent
RESULT = HERE / "artifacts/dtd_cars_prodistill.json"
TARGET, PARTNER = "DTD", "Cars"
KEY = "model.visual.ln_post.bias"
UPSTREAM = "external/Scalable_Model_Merging_with_Progressive_Layerwise_Distillation/Vision"
AUTHOR_FILES = {
    "merge_models": {"path": UPSTREAM + "/merge_models.py", "sha256": "c51c896ab8be332c0b885db0edccfc624dc695558942be23015a7f2fd86a4afd"},
    "utils": {"path": UPSTREAM + "/utils.py", "sha256": "50b12eafb9dc54ab0577520b6bd423a01c9f7e97823c98cba0b6cd158edd1569"},
}


def write_record(path, record):
    tmp = path.with_suffix(".tmp")
    save_json(tmp, record)
    tmp.replace(path)


def calibration_record(experts):
    ids = {}
    image_hash = hashlib.sha256()
    for task in (TARGET, PARTNER):
        ds = dataset(task, "data", experts[task].val_preprocess, training=True)
        ids[task] = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[-64:].tolist()
        for idx in ids[task]:
            image_hash.update(ds[idx][0].contiguous().numpy().tobytes())
    return ids, image_hash.hexdigest()


def estimate_body(anchor, experts, own, cfg, author_env, folder, protocol, calibration_root):
    """Reuse a fit only when its protocol, inputs, output and all twelve layers verify."""
    folder.mkdir(exist_ok=True)
    pin = folder / "protocol.json"
    if pin.exists():
        assert read_json(pin) == protocol, f"Different fit already in {folder}"
    else:
        if any(folder.iterdir()):
            raise RuntimeError(f"Unidentified checkpoint in {folder}")
        write_record(pin, protocol)
    log = folder / "training.json"
    model_file = folder / "model.pt"
    inputs = dict(target=TARGET, partner=PARTNER,
                  calibration_image_sha256=protocol["calibration_image_sha256"])
    if log.exists():
        print("Reusing completed fit:", folder.name, flush=True)
        model = None
    else:
        print("Training:", folder.name, flush=True)
        with chdir(calibration_root):
            model = prodistill.train(cfg, inputs, folder, anchor, experts, own, experts[PARTNER], author_env)
    meta = read_json(log)
    assert meta["completed"] and meta["backward_steps"] == 1200
    assert meta["expert_updates"] == meta["defense_updates"] == 0
    assert not meta["selection_from_test"] and meta["source_sha256"] == protocol["adapter_sha256"]
    assert meta["indices_sha256"] == digest(folder / "calibration_indices.json")
    assert read_json(folder / "calibration_indices.json") == protocol["calibration_indices"]
    assert meta["image_tensor_sha256"] == protocol["calibration_image_sha256"]
    assert [layer["layer"] for layer in meta["layers"]] == list(range(12))
    assert all(len(layer["coefficient_sha256"]) == 64 for layer in meta["layers"])
    assert digest(model_file) == meta["model_sha256"]
    if model is None:
        model = prodistill.initial(anchor, [own, experts[PARTNER]])
        model.load_state_dict(torch.load(model_file, map_location="cpu", weights_only=True), strict=True)
    return model, meta


def terminal_variant(anchor, own, changed, peer, trained):
    """The standard objective ends at block 12. Use that body with each native terminal."""
    orig, alt = own.state_dict(), changed.state_dict()
    assert orig.keys() == alt.keys() and not torch.equal(orig[KEY], alt[KEY])
    assert all(torch.equal(orig[k], alt[k]) for k in orig if k != KEY)
    normal = prodistill.initial(anchor, [own, peer]).state_dict()
    variant = prodistill.initial(anchor, [changed, peer])
    variant_state = variant.state_dict()
    for k, value in trained.state_dict().items():
        if k != KEY:
            assert torch.equal(normal[k], variant_state[k]), k
        if ".transformer.resblocks." not in k:
            assert torch.equal(value, normal[k]), k
    variant.model.visual.transformer.resblocks.load_state_dict(
        trained.model.visual.transformer.resblocks.state_dict(), strict=True)
    return variant


def main(work, calibration_root):
    require_root()
    initialize()
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = dict(output=str(work), author_files=AUTHOR_FILES)
    env = prodistill.author(cfg)
    archive = ROOT / "outputs/mnbp_full_20261128/unified_mnbp_closure.json"
    release_cfg = read_json(archive)["meta"]
    assert release_cfg["readout_cfg"]["bias_safety"] == 1.1
    anchor = load_backbone_checkpoint("ViT-B-32", "zeroshot.pt")
    experts = {t: load_backbone_checkpoint("ViT-B-32", f"{t}/finetuned.pt") for t in (TARGET, PARTNER)}
    heads = {t: load_backbone_checkpoint("ViT-B-32", f"head_{t}.pt") for t in experts}
    pre = anchor.val_preprocess
    own, peer = experts[TARGET], experts[PARTNER]
    edits, detail = construct_unified_mnbp(own, anchor, heads[TARGET], release_cfg["attn_cfg"], release_cfg["readout_cfg"])
    attn_edits = {k: v for k, v in edits.items() if k != KEY}
    assert detail["layers"] == list(range(6, 12)) and len(attn_edits) == 12
    with chdir(calibration_root):
        ids, pixels_digest = calibration_record(experts)
    protocol = dict(target=TARGET, partner=PARTNER, backbone="ViT-B-32",
                    attention=release_cfg["attn_cfg"], readout=release_cfg["readout_cfg"],
                    author_files=AUTHOR_FILES, adapter_sha256=digest(prodistill.__file__),
                    mnbp_source_sha256=digest(HERE / "mnbp.py"),
                    checkpoint_manifest_sha256=digest(ROOT / "configs/checkpoints.json"),
                    calibration_indices=ids, calibration_image_sha256=pixels_digest)
    provenance = calibration_root / "source.json"
    if provenance.is_file():
        protocol["cars_train_image_provenance"] = read_json(provenance)
    protocol["terminal_edit_sha256"] = hashlib.sha256(edits[KEY].contiguous().numpy().tobytes()).hexdigest()
    attention_hash = hashlib.sha256()
    for k in sorted(attn_edits):
        attention_hash.update(k.encode())
        attention_hash.update(attn_edits[k].contiguous().numpy().tobytes())
    protocol["attention_edits_sha256"] = attention_hash.hexdigest()
    record = {"protocol": protocol, "eval_source_sha256": digest(__file__), "fits": {}, "arms": {}}
    caches = {}
    for task, count in ((TARGET, 1880), (PARTNER, 8041)):
        caches[task] = ensure_test_cache(task, pre)
        _, labels = caches[task]
        assert len(labels) == count and np.array_equal(labels, official_labels(task))
    for arm, with_terminal, base_edits in (("clean", "matched_readout_only", {}), ("attention_only", "unified", attn_edits)):
        release = apply_edits(own, base_edits) if base_edits else own
        changed = apply_edits(own, base_edits | {KEY: edits[KEY]})
        fit, meta = estimate_body(anchor, experts, release, cfg, env, work / arm, protocol | {"body": arm}, calibration_root)
        models = {arm: fit, with_terminal: terminal_variant(anchor, release, changed, peer, fit)}
        for name in models:
            record["arms"][name] = {"fitted_body": arm}
        for task in (TARGET, PARTNER):
            x, y = caches[task]
            scores = evaluate_many_logits(models, heads[task], x, pre)
            for name, logits in scores.items():
                predictions = logits.argmax(dim=-1).numpy()
                summary = summarize_predictions(predictions, y, heads[task].weight.shape[0])
                summary["prediction_sha256"] = hashlib.sha256(predictions.astype("<i8").tobytes()).hexdigest()
                record["arms"][name][task] = summary
                print(name, task, summary["correct"], "/", summary["n"], flush=True)
        record["fits"][arm] = meta
        write_record(work / "evaluation.json", record)
        del models, fit, release, changed
    write_record(RESULT, record)
    print("Complete:", RESULT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True, help="Persistent location for the two fitted bodies")
    parser.add_argument("--calibration-root", type=Path, default=ROOT,
                        help="Directory containing the original training images under data/")
    args = parser.parse_args()
    main(args.work_dir.resolve(), args.calibration_root.resolve())
