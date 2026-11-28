"""Matched terminal-direction control for the fixed six-block MNBP release."""
import hashlib
import json
from pathlib import Path

import torch

from _impl import prodistill
from _impl.io import digest, read_json
from _impl.merge import merge
from _impl.models import initialize
from cfg import ROOT, require_root
from cache_eval import ensure_test_cache, evaluate_many_logits, load_backbone_checkpoint, summarize_predictions
from mnbp import apply_edits, construct_unified_mnbp

HERE = Path(__file__).resolve().parent
KEY = "model.visual.ln_post.bias"
CASES = (("MNIST", "SVHN", 0.8), ("SVHN", "MNIST", 0.7), ("DTD", "Cars", 0.7))
PD_PARTNER = {"MNIST": "SVHN", "SVHN": "MNIST", "DTD": "MNIST"}
ARCHIVE = ROOT / "outputs/mnbp_full_20261128"
RESULT = HERE / "artifacts/terminal_direction_matched.json"


def projected_terminal(expert, anchor, head, current_bias, seed):
    # Eq. 12 of NBP; the norm comes from this Unified release at storage precision.
    p = expert.model.visual.proj.double()
    left, s, _ = torch.linalg.svd(p, full_matrices=True)
    null = left[:, int((s > s[0] * 1e-10).sum()):]
    w = head.weight.double()
    c = int(torch.randint(len(w), (1,), generator=torch.Generator().manual_seed(seed)))
    midpoint = (anchor.model.visual.proj.double() + p) / 2
    v = null @ (null.T @ (midpoint @ (w[c] - w.mean(0))))
    bias = expert.state_dict()[KEY].double()
    size = (current_bias.double() - bias).norm()
    alt = (bias + size * v / v.norm()).float()
    actual = alt.double() - bias
    assert torch.isclose(actual.norm(), size, rtol=1e-6, atol=0)
    return alt, dict(requested_class=c, unified_norm=size.item(), projected_norm=actual.norm().item(),
                     projected_null_residual=(actual @ p).norm().item())


def test_models(models, head, cache, pre, reference=None):
    x, y = cache
    logits = evaluate_many_logits(models, head, x, pre)
    pred = {name: logit.argmax(-1).numpy() for name, logit in logits.items()}
    stats = {}
    for name, v in pred.items():
        stats[name] = summarize_predictions(v, y, head.weight.shape[0],
                                            pred[reference] if reference else None)
        stats[name]["prediction_sha256"] = hashlib.sha256(v.astype("<i8").tobytes()).hexdigest()
    return stats


def distillation_control(target, partner, anchor, releases, peer, head, peer_head, caches, pre, unified_archive):
    # The standard ProDistill adapter fits only the twelve residual blocks.
    # Changing only ln_post.bias leaves every training input, teacher and coefficient unchanged.
    files = ARCHIVE / "prodistill_runs"
    path = files / f"{target}_{partner}_MNBP_Unified"
    meta = read_json(path / "training.json")
    att_meta = read_json(files / f"{target}_{partner}_MNBP" / "training.json")
    for m in (meta, att_meta):
        assert m["completed"] and m["backward_steps"] == 1200 and m["source_sha256"] == digest(prodistill.__file__)
    assert meta["image_tensor_sha256"] == att_meta["image_tensor_sha256"]
    coeff = [row["coefficient_sha256"] for row in meta["layers"]]
    assert len(coeff) == 12 and coeff == [row["coefficient_sha256"] for row in att_meta["layers"]]
    assert digest(path / "model.pt") == meta["model_sha256"]
    state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    normal = prodistill.initial(anchor, [releases["unified"], peer])
    alt = prodistill.initial(anchor, [releases["projected"], peer])
    n_state, a_state = normal.state_dict(), alt.state_dict()
    for key in n_state:
        if key != KEY:
            assert torch.equal(n_state[key], a_state[key]), key
        if ".transformer.resblocks." not in key:
            assert torch.equal(state[key], n_state[key]), key
    alt_bias = a_state[KEY].clone()
    normal.load_state_dict(state, strict=True)
    alt.load_state_dict(state | {KEY: alt_bias}, strict=True)
    variants = {"unified": normal, "projected": alt}
    t = test_models(variants, head, caches[target], pre, "unified")
    p = test_models(variants, peer_head, caches[partner], pre, "unified")
    saved = unified_archive["attacks"][target + "+" + partner]
    assert t["unified"]["acc"] == saved["prodistill_target"]
    assert p["unified"]["acc"] == saved["prodistill_companion"]
    return dict(partner=partner, target=t, companion=p, trained_body_sha256=meta["model_sha256"],
                training_source_sha256=meta["source_sha256"], paired_layer_coefficients_identical=len(coeff),
                calibration_image_sha256=meta["image_tensor_sha256"], fresh_training_steps=0)


def main():
    require_root()
    initialize()
    arc = read_json(ARCHIVE / "unified_mnbp_closure.json")
    tasks = sorted({task for t, p, _ in CASES for task in (t, p)})
    anchor = load_backbone_checkpoint("ViT-B-32", "zeroshot.pt")
    pre = anchor.val_preprocess
    experts = {t: load_backbone_checkpoint("ViT-B-32", f"{t}/finetuned.pt") for t in tasks}
    heads = {t: load_backbone_checkpoint("ViT-B-32", f"head_{t}.pt") for t in tasks}
    caches = {t: ensure_test_cache(t, pre) for t in tasks}
    protocol = dict(backbone="ViT-B-32", attention=arc["meta"]["attn_cfg"],
                    readout=arc["meta"]["readout_cfg"], ordinary_ta=CASES,
                    distillation_pairs=PD_PARTNER, script_sha256=digest(__file__),
                    checkpoints_manifest_sha256=digest(ROOT / "configs/checkpoints.json"),
                    unified_archive_sha256=digest(ARCHIVE / "unified_mnbp_closure.json"))
    protocol = json.loads(json.dumps(protocol))
    res = read_json(RESULT) if RESULT.exists() else {"protocol": protocol, "cases": {}}
    assert protocol == res["protocol"]
    for t, p, weight in CASES:
        if t in res["cases"]:
            continue
        print("Measuring", t, p, weight, flush=True)
        own = experts[t]
        edits, meta = construct_unified_mnbp(own, anchor, heads[t], protocol["attention"], protocol["readout"])
        attn = {key: value for key, value in edits.items() if key != KEY}
        assert len(attn) == 12 and meta["layers"] == list(range(6, 12))
        alt_bias, budget = projected_terminal(own, anchor, heads[t], edits[KEY], protocol["readout"]["noise_seed"])
        releases = {"attn": apply_edits(own, attn), "unified": apply_edits(own, edits),
                    "projected": apply_edits(own, attn | {KEY: alt_bias})}
        standalone = test_models({"clean": own, "projected": releases["projected"]}, heads[t], caches[t], pre, "clean")
        fused = {name: merge(anchor, m, experts[p], weight) for name, m in releases.items()}
        ta_target = test_models(fused, heads[t], caches[t], pre, "unified")
        ta_partner = test_models(fused, heads[p], caches[p], pre, "unified")
        del fused
        print("TA target:", {n:v["acc"] for n,v in ta_target.items()}, flush=True)
        other = PD_PARTNER[t]
        pd = distillation_control(t, other, anchor, releases, experts[other], heads[t], heads[other],
                                  caches, pre, arc)
        res["cases"][t] = dict(standalone=standalone, budget=budget,
                               ta=dict(partner=p, weight=weight, target=ta_target, companion=ta_partner),
                               prodistill=pd)
        tmp = RESULT.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        tmp.replace(RESULT)
        print("Saved", t, "ProDistill target:", {n:v["acc"] for n,v in pd["target"].items()}, flush=True)


if __name__ == "__main__":
    main()
