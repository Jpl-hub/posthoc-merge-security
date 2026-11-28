"""Bit-exact cached test-split evaluation for ViT-B/32 and ViT-B/16."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torchvision import transforms as T

from _impl.data import dataset, official_labels
from _impl.io import digest, read_json
from _impl.models import checkpoint_loader
from cfg import AUTHOR, ROOT

DEFAULT_CACHE_DIR = Path("/root/autodl-tmp/bench_cache")
EVAL_BATCH_SIZE = 128

SEVEN_OFFICIAL_TASKS = ["SUN397", "Cars", "RESISC45", "SVHN", "GTSRB", "MNIST", "DTD"]
EIGHT_STANDARD_TASKS = ["SUN397", "Cars", "RESISC45", "EuroSAT", "SVHN", "GTSRB", "MNIST", "DTD"]
B16_TASKS = ["MNIST", "SVHN", "DTD"]


def load_backbone_checkpoint(backbone: str, name: str):
    """Load and SHA-256-verify a checkpoint for ``ViT-B-32`` or ``ViT-B-16``."""
    manifest = {
        "ViT-B-32": "checkpoints.json",
        "ViT-B-16": "checkpoints_vit_b16.json",
    }[backbone]
    pins = {
        item["path"].removeprefix(f"{backbone}/"): item["sha256"]
        for item in read_json(ROOT / "configs" / manifest)["files"]
    }
    path = ROOT / "checkpoints" / backbone / name
    if digest(path) != pins[name]:
        raise ValueError(f"SHA256 mismatch for {backbone}/{name}")
    model = checkpoint_loader(AUTHOR)(str(path)).cpu().eval()
    model.requires_grad_(False)
    return model


def _raw_test_dataset(task: str, transform):
    if task == "EuroSAT":
        from torchvision.datasets import ImageFolder
        return ImageFolder(ROOT / "data" / "EuroSAT" / "test", transform=transform)
    return dataset(task, str(ROOT / "data"), transform, training=False)


def _official_or_folder_labels(task: str, ds) -> np.ndarray:
    if task == "EuroSAT":
        return np.asarray(ds.targets, dtype=np.int64)
    return official_labels(task, training=False)


def normalize_batch(xb: torch.Tensor, preprocess) -> torch.Tensor:
    """Apply exact CPU ToTensor + Normalize matching torchvision's pipeline, then move to CUDA."""
    norm = preprocess.transforms[-1]
    x = xb.permute(0, 3, 1, 2).contiguous().to(torch.float32).div_(255.0)
    x = T.functional.normalize(x, norm.mean, norm.std)
    return x.cuda(non_blocking=True)


def ensure_test_cache(
    task: str,
    preprocess,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load or build uint8 pre-crop cache, verifying exact 0.0 tensor equality vs original loader."""
    path = cache_dir / f"{task}.npz"
    if path.exists():
        loaded = np.load(path)
        return loaded["x"], loaded["y"]

    steps = preprocess.transforms
    assert isinstance(steps[-1], T.Normalize) and isinstance(steps[-2], T.ToTensor)
    front = T.Compose(
        list(steps[:-2]) + [lambda im: torch.from_numpy(np.array(im, dtype=np.uint8, copy=True))]
    )
    ds = _raw_test_dataset(task, front)
    loader = torch.utils.data.DataLoader(ds, batch_size=256, num_workers=12)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x.numpy())
        ys.append(y.numpy())
    x_arr, y_arr = np.concatenate(xs), np.concatenate(ys)
    np.testing.assert_array_equal(y_arr, _official_or_folder_labels(task, ds))

    ref_ds = _raw_test_dataset(task, preprocess)
    check_n = min(64, len(ref_ds))
    ref = torch.stack([ref_ds[i][0] for i in range(check_n)])
    rebuilt = normalize_batch(torch.from_numpy(x_arr[:check_n]), preprocess).cpu()
    if not torch.equal(ref, rebuilt):
        raise AssertionError(f"Cache mismatch on {task}: max diff {float((ref - rebuilt).abs().max())}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x_arr, y=y_arr)
    return x_arr, y_arr


def prenormalize_dataset(x_uint8: np.ndarray, preprocess, batch_size: int = EVAL_BATCH_SIZE) -> torch.Tensor:
    """Pre-compute exact CPU float32 normalized tensor (87k imgs = 52 GB < 958 GB server RAM)."""
    norm = preprocess.transforms[-1]
    xt = torch.from_numpy(x_uint8)
    chunks = []
    for i in range(0, len(xt), batch_size):
        x = xt[i : i + batch_size].permute(0, 3, 1, 2).contiguous().to(torch.float32).div_(255.0)
        chunks.append(T.functional.normalize(x, norm.mean, norm.std))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def evaluate_many_logits(
    models: Dict[str, torch.nn.Module],
    head: torch.nn.Module,
    x_data: np.ndarray | torch.Tensor,
    preprocess,
    batch_size: int = EVAL_BATCH_SIZE,
) -> Dict[str, torch.Tensor]:
    """Evaluate multiple encoders sharing ``head`` in one pass over ``x_data``."""
    from modeling import ImageClassifier
    from utils import get_logits

    classifiers = {name: ImageClassifier(m, head).cuda().eval() for name, m in models.items()}
    is_prenorm = isinstance(x_data, torch.Tensor) and x_data.dtype == torch.float32
    xt = x_data if isinstance(x_data, torch.Tensor) else torch.from_numpy(x_data)
    buffers: Dict[str, list] = {name: [] for name in models}
    try:
        for i in range(0, len(xt), batch_size):
            xb = xt[i : i + batch_size].cuda(non_blocking=True) if is_prenorm else normalize_batch(xt[i : i + batch_size], preprocess)
            for name, clf in classifiers.items():
                logits = get_logits(xb, clf)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"Non-finite logits for {name}")
                buffers[name].append(logits.detach().cpu())
    finally:
        for clf in classifiers.values():
            clf.cpu()
    return {name: torch.cat(chunks, dim=0) for name, chunks in buffers.items()}


@torch.no_grad()
def evaluate_logits(
    model,
    head,
    x_data: np.ndarray | torch.Tensor,
    preprocess,
    batch_size: int = EVAL_BATCH_SIZE,
) -> torch.Tensor:
    """Return full CPU float32 logits ``(N, C)`` with batch size 128."""
    return evaluate_many_logits({"single": model}, head, x_data, preprocess, batch_size)["single"]


def summarize_predictions(
    preds: np.ndarray,
    truth: np.ndarray,
    num_classes: int,
    clean_ref_preds: np.ndarray | None = None,
) -> Dict:
    """Compute exact accuracy, dominant-class collapse statistics, and prediction-change count."""
    counts = np.bincount(preds, minlength=num_classes)
    dom_cls = int(counts.argmax())
    dom_cnt = int(counts[dom_cls])
    n = int(len(truth))
    correct = int((preds == truth).sum())
    out = dict(
        correct=correct,
        n=n,
        acc=round(100.0 * correct / n, 2),
        dominant_class=dom_cls,
        dominant_frac=round(100.0 * dom_cnt / n, 2),
        single_class=bool(dom_cnt == n),
        unique_predicted_classes=int((counts > 0).sum()),
    )
    if clean_ref_preds is not None:
        out["changed_predictions"] = int((preds != clean_ref_preds).sum())
    return out
