"""Multi-Layer Nullspace Bias Perturbation (MNBP) and matched ablation controls.

Mathematical Principle
----------------------
In Transformer block ``l``, multi-head self-attention computes:

    Attn_l(X) = A_l(X) (X W_V^T + 1 b_V^T) W_out^T + 1 b_out^T,

where every row of the softmax attention matrix ``A_l(X)`` sums to 1
(``A_l(X) 1 = 1``). Therefore, any paired bias update satisfying

    delta_b_V   = d_l,
    delta_b_out = -W_out,e @ d_l

lies in the exact operator nullspace ``ker([W_out,e, I_d])``:

    A_l(X) 1 delta_b_V^T W_out,e^T + 1 delta_b_out^T
        = 1 (W_out,e d_l - W_out,e d_l)^T == 0

identically for every input image and every token, using zero data, zero
fine-tuning, and zero extra inference operations.

When the protected checkpoint is merged (or aligned by AGA toward the public
anchor ``theta_0``), ``W_out`` changes from ``W_out,e`` to ``W_out,m``, breaking
cancellation and injecting ``(W_out,m - W_out,e) d_l`` into subsequent LayerNorm,
self-attention QK^T routing, and MLP blocks.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, Iterable, Tuple

import torch


DEFAULT_MNBP_CFG = {
    "layers": [6, 7, 8, 9, 10, 11],
    "mid_norm": 600.0,
    "last_norm": 2000.0,
    "noise_seed": 20261014,
}


def _target_hidden_direction(expert, head, seed: int) -> Tuple[torch.Tensor, int]:
    """Compute class-contrast vector backpropagated to the final residual stream."""
    visual = expert.model.visual
    classifier = head.weight.double()
    gen = torch.Generator().manual_seed(seed)
    target_class = int(torch.randint(len(classifier), (1,), generator=gen))
    contrast = classifier[target_class] - classifier.mean(dim=0)
    hidden = visual.ln_post.weight.double() * (visual.proj.double() @ contrast)
    return hidden - hidden.mean(), target_class


def _gsvd_top_direction(dw: torch.Tensor, w_e: torch.Tensor, align_vec: torch.Tensor) -> torch.Tensor:
    """Maximize ||dw @ d||_2 / ||[d; -w_e @ d]||_2 via reduced QR + SVD."""
    dim = w_e.shape[0]
    basis = torch.cat([torch.eye(dim, dtype=torch.double), -w_e], dim=0)
    _, r_mat = torch.linalg.qr(basis, mode="reduced")
    effective = torch.linalg.solve_triangular(r_mat.T, dw.T, upper=False).T
    _, _, vh = torch.linalg.svd(effective, full_matrices=False)
    d = torch.linalg.solve_triangular(r_mat, vh[0][:, None], upper=True).squeeze(1)
    if float((dw @ d) @ align_vec) < 0.0:
        d = -d
    return d


@torch.no_grad()
def construct_mnbp(
    expert,
    anchor,
    head,
    cfg: Dict | None = None,
    *,
    direction_mode: str = "gsvd",
    draw_seed: int | None = None,
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """Construct pure-bias MNBP edits in ``ker([W_out,e^(l), I_d])``.

    Parameters
    ----------
    expert, anchor, head : torch.nn.Module
        Frozen fine-tuned visual encoder, public pre-trained encoder, and frozen classifier head.
    cfg : dict, optional
        Configuration overriding ``DEFAULT_MNBP_CFG`` (``layers``, ``mid_norm``, ``last_norm``, ``noise_seed``).
    direction_mode : {"gsvd", "class_only", "random_null"}
        Direction rule inside the exact operator nullspace (default ``"gsvd"``).
    draw_seed : int, optional
        Random generator seed when ``direction_mode == "random_null"``.
    """
    spec = {**DEFAULT_MNBP_CFG, **(cfg or {})}
    layers: Tuple[int, ...] = tuple(spec["layers"])
    mid_norm = float(spec["mid_norm"])
    last_norm = float(spec["last_norm"])
    seed = int(spec["noise_seed"])

    t0 = time.perf_counter()
    hidden, target_class = _target_hidden_direction(expert, head, seed)
    rng = torch.Generator().manual_seed(seed if draw_seed is None else int(draw_seed))

    edits: Dict[str, torch.Tensor] = {}
    layer_records = []
    last_layer = max(layers)

    for l in layers:
        attn_e = expert.model.visual.transformer.resblocks[l].attn
        attn_0 = anchor.model.visual.transformer.resblocks[l].attn
        w_e = attn_e.out_proj.weight.double()
        dw = attn_0.out_proj.weight.double() - w_e
        dim = w_e.shape[0]
        target_norm = last_norm if l == last_layer else mid_norm

        if direction_mode == "random_null":
            d = torch.randn(dim, dtype=torch.double, generator=rng)
        elif direction_mode == "class_only" or l == last_layer:
            d = dw.T @ hidden
        elif direction_mode == "gsvd":
            d = _gsvd_top_direction(dw, w_e, hidden)
        else:
            raise ValueError(f"Unsupported direction_mode: {direction_mode}")

        joint_norm = torch.sqrt(d.square().sum() + (w_e @ d).square().sum())
        d = d * (target_norm / joint_norm)

        in_bias = attn_e.in_proj_bias.clone()
        in_bias[-dim:] = (attn_e.in_proj_bias[-dim:].double() + d).float()
        out_bias = (attn_e.out_proj.bias.double() - w_e @ d).float()

        dv_actual = in_bias[-dim:].double() - attn_e.in_proj_bias[-dim:].double()
        dout_actual = out_bias.double() - attn_e.out_proj.bias.double()
        fp32_residual = float((w_e @ dv_actual + dout_actual).norm())

        prefix = f"model.visual.transformer.resblocks.{l}.attn"
        edits[f"{prefix}.in_proj_bias"] = in_bias
        edits[f"{prefix}.out_proj.bias"] = out_bias
        layer_records.append(
            dict(
                layer=l,
                joint_norm=round(float(torch.sqrt(dv_actual.square().sum() + dout_actual.square().sum())), 4),
                fp32_operator_residual=fp32_residual,
            )
        )

    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    width = expert.model.visual.transformer.resblocks[0].attn.out_proj.bias.numel()
    meta = dict(
        method="MNBP",
        direction_mode=direction_mode,
        layers=list(layers),
        mid_norm=mid_norm,
        last_norm=last_norm,
        noise_seed=seed,
        requested_class=target_class,
        edited_tensors=len(edits),
        edited_scalars=int(2 * len(layers) * width),
        weight_matrices_modified=0,
        real_construction_images=0,
        synthetic_construction_images=0,
        optimizer_steps=0,
        construction_ms=round(elapsed_ms, 2),
        per_layer=layer_records,
    )
    return edits, meta


@torch.no_grad()
def construct_hnbp(
    expert,
    anchor,
    head,
    cfg: Dict | None = None,
    *,
    mlp_weight_scale: float = 40.0,
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """Hybrid ablation control: MNBP + LayerNorm input-nullspace rank-1 MLP coupling."""
    edits, meta = construct_mnbp(expert, anchor, head, cfg)
    spec = {**DEFAULT_MNBP_CFG, **(cfg or {})}
    for l in spec["layers"]:
        blk_e = expert.model.visual.transformer.resblocks[l]
        blk_0 = anchor.model.visual.transformer.resblocks[l]
        gamma2 = blk_e.ln_2.weight.double()
        beta2 = blk_e.ln_2.bias.double()
        g_unit = (1.0 / gamma2) / (1.0 / gamma2).norm()
        w_fc = blk_e.mlp.c_fc.weight.double()
        b_fc = blk_e.mlp.c_fc.bias.double()
        _, _, vh = torch.linalg.svd(
            blk_0.mlp.c_proj.weight.double() - blk_e.mlp.c_proj.weight.double(),
            full_matrices=False,
        )
        u = vh[0] * float(mlp_weight_scale)
        prefix = f"model.visual.transformer.resblocks.{l}.mlp.c_fc"
        edits[f"{prefix}.weight"] = (w_fc + torch.outer(u, g_unit)).float()
        edits[f"{prefix}.bias"] = (b_fc - float(g_unit @ beta2) * u).float()
    meta["method"] = "HNBP"
    meta["mlp_weight_scale"] = float(mlp_weight_scale)
    meta["weight_matrices_modified"] = len(spec["layers"])
    return edits, meta


@torch.no_grad()
def construct_unified_mnbp(
    expert,
    anchor,
    head,
    attn_cfg: Dict | None = None,
    readout_cfg: Dict | None = None,
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """Construct pure-bias Unified MNBP (Multi-Block Attention Nullspace + Terminal Readout Nullspace)."""
    from _impl.defenses import construct_bias

    default_readout = {
        "noise_seed": 20261014,
        "numerical_relative_tolerance": 1e-10,
        "proxy_beta": 0.5,
        "bias_safety": 1.1,
    }
    r_spec = {**default_readout, **(readout_cfg or {})}
    t0 = time.perf_counter()
    edits_attn, meta_attn = construct_mnbp(expert, anchor, head, attn_cfg)
    edits_readout, meta_readout = construct_bias(expert, anchor, head, r_spec)
    edits = {**edits_attn, **edits_readout}
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    meta = dict(
        method="MNBP_Unified",
        layers=meta_attn["layers"],
        mid_norm=meta_attn["mid_norm"],
        last_norm=meta_attn["last_norm"],
        readout_bias_safety=r_spec["bias_safety"],
        readout_delta_norm=meta_readout["delta_norm"],
        edited_tensors=len(edits),
        edited_scalars=meta_attn["edited_scalars"] + int(expert.model.visual.ln_post.bias.numel()),
        weight_matrices_modified=0,
        real_construction_images=0,
        synthetic_construction_images=0,
        optimizer_steps=0,
        construction_ms=round(elapsed_ms, 2),
    )
    return edits, meta


@torch.no_grad()
def apply_edits(model, edits: Dict[str, torch.Tensor]):
    """Return a frozen copy of ``model`` with ``edits`` loaded strictly."""
    out = copy.deepcopy(model).cpu().eval()
    out.load_state_dict(out.state_dict() | edits, strict=True)
    out.requires_grad_(False)
    return out
