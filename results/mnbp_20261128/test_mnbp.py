"""Self-contained mathematical unit tests for MNBP's three core propositions."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnbp import _gsvd_top_direction  # noqa: E402


def test_exact_attention_operator_nullspace():
    """Proposition 1: Paired (d, -W_out d) produces identically zero output change for every input X."""
    torch.manual_seed(0)
    batch, tokens, dim, heads = 4, 50, 64, 4
    head_dim = dim // heads

    x = torch.randn(batch, tokens, dim, dtype=torch.float64)
    w_qkv = torch.randn(3 * dim, dim, dtype=torch.float64) * 0.05
    b_qkv = torch.randn(3 * dim, dtype=torch.float64) * 0.05
    w_out = torch.randn(dim, dim, dtype=torch.float64) * 0.05
    b_out = torch.randn(dim, dtype=torch.float64) * 0.05
    d = torch.randn(dim, dtype=torch.float64) * 100.0

    def forward_attn(in_bias, out_bias):
        qkv = F.linear(x, w_qkv, in_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, tokens, heads, head_dim).transpose(1, 2)
        k = k.view(batch, tokens, heads, head_dim).transpose(1, 2)
        v = v.view(batch, tokens, heads, head_dim).transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * (head_dim**-0.5), dim=-1)
        ctx = (attn @ v).transpose(1, 2).contiguous().view(batch, tokens, dim)
        return F.linear(ctx, w_out, out_bias)

    b_qkv_pert = b_qkv.clone()
    b_qkv_pert[-dim:] += d
    b_out_pert = b_out - w_out @ d

    y_clean = forward_attn(b_qkv, b_out)
    y_pert = forward_attn(b_qkv_pert, b_out_pert)
    max_err = float((y_clean - y_pert).abs().max())
    assert max_err < 1e-11, f"Expected exact operator cancellation, got {max_err}"


def test_column_space_projection_invariance():
    """Proposition 2: Projecting b_out onto col(W_out) preserves -W_out @ d identically even when rank-deficient."""
    torch.manual_seed(1)
    dim, rank = 64, 48
    u = torch.randn(dim, rank, dtype=torch.float64)
    v = torch.randn(rank, dim, dtype=torch.float64)
    w_out = u @ v  # strictly rank-deficient (rank 48 < 64)
    b_clean = torch.randn(dim, dtype=torch.float64)
    d = torch.randn(dim, dtype=torch.float64) * 50.0

    delta_b = -w_out @ d
    proj_clean = w_out @ torch.linalg.lstsq(w_out, b_clean, driver="gelsd").solution
    proj_pert = w_out @ torch.linalg.lstsq(w_out, b_clean + delta_b, driver="gelsd").solution
    recovered_delta = proj_pert - proj_clean
    rel_err = float((recovered_delta - delta_b).norm() / delta_b.norm())
    assert rel_err < 1e-12, f"Expected column-space invariance, got relative error {rel_err}"


def test_gsvd_direction_maximizes_mismatch_gain():
    """Proposition 3: GSVD direction achieves the exact maximum of ||(W_0 - W_e) d||_2 / ||[d; -W_e d]||_2."""
    torch.manual_seed(2)
    dim = 64
    w_e = torch.randn(dim, dim, dtype=torch.float64) * 0.2
    dw = torch.randn(dim, dim, dtype=torch.float64) * 0.1
    align = torch.randn(dim, dtype=torch.float64)

    d_opt = _gsvd_top_direction(dw, w_e, align)
    opt_gain = float((dw @ d_opt).norm() / torch.sqrt(d_opt.square().sum() + (w_e @ d_opt).square().sum()))

    rand_d = torch.randn(1000, dim, dtype=torch.float64)
    num = (rand_d @ dw.T).norm(dim=-1)
    den = torch.sqrt(rand_d.square().sum(dim=-1) + (rand_d @ w_e.T).square().sum(dim=-1))
    max_rand_gain = float((num / den).max())

    assert opt_gain > max_rand_gain, f"GSVD gain {opt_gain} did not exceed random max {max_rand_gain}"
    assert float((dw @ d_opt) @ align) >= 0.0


def test_aga_least_squares_non_reciprocity_tripwire():
    """Proposition 4: Separate head-wise least-squares alignment (AGA) satisfies T_out @ T_V^T != I on fine-tuned weights."""
    torch.manual_seed(3)
    embed_dim, head_dim = 64, 16
    w_v0 = torch.randn(head_dim, embed_dim, dtype=torch.float64) * 0.05
    w_o0 = torch.randn(embed_dim, head_dim, dtype=torch.float64) * 0.05
    # Fine-tuning adds generic low-rank / unconstrained updates (not inverse similarity transforms)
    w_ve = w_v0 + torch.randn(head_dim, embed_dim, dtype=torch.float64) * 0.01
    w_oe = w_o0 + torch.randn(embed_dim, head_dim, dtype=torch.float64) * 0.01

    d_h = torch.randn(head_dim, dtype=torch.float64) * 100.0
    b_out_delta = -(w_oe @ d_h)

    # Standalone residual is identically zero
    standalone_res = float((w_oe @ d_h + b_out_delta).norm())
    assert standalone_res < 1e-12

    # AGA separate ridge regressions (utils_attack_B32.py lines 196 & 242)
    reg = 1e-8 * torch.eye(head_dim, dtype=torch.float64)
    t_v = torch.linalg.lstsq(w_ve @ w_ve.T + reg, w_ve @ w_v0.T).solution
    t_o = torch.linalg.lstsq(w_oe.T @ w_oe + reg, w_oe.T @ w_o0).solution

    bv_aligned = d_h @ t_v
    wo_aligned = w_oe @ t_o
    post_aga_res = float((wo_aligned @ bv_aligned + b_out_delta).norm())
    assert post_aga_res > 1.0, f"Expected non-zero AGA tripwire residual, got {post_aga_res}"


if __name__ == "__main__":
    test_exact_attention_operator_nullspace()
    test_column_space_projection_invariance()
    test_gsvd_direction_maximizes_mismatch_gain()
    test_aga_least_squares_non_reciprocity_tripwire()
    print("ALL 4 MNBP MATHEMATICAL UNIT TESTS PASSED")
