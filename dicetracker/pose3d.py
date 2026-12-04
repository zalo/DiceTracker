"""3-D pose terms for training (after MEgATrack's relative-distance idea, plus a pose loss the paper does not have).

Extra network outputs, all observable in the image and independent of the camera intrinsics:
  rel_i   per corner: (distance of corner i to the camera centre - mean over the 8 corners) / die edge length
  rho     per die: apparent size, f * edge / mean distance, in units of the input image width (predicted as log)
With intrinsics K the corners are lifted to 3-D camera space, a rigid transform is fitted in closed form
(Procrustes, with a Newton-Schulz polar step instead of an SVD because a cube's corner covariance is isotropic and
the SVD gradient is singular there), and the transformed model corners are compared with the ground truth.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def lift(uv_px, rel, log_rho, K, edge, width):
    """uv_px (n,8,2) pixels, rel (n,8), log_rho (n,), K (n,3,3), edge (n,), width scalar -> camera-space corners (n,8,3)."""
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    ray = torch.stack([(uv_px[..., 0] - cx[:, None]) / fx[:, None], (uv_px[..., 1] - cy[:, None]) / fy[:, None], torch.ones_like(uv_px[..., 0])], -1)
    ray = ray / ray.norm(dim=-1, keepdim=True)
    dbar = torch.sqrt(fx * fy) * edge / (torch.exp(log_rho) * width)
    return ray * (dbar[:, None] + edge[:, None] * rel)[..., None]


def targets(P_gt, K, edge, width):
    """Ground-truth rel (n,8) and log_rho (n,) from camera-space corners."""
    d = P_gt.norm(dim=-1)
    dbar = d.mean(1)
    return (d - dbar[:, None]) / edge[:, None], torch.log(torch.sqrt(K[:, 0, 0] * K[:, 1, 1]) * edge / (dbar * width))


def procrustes(P, X, iters=12):
    """Rigid (R, t) with R X + t ~ P.  P, X (n,8,3).  Differentiable and stable for isotropic point sets."""
    Pc, Xc = P.mean(1, keepdim=True), X.mean(1, keepdim=True)
    M = (P - Pc).transpose(1, 2) @ (X - Xc)                                   # ~ R * (X^T X) = c R for a cube
    # Scale by the Frobenius norm: every singular value is then <= 1, inside the iteration's convergence region even
    # for degenerate inputs (all predicted points coincident, as at the start of training); a tiny identity keeps the
    # rank-deficient case finite.
    Y = M / M.flatten(1).norm(dim=1).clamp(min=1e-8)[:, None, None] + 1e-6 * torch.eye(3, dtype=M.dtype, device=M.device)
    for _ in range(iters):                                                    # Newton-Schulz iteration to the polar factor
        Y = 1.5 * Y - 0.5 * Y @ Y.transpose(1, 2) @ Y
    t = Pc.squeeze(1) - (Y @ Xc.transpose(1, 2)).squeeze(-1)
    return Y, t


def nll_laplace(err, log_b):
    log_b = log_b.clamp(-7.0, 3.0)
    return (err.abs() * torch.exp(-log_b) + log_b).mean()


def losses(uv_norm, rel, rel_logb, log_rho, rho_logb, P_gt, X, K, edge, res):
    """All inputs for matched dice, ground truth already symmetric-relabelled.  Returns dict of scalar losses."""
    rel_t, rho_t = targets(P_gt, K, edge, res)
    P = lift(uv_norm * res, rel, log_rho, K, edge, res)
    R, t = procrustes(P, X)
    fit = (X @ R.transpose(1, 2)) + t[:, None]
    e = edge[:, None, None]
    return dict(rel=nll_laplace(rel - rel_t, rel_logb), rho=nll_laplace(log_rho - rho_t, rho_logb),
                pose=F.smooth_l1_loss(fit / e, P_gt / e, beta=0.25), lift=F.smooth_l1_loss(P / e, P_gt / e, beta=0.25),
                pos_mm=((fit.mean(1) - P_gt.mean(1)).norm(dim=-1) * 1000).mean().detach())
