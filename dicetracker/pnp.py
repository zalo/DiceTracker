"""Confidence-weighted PnP for dice (reference implementation; web/pnp.js mirrors it).

The network predicts, per keypoint, a 2-D position and the Cholesky factor of a 2x2 *precision*
matrix (in normalised image units, scaled by the box area).  We turn that into a per-keypoint
whitening matrix A (pixels -> sigma units) and minimise

        sum_k  huber( || A_k (project(R X_k + t) - x_k) || )

over the 6-DoF pose with Levenberg-Marquardt, starting from many rotations (the 60 icosahedral
rotations) and a translation back-projected from the detection box, keeping the best.
"""
from __future__ import annotations

import numpy as np

from dicetracker.dice_geom import DICE_TYPES, NUM_KEYPOINTS, all_dice

DICE = all_dice()
INIT_ROTS = DICE["d20"].sym_rots  # 60 well-spread rotations
NKPC = [NUM_KEYPOINTS[k] for k in DICE_TYPES]


def rodrigues(w):
    """Batched axis-angle -> rotation matrix.  w: (...,3)"""
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    k = w / np.maximum(th, 1e-12)
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def whitening_from_pred(kp_raw, box_wh, W, H):
    """kp_raw: (K,8) network channels; box_wh normalised.  Returns xy px (K,2), A (K,2,2) with r = A @ d_px."""
    area = max(float(box_wh[0] * box_wh[1]), 1e-8)
    l11, l21, l22 = np.exp(np.clip(kp_raw[:, 4], -10, 12)), kp_raw[:, 5], np.exp(np.clip(kp_raw[:, 6], -10, 12))
    A = np.zeros((len(kp_raw), 2, 2))
    A[:, 0, 0], A[:, 0, 1], A[:, 1, 1] = l11 / W, l21 / H, l22 / H
    A /= np.sqrt(area)
    xy = kp_raw[:, :2] * [W, H]
    return xy, A


def _cost_jac(R, t, X, x, A, Kc, delta):
    """Batched over M poses.  R (M,3,3), t (M,3).  Returns cost (M,), JtJ (M,6,6), Jtr (M,6)."""
    Pc = X @ R.transpose(0, 2, 1) + t[:, None]                      # (M,K,3)
    z = np.maximum(Pc[..., 2], 1e-4)
    fx, fy, cx, cy = Kc
    u = np.stack([fx * Pc[..., 0] / z + cx, fy * Pc[..., 1] / z + cy], -1)
    r = np.einsum("kij,mkj->mki", A, u - x)                         # whitened residual (M,K,2)
    n = np.linalg.norm(r, axis=-1)
    w = np.where(n > delta, delta / np.maximum(n, 1e-12), 1.0)      # huber IRLS weights
    cost = (np.where(n > delta, delta * (2 * n - delta), n * n)).sum(1)
    Jp = np.zeros(Pc.shape[:2] + (2, 3))
    Jp[..., 0, 0], Jp[..., 0, 2] = fx / z, -fx * Pc[..., 0] / z ** 2
    Jp[..., 1, 1], Jp[..., 1, 2] = fy / z, -fy * Pc[..., 1] / z ** 2
    Jp = np.einsum("kij,mkjl->mkil", A, Jp)                         # (M,K,2,3)
    S = np.zeros(Pc.shape[:2] + (3, 3))                             # -[Pc]x
    S[..., 0, 1], S[..., 0, 2], S[..., 1, 0], S[..., 1, 2], S[..., 2, 0], S[..., 2, 1] = Pc[..., 2], -Pc[..., 1], -Pc[..., 2], Pc[..., 0], Pc[..., 1], -Pc[..., 0]
    J = np.concatenate([Jp @ S, Jp], -1)                            # (M,K,2,6)   d r / d[w, t]
    Jw = J * w[..., None, None]
    JtJ = np.einsum("mkia,mkib->mab", Jw, J)
    Jtr = np.einsum("mkia,mki->ma", Jw, r)
    return cost, JtJ, Jtr


def _lm(R, t, X, x, A, Kc, iters, delta=3.0):
    lam = np.full(len(R), 1e-3)
    cost, JtJ, Jtr = _cost_jac(R, t, X, x, A, Kc, delta)
    I6 = np.eye(6)
    for _ in range(iters):
        H = JtJ + lam[:, None, None] * (I6 * np.maximum(np.einsum("mii->mi", JtJ), 1e-9)[:, None, :] * I6 + 1e-9 * I6)
        try:
            d = -np.linalg.solve(H, Jtr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        Rn = rodrigues(d[:, :3]) @ R
        tn = rodrigues(d[:, :3]) @ t[..., None]
        tn = tn[..., 0] + d[:, 3:]
        c2, JtJ2, Jtr2 = _cost_jac(Rn, tn, X, x, A, Kc, delta)
        ok = (c2 < cost) & (tn[:, 2] > 0)
        R = np.where(ok[:, None, None], Rn, R); t = np.where(ok[:, None], tn, t)
        JtJ = np.where(ok[:, None, None], JtJ2, JtJ); Jtr = np.where(ok[:, None], Jtr2, Jtr)
        cost = np.where(ok, c2, cost)
        lam = np.where(ok, lam * 0.4, lam * 6.0)
    return R, t, cost, JtJ


def solve_pnp(kind, xy, A, Kmat, box_px, scale=1.0, prev=None):
    """Weighted PnP for one die.

    xy (K,2) px, A (K,2,2) whitening, Kmat 3x3 intrinsics, box_px (cx,cy,w,h) px for initialisation.
    Returns dict(R, t, cost, cov) with camera-from-die pose (OpenCV convention).
    """
    die = DICE[kind]
    X = die.verts * scale
    Kc = (Kmat[0, 0], Kmat[1, 1], Kmat[0, 2], Kmat[1, 2])
    size = max(box_px[2], box_px[3], 1.0)
    z0 = 0.5 * (Kc[0] + Kc[1]) * 2.0 * die.radius * scale * 0.9 / size
    t0 = np.array([(box_px[0] - Kc[2]) / Kc[0] * z0, (box_px[1] - Kc[3]) / Kc[1] * z0, z0])
    R0 = INIT_ROTS
    t0s = np.tile(t0, (len(R0), 1))
    if prev is not None:
        R0 = np.concatenate([prev[0][None], R0]); t0s = np.concatenate([prev[1][None], t0s])
    R, t, cost, _ = _lm(R0, t0s, X, xy, A, Kc, 6)
    best = np.argsort(cost)[:4]
    R, t, cost, JtJ = _lm(R[best], t[best], X, xy, A, Kc, 25)
    b = int(np.argmin(cost))
    try:
        cov = np.linalg.inv(JtJ[b] + 1e-9 * np.eye(6))
    except np.linalg.LinAlgError:
        cov = np.eye(6)
    return dict(R=R[b], t=t[b], cost=float(cost[b]), cov=cov, n=len(X))


def decode(logits, boxes, kps, sym, W, H, thr=0.4, kind="d6"):
    """Raw network outputs for one image -> list of detections.

    logits (Q,2) raw, boxes (Q,4) cxcywh normalised, kps (Q,8,8), sym (Q,24) logits.
    """
    p = 1 / (1 + np.exp(-logits[:, 0]))
    dets = []
    for q in np.argsort(-p):
        s = float(p[q])
        if s < thr:
            break
        b = boxes[q] * [W, H, W, H]
        if any(np.abs(b[:2] - d["box"][:2]).max() < 0.35 * min(b[2:].min(), d["box"][2:].min()) for d in dets):
            continue   # duplicate of a stronger detection
        raw = kps[q]
        xy, A = whitening_from_pred(raw, boxes[q, 2:], W, H)
        e = np.exp(sym[q] - sym[q].max())
        dets.append(dict(kind=kind, score=s, box=b, xy=xy, A=A, vis=1 / (1 + np.exp(-raw[:, 3])), sym_p=e / e.sum()))
    return dets


def resolve_identity(kind, R_pnp, sym_p, R_world_cam=None):
    """Combine the PnP rotation (valid up to symmetry) with the symmetry-head distribution.

    Returns (R_true estimate, k, p_k, top-value distribution dict) -- the latter only if R_world_cam is given.
    """
    die = DICE[kind]
    k = int(np.argmax(sym_p))
    R_true = R_pnp @ die.sym_rots[k].T
    tops = {}
    if R_world_cam is not None:
        for kk, pk in enumerate(sym_p):
            v = die.top_value(R_world_cam @ R_pnp @ die.sym_rots[kk].T)
            tops[v] = tops.get(v, 0.0) + float(pk)
    return R_true, k, float(sym_p[k]), tops


def rot_err_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def rot_err_sym_deg(kind, R_est, R_gt):
    """Smallest rotation error over the die's symmetry group."""
    S = DICE[kind].sym_rots
    tr = np.einsum("ij,sjk,ik->s", R_gt, S, R_est)          # trace(R_est^T R_gt S)
    return float(np.degrees(np.arccos(np.clip((tr.max() - 1) / 2, -1, 1))))
