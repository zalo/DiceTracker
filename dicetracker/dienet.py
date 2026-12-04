"""DieNet: a per-die, temporally recurrent 3-D pose network, after UmeTrack (Han et al., SIGGRAPH Asia 2022).

UmeTrack                                   here
-----------------------------------------  ------------------------------------------------------------------
perspective crop per hand (virtual camera)  96x96 perspective crop per die: a virtual camera at the real camera's
                                            centre, looking at the die's predicted position, focal length set from
                                            the die's known edge length so the die fills a fixed part of the crop
regress 3-D root points, decode the rigid   regress the 8 cube corners in the virtual camera's frame (centre ray,
transform by SVD alignment                  log-depth, corner offsets in edge lengths); rigid transform by closed-form
                                            Procrustes (pose3d.procrustes)
known skeleton resolves scale               known die edge length resolves depth
recurrent temporal module                   GRU cell, one hidden state per tracked die
pose loss + acceleration loss               3-D corner L1 (raw + fitted) + acceleration error + symmetry-head CE
(no symmetry)                               ONE cube-symmetry relabelling is chosen per training sequence, so the corner
                                            labelling is continuous along a track; a 24-way head reads the pips

    python -m dicetracker.dienet train --data /fast/.../dataset7,/fast/.../dataset8 --out /fast/.../runs/dienet
    python -m dicetracker.dienet eval  --ckpt runs/dienet/last.pt --data /fast/.../dataset7/val
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dicetracker import pose3d
from dicetracker.dataset import decode_gop
from dicetracker.dice_geom import all_dice

warnings.filterwarnings("ignore")
DIE = all_dice()["d6"]
PERMS = torch.as_tensor(DIE.sym_perms, dtype=torch.long)
NSYM = len(PERMS)
S = 96                 # crop size
FILL = 0.62            # the die's bounding sphere spans this fraction of the crop
EDGE0 = float(np.linalg.norm(DIE.verts[0] - DIE.verts[1]))     # edge length at scale 1 (verts 0,1 differ in one coordinate)
X0 = DIE.verts / EDGE0                                         # model corners in edge lengths
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


# ----------------------------------------------------------------------------- geometry
def virtual_camera(center, edge):
    """Virtual perspective camera for a die believed to be at `center` (real camera coords, metres).

    Returns R_vr (virtual-from-real rotation: the minimal rotation taking the ray to the die onto the optical axis)
    and the focal length f_v in crop pixels.
    """
    d = float(np.linalg.norm(center))
    z = center / d
    v = np.cross([0.0, 0.0, 1.0], z); s = np.linalg.norm(v); c = z[2]
    if s < 1e-9:
        Rm = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Rm = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))        # maps e_z -> z
    f_v = FILL * S * d / (math.sqrt(3.0) * edge)
    return Rm.T, f_v


def crop_homography(K, R_vr, f_v):
    Kv = np.array([[f_v, 0, S / 2], [0, f_v, S / 2], [0, 0, 1.0]])
    return Kv @ R_vr @ np.linalg.inv(K)


NOUT = 8 * 3 + 1          # per corner: u, v (crop pixels), relative depth (edge lengths); + log depth of the die centre


def decode_points(out, f_v):
    """Head output -> 8 corners in the virtual camera frame, in edge lengths (the 3-D "root points" of UmeTrack).

    out (...,25): 8 x (u, v, rel) then dlog.  Corner i sits on the ray through crop pixel (u_i, v_i) at depth
    z_c + rel_i, where z_c is the nominal depth implied by the crop's focal length times exp(dlog).
    """
    kp = out[..., :24].reshape(*out.shape[:-1], 8, 3)
    f = f_v[..., None]
    zc = (f_v / S) * (math.sqrt(3.0) / FILL) * torch.exp(out[..., 24].clamp(-2, 2))
    z = torch.maximum(zc[..., None] + kp[..., 2], 0.25 * zc[..., None])      # every corner stays in front of the camera
    return torch.stack([(kp[..., 0] - S / 2) / f * z, (kp[..., 1] - S / 2) / f * z, z], -1)


def encode_targets(P, f_v):
    """Inverse of decode_points for ground-truth corners P (...,8,3): (u, v, rel) per corner and dlog."""
    f = f_v[..., None]
    zc = P[..., 2].mean(-1)
    zs = P[..., 2].clamp(min=1e-2)                                 # a die behind the virtual camera is masked out by the loss
    uvr = torch.stack([P[..., 0] / zs * f + S / 2, P[..., 1] / zs * f + S / 2, P[..., 2] - zc[..., None]], -1)
    return uvr, torch.log(zc.clamp(min=1e-2) / ((f_v / S) * (math.sqrt(3.0) / FILL)))


# ----------------------------------------------------------------------------- model
class DieNet(torch.nn.Module):
    """Crop encoder -> recurrent state per die -> (a) heat-maps for the 8 corners read out by soft-argmax, with a
    relative-depth map read out under the same distribution, (b) centre depth, symmetry logits, presence."""

    def __init__(self, backbone="mobilenetv4_conv_small", hidden=384, width=96, pretrained=True):
        super().__init__()
        import timm
        self.body = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(-4, -3, -2, -1))
        c2, c3, c4, c5 = self.body.feature_info.channels()

        def cbs(cin, cout, k=1):
            return torch.nn.Sequential(torch.nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), torch.nn.BatchNorm2d(cout), torch.nn.SiLU())
        self.red = cbs(c4, 32)
        self.fc = torch.nn.Sequential(torch.nn.Linear(32 * (S // 16) ** 2 + c5 + 1 + 6, hidden), torch.nn.SiLU())
        # The corner labelling is an *input*: where the previous pose puts each of the 8 corners (stride-4 maps) and that
        # pose's rotation.  A cube has 24 equivalent labellings and no continuous way to choose one from the image alone,
        # so the tracker is told which one it is carrying and only has to refine it.
        self.pm = torch.nn.Conv2d(8, width, 3, padding=1)
        self.gru = torch.nn.GRUCell(hidden, hidden)
        self.glob = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 1 + NSYM + 1))
        self.l4, self.l3, self.l2 = cbs(c4, width), cbs(c3, width), cbs(c2, width)
        self.film = torch.nn.Linear(hidden, width)                 # the recurrent state conditions the corner maps
        self.m3, self.m2 = cbs(width, width, 3), cbs(width, width, 3)
        self.maps = torch.nn.Conv2d(width, 16, 1)                  # 8 corner heat-maps + 8 relative-depth maps, stride 4
        self.hidden = hidden
        g = (torch.arange(S // 4, dtype=torch.float32) + 0.5) * 4
        self.register_buffer("gx", g.view(1, 1, 1, -1).expand(1, 1, S // 4, S // 4).reshape(1, 1, -1), persistent=False)
        self.register_buffer("gy", g.view(1, 1, -1, 1).expand(1, 1, S // 4, S // 4).reshape(1, 1, -1), persistent=False)

    def encode(self, crops, logf, r6):
        s4, s8, s16, s32 = self.body(crops)
        z = self.fc(torch.cat([self.red(s16).flatten(1), s32.mean((2, 3)), logf[:, None], r6], 1))
        return z, (s4, s8, s16)

    def readout(self, h, feats, pm):
        s4, s8, s16 = feats
        p = self.l4(s16) + self.film(h)[:, :, None, None]
        p = self.m3(self.l3(s8) + F.interpolate(p, scale_factor=2.0, mode="nearest"))
        p = self.m2(self.l2(s4) + F.interpolate(p, scale_factor=2.0, mode="nearest") + self.pm(pm))
        m = self.maps(p).float()
        prob = torch.softmax(m[:, :8].flatten(2) * 4.0, -1)                                  # (N,8,HW)
        u, v = (prob * self.gx).sum(-1), (prob * self.gy).sum(-1)
        rel = (prob * m[:, 8:].flatten(2)).sum(-1)
        g = self.glob(h).float()
        return torch.cat([torch.stack([u, v, rel], -1).flatten(1), g], 1)                    # (N, 24 + 1 + 24 + 1)

    def step(self, crops, f_v, h, pm, r6):
        """One frame for a batch of tracks.  crops (N,3,S,S) normalised, f_v (N,), h (N,hidden), pm (N,8,S/4,S/4) prior
        corner maps, r6 (N,6) first two columns of the prior rotation (virtual frame) -> head output, new h."""
        z, feats = self.encode(crops, torch.log(f_v / S), r6)
        h = self.gru(z, h)
        return self.readout(h, feats, pm), h

    def forward(self, crops, f_v):
        """(open-loop path of the earlier versions; superseded by unroll / train_cl)"""
        raise NotImplementedError("open-loop training was replaced by closed-loop training (train --closed-loop)")
        B, T = crops.shape[:2]
        z, feats = self.encode(crops.flatten(0, 1), torch.log(f_v.flatten() / S))
        z = z.view(B, T, -1); feats = [f.view(B, T, *f.shape[1:]) for f in feats]
        h = z.new_zeros(B, self.hidden)
        outs = []
        for t in range(T):
            h = self.gru(z[:, t], h)
            outs.append(self.readout(h, [f[:, t] for f in feats]))
        return torch.stack(outs, 1)


# ----------------------------------------------------------------------------- data
class SeqDataset(torch.utils.data.Dataset):
    """Each item: up to `tracks` dice from one clip, each a T-frame sequence of perspective crops + 3-D targets."""

    def __init__(self, roots, T=12, tracks=4, train=True):
        self.paths = sorted(str(p)[:-4] for r in str(roots).split(",") for p in Path(r).glob("clip_*.npz") if p.with_suffix(".mp4").exists())
        self.T, self.tracks, self.train = T, tracks, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rng = np.random.default_rng() if self.train else np.random.default_rng(idx)
        z = np.load(self.paths[idx] + ".npz")
        K, cam_R, cam_t, die_R, die_t, valid, scale, visfrac = (z[k] for k in ("K", "cam_R", "cam_t", "die_R", "die_t", "valid", "scale", "visfrac"))
        Tn, N = valid.shape
        stride = int(rng.choice([1, 1, 2])) if self.train else 1
        t0 = int(rng.integers(0, Tn - (self.T - 1) * stride)) if self.train else 0
        ts = t0 + np.arange(self.T) * stride
        frames = {}
        for g in range(int(ts[0]) // 8 * 8, int(ts[-1]) + 1, 8):          # only the GOPs this window touches
            frames.update(enumerate(decode_gop(self.paths[idx] + ".mp4", g), g))
        ok = np.nonzero(valid[ts].mean(0) >= 0.6)[0]
        if len(ok) == 0:
            return self.__getitem__(int(rng.integers(len(self))))
        dice = rng.choice(ok, size=min(self.tracks, len(ok)), replace=False)
        crops, fvs, Pg, Rvs, pres, edges = [], [], [], [], [], []
        for i in dice:
            a = EDGE0 * float(scale[i])
            Rc = np.einsum("tij,tjk->tik", cam_R[ts], die_R[ts, i]); tc = np.einsum("tij,tj->ti", cam_R[ts], die_t[ts, i]) + cam_t[ts]
            Pc = np.einsum("tij,kj->tki", Rc, DIE.verts * scale[i]) + tc[:, None]            # corners, real camera frame
            c_seq, f_seq, P_seq, R_seq = [], [], [], []
            for k, t in enumerate(ts):
                # the crop is placed from the *previous* pose plus tracker noise (first frame: detector-like noise)
                prior = tc[k - 1] if k > 0 else tc[k]
                if k > 1:   # tracker extrapolation: last position plus a random share of the last velocity
                    prior = prior + float(rng.choice([0.0, 0.5, 1.0])) * (tc[k - 1] - tc[k - 2])
                sig = (0.12, 0.10) if k > 0 else (0.25, 0.18)
                if self.train or True:
                    prior = prior + rng.normal(0, sig[0] * a, 3)
                    prior = prior * math.exp(rng.normal(0, sig[1]))
                R_vr, f_v = virtual_camera(prior, a)
                H = crop_homography(K, R_vr, f_v)
                im = cv2.warpPerspective(frames[t], H, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                if self.train and rng.random() < 0.3:
                    im = np.clip(im.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-15, 15), 0, 255)
                c_seq.append(((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)); f_seq.append(f_v)
                P_seq.append(Pc[k] @ R_vr.T / a); R_seq.append(R_vr)
            crops.append(np.stack(c_seq)); fvs.append(f_seq); Pg.append(np.stack(P_seq)); Rvs.append(np.stack(R_seq))
            pres.append(valid[ts, i]); edges.append(a)
        return dict(crops=torch.from_numpy(np.stack(crops)), f_v=torch.tensor(fvs, dtype=torch.float32), P=torch.tensor(np.stack(Pg), dtype=torch.float32),
                    R_vr=torch.tensor(np.stack(Rvs), dtype=torch.float32), present=torch.tensor(np.stack(pres), dtype=torch.float32),
                    edge=torch.tensor(edges, dtype=torch.float32))


def collate(batch):
    return {k: torch.cat([b[k] for b in batch]) for k in batch[0]}


# ----------------------------------------------------------------------------- loss
def seq_loss(out, b, w_temp=0.5):
    """out (B,T,50).  One symmetry relabelling per sequence (the labelling stays continuous along the track)."""
    B, T = out.shape[:2]
    dev = out.device
    P = torch.nan_to_num(decode_points(out[..., :NOUT], b["f_v"]), nan=0.0, posinf=1e4, neginf=-1e4)   # (B,T,8,3), virtual frames, edge units
    kp = out[..., :24].reshape(B, T, 8, 3)
    # frames whose true die is behind / grazing the virtual camera, or absurdly far outside the crop, carry no geometry loss
    ok = (b["P"][..., 2].min(-1).values > 1.0) & torch.isfinite(b["P"]).flatten(2).all(-1) & torch.isfinite(out).all(-1)   # (B,T)
    out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4)
    w = ok.float(); wn = w.sum().clamp(min=1.0)
    mm = lambda x: torch.where(ok, torch.nan_to_num(x.flatten(2).mean(-1), nan=0.0, posinf=50.0), 0.0).sum() / wn                         # masked mean of a per-element loss (B,T,...)
    sl1 = lambda a_, b_, beta: mm(F.smooth_l1_loss(a_, b_, beta=beta, reduction="none").clamp(max=50.0))
    Pg_all = torch.where(ok[:, :, None, None], b["P"], torch.as_tensor(X0, dtype=out.dtype, device=dev) + torch.tensor([0.0, 0.0, 20.0], device=dev))[:, :, PERMS.to(dev)]
    uvr_all, dlog_g = encode_targets(Pg_all, b["f_v"][:, :, None])              # (B,T,24,8,3)
    with torch.no_grad():
        s = b["s"] if "s" in b else ((kp[:, :, None, :, :2] - uvr_all[..., :2]).abs().sum(-1).mean(-1).clamp(max=4.0 * S) * w[:, :, None]).sum(1).argmin(1)     # (B,)
    if s.dim() == 1:
        s = s[:, None].expand(B, T)
    ar, at = torch.arange(B, device=dev)[:, None], torch.arange(T, device=dev)[None]
    Pg, uvr_g = Pg_all[ar, at, s], uvr_all[ar, at, s]
    Xm = torch.as_tensor(X0, dtype=P.dtype, device=dev).expand(B * T, 8, 3)
    R, t = pose3d.procrustes(P.flatten(0, 1), Xm)
    fit = torch.nan_to_num((Xm @ R.transpose(1, 2) + t[:, None]).view(B, T, 8, 3), nan=0.0, posinf=1e4, neginf=-1e4)
    l_uv = sl1(kp[..., :2] / S, uvr_g[..., :2] / S, 0.02) * 10
    l_rel = sl1(kp[..., 2], uvr_g[..., 2], 0.1)
    l_z = sl1(out[..., 24:25], dlog_g[:, :, :1], 0.05)
    l_pts = sl1(P, Pg, 0.1); l_fit = sl1(fit, Pg, 0.1)
    # temporal: acceleration of the fitted corners, in the *real* camera frame, against the true acceleration
    Rv = b["R_vr"]
    fit_c = torch.einsum("btji,btkj->btki", Rv, fit); gt_c = torch.einsum("btji,btkj->btki", Rv, Pg)
    acc = lambda x: x[:, 2:] + x[:, :-2] - 2 * x[:, 1:-1]
    w3 = w[:, 2:] * w[:, :-2] * w[:, 1:-1] * ((s[:, 2:] == s[:, 1:-1]) & (s[:, 1:-1] == s[:, :-2])).float()
    l_temp = torch.where(w3 > 0, torch.nan_to_num((acc(fit_c) - acc(gt_c)).abs().clamp(max=50.0).flatten(2).mean(-1), nan=0.0), 0.0).sum() / w3.sum().clamp(min=1.0)
    l_sym = (F.cross_entropy(out[..., 25:25 + NSYM].flatten(0, 1), s.flatten(), reduction="none").nan_to_num(nan=0.0) * w.flatten()).sum() / wn
    l_pres = F.binary_cross_entropy_with_logits(out[..., -1], b["present"])
    loss = l_uv + l_rel + l_z + l_pts + l_fit + w_temp * l_temp + 0.5 * l_sym + 0.2 * l_pres
    with torch.no_grad():
        pos_mm = ((fit.mean(2) - Pg.mean(2)).norm(dim=-1) * b["edge"][:, None] * 1000)[ok].median() if ok.any() else torch.zeros(())
        px = (kp[..., :2] - uvr_g[..., :2]).norm(dim=-1)[ok].median() if ok.any() else torch.zeros(())
    return loss, dict(uv=l_uv.item(), rel=l_rel.item(), z=l_z.item(), pts=l_pts.item(), fit=l_fit.item(), temp=l_temp.item(), sym=l_sym.item(), pos_mm=pos_mm.item(), px=px.item())


# ----------------------------------------------------------------------------- train
@torch.no_grad()
def val_loss(net, roots, n=200, T=12, bs=20, workers=8):
    """Open-loop metrics on held-out clips (same crop-noise model as training): the generalisation gap."""
    dev = next(net.parameters()).device
    ds = SeqDataset(roots, T=T, train=False); ds.paths = ds.paths[:: max(1, len(ds.paths) // n)][:n]
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=workers, collate_fn=collate)
    was = net.training; net.eval(); acc, w = {}, 0
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(b["crops"], b["f_v"])
        _, parts = seq_loss(o.float(), b)
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v * len(b["edge"])
        w += len(b["edge"])
    net.train(was)
    return {k: v / w for k, v in acc.items()}


def train(a):
    dev = torch.device("cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    net = DieNet(a.backbone).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu")["model"])
    vroots = ",".join(str(Path(d) / "val") for d in a.data.split(",") if (Path(d) / "val").exists())
    print("params (M)", sum(p.numel() for p in net.parameters()) / 1e6, flush=True)
    ds = SeqDataset(",".join(str(Path(d) / "train") for d in a.data.split(",")), T=a.T, tracks=a.tracks)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True, persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    it, t0, log = 0, time.time(), {}
    while it < a.iters:
        for b in dl:
            if it >= a.iters:
                break
            lr = a.lr * (min(1.0, (it + 1) / 500) if it < 500 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (it - 500) / (a.iters - 500))))
            for g in opt.param_groups:
                g["lr"] = lr
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(b["crops"], b["f_v"])
            loss, parts = seq_loss(o.float(), b)
            if not torch.isfinite(loss):
                print('non-finite loss, batch skipped', flush=True); opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            it += 1
            for k, v in parts.items():
                log[k] = 0.98 * log.get(k, v) + 0.02 * v
            if it % 100 == 0:
                print(f"it {it} {it / (time.time() - t0):.2f} it/s lr {lr:.2e} " + " ".join(f"{k}={v:.3f}" for k, v in log.items()), flush=True)
            if it % 2000 == 0 or it == a.iters:
                torch.save(dict(model=net.state_dict(), backbone=a.backbone, it=it), out / "last.pt")
                print(f"VAL it {it} " + " ".join(f"{k}={v:.3f}" for k, v in val_loss(net, vroots, T=a.T).items()), flush=True)
    print("TRAINING DONE", flush=True)


# ----------------------------------------------------------------------------- closed-loop training (crops cut on the GPU)
class ClipSeqDataset(torch.utils.data.Dataset):
    """T consecutive full frames of one clip plus the camera-frame corner tracks of up to `tracks` dice.  The crops are
    cut on the GPU during training, from wherever the tracker itself believes each die is (see train_cl)."""
    HW = (480, 640)

    def __init__(self, roots, T=12, tracks=8, train=True):
        self.paths = sorted(str(p)[:-4] for r in str(roots).split(",") for p in Path(r).glob("clip_*.npz") if p.with_suffix(".mp4").exists())
        self.T, self.tracks, self.train = T, tracks, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        rng = np.random.default_rng() if self.train else np.random.default_rng(idx)
        z = np.load(self.paths[idx] + ".npz")
        K, cam_R, cam_t, die_R, die_t, valid, scale = (z[k] for k in ("K", "cam_R", "cam_t", "die_R", "die_t", "valid", "scale"))
        Tn, N = valid.shape
        stride = int(rng.choice([1, 1, 2])) if self.train else 1
        t0 = int(rng.integers(0, Tn - (self.T - 1) * stride)) if self.train else 0
        ts = t0 + np.arange(self.T) * stride
        ok = np.nonzero(valid[ts].mean(0) >= 0.6)[0]
        if len(ok) == 0:
            return self.__getitem__(int(rng.integers(len(self))))
        dice = rng.choice(ok, size=min(self.tracks, len(ok)), replace=False)
        fr = {}
        for g in range(int(ts[0]) // 8 * 8, int(ts[-1]) + 1, 8):
            fr.update(enumerate(decode_gop(self.paths[idx] + ".mp4", g), g))
        canvas = np.zeros((self.T, *self.HW, 3), np.uint8)
        for k, t in enumerate(ts):
            im = fr[int(t)]; canvas[k, :im.shape[0], :im.shape[1]] = im[:self.HW[0], :self.HW[1]]
        Rc = np.einsum("tij,tnjk->ntik", cam_R[ts], die_R[ts][:, dice]); tc = np.einsum("tij,tnj->nti", cam_R[ts], die_t[ts][:, dice]) + cam_t[ts][None]
        Pc = np.einsum("ntij,nkj->ntki", Rc, DIE.verts[None] * scale[dice][:, None, None]) + tc[:, :, None]
        return dict(frames=torch.from_numpy(canvas)[None], K=torch.tensor(K, dtype=torch.float32)[None], Pc=torch.tensor(Pc, dtype=torch.float32),
                    present=torch.tensor(valid[ts][:, dice].T.copy(), dtype=torch.float32), edge=torch.tensor(EDGE0 * scale[dice], dtype=torch.float32),
                    clip=torch.zeros(len(dice), dtype=torch.long))


def collate_cl(batch):
    out = {k: torch.cat([b[k] for b in batch]) for k in batch[0]}
    out["clip"] = torch.cat([torch.full_like(b["clip"], i) for i, b in enumerate(batch)])
    return out


def virtual_camera_t(center, edge):
    """Batched torch version of virtual_camera: center (n,3), edge (n,) -> R_vr (n,3,3), f_v (n,)."""
    d = center.norm(dim=-1); z = center / d[:, None]
    v = torch.stack([-z[:, 1], z[:, 0], torch.zeros_like(d)], -1)
    vx = torch.zeros(len(d), 3, 3, device=center.device)
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 0], vx[:, 1, 2], vx[:, 2, 0], vx[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    Rm = torch.eye(3, device=center.device) + vx + vx @ vx / (1 + z[:, 2]).clamp(min=1e-3)[:, None, None]
    return Rm.transpose(1, 2), FILL * S * d / (math.sqrt(3.0) * edge)


def gpu_crops(frames, K, R_vr, f_v):
    """frames (n,3,H,W) float 0..255, K (n,3,3) -> perspective crops (n,3,S,S) as cv2.warpPerspective(crop_homography) would give."""
    n, _, H, W = frames.shape
    g = torch.arange(S, dtype=torch.float32, device=frames.device)
    jj, ii = g.view(1, 1, S).expand(n, S, S), g.view(1, S, 1).expand(n, S, S)
    f = f_v.view(n, 1, 1)
    ray = torch.stack([(jj - S / 2) / f, (ii - S / 2) / f, torch.ones_like(jj)], -1)          # virtual camera rays
    q = torch.einsum("nij,nhwj->nhwi", K @ R_vr.transpose(1, 2), ray)
    x, y = q[..., 0] / q[..., 2].clamp(min=1e-6), q[..., 1] / q[..., 2].clamp(min=1e-6)
    grid = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], -1)
    return F.grid_sample(frames, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def prior_maps(R_pv, f_v):
    """Where a die with rotation R_pv (n,3,3, virtual frame), centred in the crop at its nominal depth, puts its 8 corners:
    stride-4 Gaussian maps (n,8,S/4,S/4) and the 6-D rotation code."""
    n = len(f_v)
    zc = (f_v / S) * (math.sqrt(3.0) / FILL)
    P = torch.as_tensor(X0, dtype=torch.float32, device=f_v.device) @ R_pv.transpose(1, 2)
    z = P[..., 2] + zc[:, None]
    u, v = P[..., 0] / z * f_v[:, None] + S / 2, P[..., 1] / z * f_v[:, None] + S / 2            # (n,8)
    g = (torch.arange(S // 4, dtype=torch.float32, device=f_v.device) + 0.5) * 4
    d2 = (g.view(1, 1, 1, -1) - u[:, :, None, None]) ** 2 + (g.view(1, 1, -1, 1) - v[:, :, None, None]) ** 2
    return torch.exp(-d2 / (2 * 4.0 ** 2)), R_pv[:, :, :2].flatten(1)


def rot_noise(R, deg):
    """Right-multiply each rotation by a random rotation of N(0, deg) degrees (deg: float or (n,) tensor)."""
    n = len(R)
    ax = F.normalize(torch.randn(n, 3, device=R.device), dim=-1)
    ang = torch.randn(n, device=R.device) * deg * (math.pi / 180)
    K = torch.zeros(n, 3, 3, device=R.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]
    dR = torch.eye(3, device=R.device) + torch.sin(ang)[:, None, None] * K + (1 - torch.cos(ang))[:, None, None] * (K @ K)
    return R @ dR


def unroll(net, b, p_self=0.75, train=True):
    """Run the tracker through a batch of clips.  Each crop is placed from the tracker's own previous estimate (with
    probability p_self per track; otherwise from the previous true position plus noise, as a detector hand-off would).
    A track whose crop no longer contains its die is re-initialised, and that frame is labelled 'not present'."""
    dev = b["Pc"].device
    Pc, edge, clip = b["Pc"], b["edge"], b["clip"]
    n, T = Pc.shape[:2]
    tc = Pc.mean(2)                                                                            # (n,T,3) true centres
    mean, std = torch.as_tensor(MEAN, device=dev).view(1, 3, 1, 1), torch.as_tensor(STD, device=dev).view(1, 3, 1, 1)
    noisy = lambda c, s3, sz: (c + torch.randn_like(c) * s3 * edge[:, None]) * torch.exp(torch.randn(n, 1, device=dev) * sz)
    self_mode = torch.rand(n, device=dev) < p_self
    gain, bias = (1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.5, (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 30) if train else (1.0, 0.0)
    h = torch.zeros(n, net.hidden, device=dev)
    prior = noisy(tc[:, 0], 0.25, 0.18); last = None
    # the labelling this track carries: a random one of the 24 for the whole sequence, handed over (like a detector
    # hand-off) as a noisy initial rotation; afterwards the tracker's own previous rotation is the prior
    Xn = torch.as_tensor(X0, dtype=torch.float32, device=dev)
    Rg, _ = pose3d.procrustes(((Pc - tc[:, :, None]) / edge[:, None, None, None]).flatten(0, 1), Xn.expand(n * T, 8, 3), iters=20)
    Sy = torch.as_tensor(DIE.sym_rots, dtype=torch.float32, device=dev)
    Rall = Rg.view(n, T, 1, 3, 3) @ Sy                                                         # (n,T,24,3,3) the true rotation in every labelling
    an = torch.arange(n, device=dev)
    rand_lab = lambda t_: Rall[an, t_, torch.randint(0, NSYM, (n,), device=dev)]
    init_deg = lambda: torch.where(torch.rand(n, device=dev) < 0.15, 25.0, 8.0)
    prior_R = rot_noise(rand_lab(0), init_deg())
    outs, fvs, Rvs, Ps, pres, labs = [], [], [], [], [], []
    for t in range(T):
        # the labelling asked of the network on this frame: the one in which the true pose is nearest the prior it is given
        s_t = torch.einsum("nij,nsij->ns", torch.nan_to_num(prior_R), Rall[:, t]).argmax(1); labs.append(s_t)
        R_vr, f_v = virtual_camera_t(prior, edge)
        fr = b["frames"][:, t].permute(0, 3, 1, 2).float()[clip]
        crops = ((gpu_crops(fr, b["K"][clip], R_vr, f_v) * gain + bias).clamp(0, 255) - mean) / std
        pm, r6 = prior_maps(R_vr @ prior_R, f_v)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o, h = net.step(crops, f_v, h, pm, r6)
        o, h = o.float(), h.float()
        Pv = torch.einsum("nij,nkj->nki", R_vr, Pc[:, t]) / edge[:, None, None]               # true corners, virtual frame, edge units
        cv = Pv.mean(1)
        inside = (cv[:, :2].norm(dim=-1) / cv[:, 2] * f_v < 0.42 * S) & ((cv[:, 2] * edge / prior.norm(dim=-1)).log().abs() < 0.45)
        outs.append(o); fvs.append(f_v); Rvs.append(R_vr); Ps.append(Pv); pres.append(b["present"][:, t] * inside)
        if t + 1 == T:
            break
        with torch.no_grad():
            Rf, tf = pose3d.procrustes(decode_points(o[:, :NOUT], f_v), torch.as_tensor(X0, dtype=torch.float32, device=dev).expand(n, 8, 3))
            tr = torch.einsum("nji,nj->ni", R_vr, tf) * edge[:, None]                          # estimated centre, real camera frame
            own = tr + 0.5 * (tr - last) if last is not None else tr
            vel = (tc[:, t] - tc[:, t - 1]) * torch.randint(0, 3, (n, 1), device=dev) * 0.5 if t > 0 else 0.0
            handoff = noisy(tc[:, t] + vel, 0.12, 0.10)
            nxt = tc[:, t + 1]
            lat = torch.linalg.cross(own, nxt).norm(dim=-1) / own.norm(dim=-1).clamp(min=1e-6)
            lost = ~torch.isfinite(own).all(-1) | (own[:, 2] < 0.02) | (lat > 1.0 * edge) | ((own.norm(dim=-1) / nxt.norm(dim=-1)).log().abs() > 0.35)
            reinit = self_mode & lost
            prior = torch.where((self_mode & ~lost)[:, None], torch.nan_to_num(own), handoff)
            prior = torch.where(reinit[:, None], noisy(nxt, 0.25, 0.18), prior)
            own_R = torch.nan_to_num(R_vr.transpose(1, 2) @ Rf)
            prior_R = torch.where((self_mode & ~lost)[:, None, None], own_R, rot_noise(Rall[an, t, s_t], 3.0))
            prior_R = torch.where(reinit[:, None, None], rot_noise(rand_lab(t + 1), init_deg()), prior_R)
            h = h * (~reinit)[:, None]
            last = torch.where(reinit[:, None], prior, tr)
    st = lambda x: torch.stack(x, 1)
    return st(outs), dict(f_v=st(fvs), R_vr=st(Rvs), P=st(Ps), present=st(pres), edge=edge, s=st(labs))


def train_cl(a):
    dev = torch.device("cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    net = DieNet(a.backbone).to(dev)
    if a.init:
        sd, old = net.state_dict(), torch.load(a.init, map_location="cpu")["model"]
        for k, v in old.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k] = v
            elif k in sd and sd[k].dim() == 2 and sd[k].shape[0] == v.shape[0]:      # a layer that gained input columns
                sd[k] = sd[k].clone() * 0.1; sd[k][:, :v.shape[1]] = v
        net.load_state_dict(sd)
    vroots = ",".join(str(Path(d) / "val") for d in a.data.split(",") if (Path(d) / "val").exists())
    ds = ClipSeqDataset(",".join(str(Path(d) / "train") for d in a.data.split(",")), T=a.T, tracks=a.tracks)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate_cl, drop_last=True, persistent_workers=True, prefetch_factor=2)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    it, t0, log = 0, time.time(), {}
    while it < a.iters:
        for b in dl:
            if it >= a.iters:
                break
            lr = a.lr * (min(1.0, (it + 1) / 500) if it < 500 else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (it - 500) / (a.iters - 500))))
            for g in opt.param_groups:
                g["lr"] = lr
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            o, tg = unroll(net, b, p_self=a.p_self)
            loss, parts = seq_loss(o, tg)
            if not torch.isfinite(loss):
                print("non-finite loss, batch skipped", flush=True); opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True); loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
                print("non-finite gradient, batch skipped", flush=True); opt.zero_grad(set_to_none=True); continue
            opt.step()
            it += 1
            parts["held"] = tg["present"].mean().item() / max(b["present"].mean().item(), 1e-6)
            for k, v in parts.items():
                log[k] = 0.98 * log.get(k, v) + 0.02 * v
            if it % 100 == 0:
                print(f"it {it} {it / (time.time() - t0):.2f} it/s lr {lr:.2e} " + " ".join(f"{k}={v:.3f}" for k, v in log.items()), flush=True)
            if it % 2000 == 0 or it == a.iters:
                torch.save(dict(model=net.state_dict(), backbone=a.backbone, it=it), out / "last.pt")
                print(f"VAL it {it} " + " ".join(f"{k}={v:.3f}" for k, v in val_cl(net, vroots, T=a.T).items()), flush=True)
    print("TRAINING DONE", flush=True)


@torch.no_grad()
def val_cl(net, roots, n=200, T=12, bs=16, workers=8):
    """Fully self-fed tracking on held-out clips (no hand-offs other than re-initialising lost tracks)."""
    dev = next(net.parameters()).device
    ds = ClipSeqDataset(roots, T=T, train=False); ds.paths = ds.paths[:: max(1, len(ds.paths) // n)][:n]
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=workers, collate_fn=collate_cl)
    was = net.training; net.eval(); acc, w = {}, 0
    torch.manual_seed(0)
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        o, tg = unroll(net, b, p_self=1.0, train=False)
        _, parts = seq_loss(o, tg)
        parts["held"] = tg["present"].mean().item() / max(b["present"].mean().item(), 1e-6)
        m = len(b["edge"])
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + v * m
        w += m
    net.train(was)
    return {k: v / w for k, v in acc.items()}


# ----------------------------------------------------------------------------- closed-loop evaluation
def rot_err_sym(R_est, R_gt):
    tr = np.einsum("ij,sjk,ik->s", R_gt, DIE.sym_rots, R_est)
    return float(np.degrees(np.arccos(np.clip((tr.max() - 1) / 2, -1, 1))))


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


@torch.no_grad()
def evaluate(a):
    """Track every die through each validation clip in closed loop (each crop is placed from the tracker's own previous
    estimate; the first one from a noisy detector-like guess) and compare with per-frame detection + weighted PnP."""
    dev = torch.device("cuda")
    ck = torch.load(a.ckpt, map_location="cpu")
    net = DieNet(ck["backbone"], pretrained=False); net.load_state_dict(ck["model"]); net.to(dev).eval()
    det = None
    if a.detector:
        import onnxruntime as ort
        from dicetracker import pnp
        from dicetracker.eval_pose import preprocess
        det = ort.InferenceSession(a.detector, providers=["CPUExecutionProvider"]); dres = det.get_inputs()[0].shape[-1]
    paths = sorted(str(p)[:-4] for r in a.data.split(",") for p in Path(r).glob("clip_*.npz") if p.with_suffix(".mp4").exists())[:a.max_clips]
    rng = np.random.default_rng(0)
    rows = {"track": [], "pnp": []}
    Xn = torch.as_tensor(X0, dtype=torch.float32, device=dev)
    for path in paths:
        z = np.load(path + ".npz")
        K, cam_R, cam_t, die_R, die_t, valid, scale = (z[k] for k in ("K", "cam_R", "cam_t", "die_R", "die_t", "valid", "scale"))
        Tn, N = valid.shape
        frames = []
        for g in range(0, Tn, 8):
            frames += decode_gop(path + ".mp4", g)
        Rc = np.einsum("tij,tnjk->tnik", cam_R, die_R); tc = np.einsum("tij,tnj->tni", cam_R, die_t) + cam_t[:, None]
        moving = np.zeros((Tn, N), bool)
        moving[1:-1] = np.linalg.norm(die_t[2:] - die_t[:-2], axis=-1) > 3e-4; moving[0], moving[-1] = moving[1], moving[-2]
        edge = EDGE0 * scale
        prior = [None] * N; last = [None] * N; h = torch.zeros(N, net.hidden, device=dev); priorR = [None] * N
        est = {"track": np.full((Tn, N, 8, 3), np.nan), "pnp": np.full((Tn, N, 8, 3), np.nan)}
        lab = np.full((Tn, N), -1); rerr = np.full((Tn, N), np.nan)       # which of the 24 labellings the tracker is using, and its rotation error
        for t in range(Tn):
            # ---- tracker
            act = []
            for i in range(N):
                if prior[i] is None and valid[t, i]:      # (re)start: detector-like initial guess
                    prior[i] = (tc[t, i] + rng.normal(0, 0.25 * edge[i], 3)) * math.exp(rng.normal(0, 0.18)); h[i] = 0
                    # hand-off rotation: the truth in a random labelling, with detector-like error (a.init_deg degrees)
                    priorR[i] = rot_noise(torch.tensor(Rc[t, i] @ DIE.sym_rots[int(rng.integers(NSYM))], dtype=torch.float32)[None], a.init_deg)[0].numpy()
                if prior[i] is not None:
                    act.append(i)
            if act:
                cr, fv, Rv = [], [], []
                for i in act:
                    R_vr, f_v = virtual_camera(prior[i], edge[i])
                    im = cv2.warpPerspective(frames[t], crop_homography(K, R_vr, f_v), (S, S), flags=cv2.INTER_LINEAR)
                    cr.append(((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)); fv.append(f_v); Rv.append(R_vr)
                fvt = torch.tensor(fv, dtype=torch.float32, device=dev)
                pm, r6 = prior_maps(torch.tensor(np.stack([Rv[j] @ priorR[i] for j, i in enumerate(act)]), dtype=torch.float32, device=dev), fvt)
                o, hn = net.step(torch.from_numpy(np.stack(cr)).to(dev), fvt, h[act], pm, r6)
                h[act] = hn
                P = decode_points(o[:, :NOUT].float(), fvt)
                R, tt = pose3d.procrustes(P, Xn.expand(len(act), 8, 3))
                R, tt, sym, pres = R.cpu().numpy(), tt.cpu().numpy(), o[:, 25:25 + NSYM].float().softmax(-1).cpu().numpy(), torch.sigmoid(o[:, -1].float()).cpu().numpy()
                kp2 = o[:, :24].float().reshape(-1, 8, 3)[..., :2].cpu().numpy()
                for j, i in enumerate(act):
                    if a.refine:   # rigid refinement: keep the network's 3-D fit as the start, then minimise 2-D reprojection of the rigid cube
                        from dicetracker import pnp as _pnp
                        Rf, tf, _, _ = _pnp._lm(R[j][None].astype(np.float64), (tt[j] * edge[i])[None].astype(np.float64), DIE.verts * scale[i], kp2[j].astype(np.float64),
                                                np.tile(np.eye(2) / 1.5, (8, 1, 1)), (fv[j], fv[j], S / 2, S / 2), 8)
                        R[j] = Rf[0]; tt[j] = tf[0] / edge[i]
                    Rr = Rv[j].T @ R[j]; tr = Rv[j].T @ tt[j] * edge[i]
                    priorR[i] = Rr
                    prior[i] = tr + 0.5 * (tr - last[i]) if last[i] is not None else tr      # damped constant-velocity prior
                    last[i] = tr
                    if pres[j] < 0.3:
                        prior[i] = None; last[i] = None             # lost: the detector re-initialises it when it is visible again
                        continue
                    if valid[t, i]:
                        k = int(sym[j].argmax()); Rt = Rr @ DIE.sym_rots[k].T
                        top = {}
                        for kk in range(NSYM):
                            v = DIE.top_value(cam_R[t].T @ Rr @ DIE.sym_rots[kk].T); top[v] = top.get(v, 0) + sym[j, kk]
                        rows["track"].append((float(np.linalg.norm(tr - tc[t, i]) * 1000), rot_err_sym(Rr, Rc[t, i]), rot_err(Rt, Rc[t, i]),
                                              float(max(top, key=top.get) == DIE.top_value(die_R[t, i])), bool(moving[t, i]), float(abs(tr[2] - tc[t, i][2]) * 1000),
                                              float(min([np.linalg.norm(tr - tc[t, j]) for j in range(N) if j != i and valid[t, j]] + [9.0]) * 1000), float(pres[j]), float(z["visfrac"][t, i])))
                        est["track"][t, i] = (DIE.verts * scale[i]) @ Rr.T + tr
                        lab[t, i] = int(np.einsum("ij,sjk,ik->s", Rc[t, i], DIE.sym_rots, Rr).argmax()); rerr[t, i] = rows["track"][-1][1]
            # ---- baseline: detector + weighted PnP on this frame
            if det is not None:
                H_, W_ = frames[t].shape[:2]
                d_, l_, k_, s_ = det.run(None, {"input": preprocess(frames[t], dres)})
                dets = pnp.decode(l_[0], d_[0], k_[0], s_[0], W_, H_, 0.4)
                used = set()
                for i in np.nonzero(valid[t])[0]:
                    b = z["box"][t, i]; c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); sz = max(b[2] - b[0], b[3] - b[1])
                    dd = [np.linalg.norm(d["box"][:2] - c) if j not in used else 1e9 for j, d in enumerate(dets)]
                    if not dd or min(dd) > 0.5 * sz:
                        continue
                    j = int(np.argmin(dd)); used.add(j); d = dets[j]
                    r = pnp.solve_pnp("d6", d["xy"], d["A"], K, d["box"], scale=float(scale[i]))
                    Rt, k, pk, tops = pnp.resolve_identity("d6", r["R"], d["sym_p"], cam_R[t].T)
                    rows["pnp"].append((float(np.linalg.norm(r["t"] - tc[t, i]) * 1000), rot_err_sym(r["R"], Rc[t, i]), rot_err(Rt, Rc[t, i]),
                                        float(max(tops, key=tops.get) == DIE.top_value(die_R[t, i])), bool(moving[t, i]), float(abs(r["t"][2] - tc[t, i][2]) * 1000)))
                    # corners in a symmetry-independent form for the jitter metric: use the geometric pose only
                    est["pnp"][t, i] = (DIE.verts * scale[i]) @ r["R"].T + r["t"]
        both = (lab[1:] >= 0) & (lab[:-1] >= 0); sw = both & (lab[1:] != lab[:-1])
        near = np.zeros((Tn, N), bool)
        for dt in range(-2, 4):
            a0, a1 = max(0, 1 + dt), min(Tn, Tn + dt)
            near[a0:a1] |= sw[a0 - 1 - dt + 0:a1 - 1 - dt + 0] if dt >= 0 else sw[a0 - 1 - dt:a1 - 1 - dt]
        rows.setdefault("sw", []).append((int(sw.sum()), int(both.sum()), rerr[near & (lab >= 0)].tolist(), rerr[~near & (lab >= 0)].tolist(), (sw & moving[1:]).sum(), (both & moving[1:]).sum()))
        # jitter: acceleration error of the die centre (symmetry-free), mm per frame^2
        gt_c = tc
        for name in est:
            c = est[name].mean(2)
            acc = c[2:] + c[:-2] - 2 * c[1:-1]; acc_g = gt_c[2:] + gt_c[:-2] - 2 * gt_c[1:-1]
            e = np.linalg.norm(acc - acc_g, axis=-1) * 1000
            rows.setdefault(name + "_jit", []).extend(zip(e[np.isfinite(e)].tolist(), moving[1:-1][np.isfinite(e)].tolist()))
    res = {}
    if rows["track"]:
        R = np.array(rows["track"], float); bad = R[:, 0] > 15
        print(f"tracker rows off by >15 mm: {bad.mean():.3f}; of those sitting on another die (<8 mm): {(R[bad, 6] < 8).mean():.3f}; "
              f"median presence bad/good {np.median(R[bad, 7]):.2f}/{np.median(R[~bad, 7]):.2f}; median visible fraction bad/good {np.median(R[bad, 8]):.2f}/{np.median(R[~bad, 8]):.2f}; "
              f"depth share of bad error {np.median(R[bad, 5] / R[bad, 0]):.2f}")
        R = R[:, :6]; rows["track"] = R.tolist()
    if rows.get("sw"):
        nsw = sum(r[0] for r in rows["sw"]); nb = sum(r[1] for r in rows["sw"]); a_ = np.array(sum((r[2] for r in rows["sw"]), [])); b_ = np.array(sum((r[3] for r in rows["sw"]), []))
        msw = sum(r[4] for r in rows["sw"]); mb = sum(r[5] for r in rows["sw"])
        print(f"labelling switches: {nsw} in {nb} frame pairs ({nsw / max(nb, 1):.4f} per frame; moving {msw / max(mb, 1):.4f}, at rest {(nsw - msw) / max(nb - mb, 1):.4f}); "
              f"frames within 2 of a switch: {len(a_) / max(len(a_) + len(b_), 1):.3f} of all, rot err median {np.median(a_):.1f} deg, >10 deg {np.mean(a_ > 10):.2f}; elsewhere median {np.median(b_):.1f} deg, >10 deg {np.mean(b_ > 10):.2f}; "
              f"share of all >10 deg frames that are near a switch: {(a_ > 10).sum() / max((a_ > 10).sum() + (b_ > 10).sum(), 1):.2f}")
    for name in ("track", "pnp"):
        if not rows[name]:
            continue
        R = np.array(rows[name], float); J = np.array(rows[name + "_jit"], float)
        for sub, m, mj in (("all", np.ones(len(R), bool), np.ones(len(J), bool)), ("at rest", R[:, 4] == 0, J[:, 1] == 0), ("moving", R[:, 4] == 1, J[:, 1] == 1)):
            res[f"{name} | {sub}"] = dict(n=int(m.sum()), pos_mm_med=np.median(R[m, 0]), pos_mm_mean=R[m, 0].mean(), pos_mm_p90=np.percentile(R[m, 0], 90), depth_mm_med=np.median(R[m, 5]),
                                          rotsym_med=np.median(R[m, 1]), rotsym_lt5=(R[m, 1] < 5).mean(), rot_lt10=(R[m, 2] < 10).mean(), top_acc=R[m, 3].mean(),
                                          jitter_mm_med=np.median(J[mj, 0]), jitter_mm_mean=J[mj, 0].mean())
    cols = ["n", "pos_mm_med", "pos_mm_mean", "pos_mm_p90", "depth_mm_med", "rotsym_med", "rotsym_lt5", "rot_lt10", "top_acc", "jitter_mm_med", "jitter_mm_mean"]
    print(f"{'method | subset':18}" + " ".join(f"{c:>13}" for c in cols))
    for k, r in res.items():
        print(f"{k:18}" + " ".join(f"{r[c]:>13.3f}" if c != "n" else f"{r[c]:>13d}" for c in cols))
    if a.out:
        Path(a.out).write_text(json.dumps({k: {c: float(v) for c, v in r.items()} for k, r in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--out", required=True); t.add_argument("--iters", type=int, default=16000)
    t.add_argument("--bs", type=int, default=20, help="clips per batch (up to 4 dice x T frames each)"); t.add_argument("--T", type=int, default=12)
    t.add_argument("--lr", type=float, default=8e-4); t.add_argument("--workers", type=int, default=10); t.add_argument("--backbone", default="mobilenetv4_conv_small")
    t.add_argument("--tracks", type=int, default=4); t.add_argument("--closed-loop", action="store_true"); t.add_argument("--p-self", type=float, default=0.75); t.add_argument("--init", default=None)
    v = sub.add_parser("val"); v.add_argument("--ckpt", required=True); v.add_argument("--data", required=True); v.add_argument("--n", type=int, default=200)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", required=True); e.add_argument("--data", required=True); e.add_argument("--detector", default=None, help="detector ONNX for the per-frame PnP baseline")
    e.add_argument("--refine", action="store_true", help="refine the closed-form 3-D fit by rigid 2-D reprojection (LM)")
    e.add_argument("--init-deg", dest="init_deg", type=float, default=8.0); e.add_argument("--max-clips", type=int, default=120); e.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "train":
        (train_cl if a.closed_loop else train)(a)
    elif a.cmd == "val":
        ck = torch.load(a.ckpt, map_location="cpu"); net = DieNet(ck["backbone"], pretrained=False); net.load_state_dict(ck["model"]); net.cuda()
        print(" ".join(f"{k}={v:.3f}" for k, v in val_loss(net, a.data, n=a.n).items()))
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
