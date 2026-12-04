"""Training-side ingestion of the mp4 + sidecar clip dataset.

One dataset item = one GOP (8 frames, starts at a keyframe so decoding needs no seeking back)
of one clip, from which ``frames_per_item`` frames are returned.  Labels are read from the
sidecar, transformed through the crop/resize augmentation and returned in RF-DETR target format
(labels, boxes cxcywh normalised, keypoints [N,20,3] normalised xy + visibility).
"""
from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np
import torch

from dicetracker.dice_geom import KMAX, NUM_KEYPOINTS, DICE_TYPES

GOP = 8
NK = np.array([NUM_KEYPOINTS[k] for k in DICE_TYPES])


def decode_gop(path: str, start: int, count: int = GOP) -> list[np.ndarray]:
    with av.open(path) as c:
        st = c.streams.video[0]
        st.thread_type = "NONE"
        if start > 0:
            tb = st.time_base
            c.seek(int(start / st.average_rate / tb), stream=st, backward=True, any_frame=False)
        out = []
        for fr in c.decode(st):
            idx = int(round(float(fr.pts * st.time_base) * float(st.average_rate)))
            if idx < start:
                continue
            out.append(fr.to_ndarray(format="rgb24"))
            if len(out) >= count:
                break
    return out


class Sidecar:
    """Lazy per-clip label arrays."""

    def __init__(self, path):
        z = np.load(path)
        self.K = z["K"]; self.kp = z["kp"]; self.vis = z["kp_vis"]; self.box = z["box"]; self.valid = z["valid"]
        self.kind = z["kind"]; self.scale = z["scale"]; self.cam_R = z["cam_R"]; self.cam_t = z["cam_t"]
        self.die_R = z["die_R"]; self.die_t = z["die_t"]; self.visfrac = z["visfrac"]
        self.T = len(self.kp)


KINDS = ["d6"]                      # classes the model is trained on (index = label)
KOUT = max(NUM_KEYPOINTS[k] for k in KINDS)


def make_targets(sc: Sidecar, t: int, crop, out_res: int, W: int, H: int, min_keep=0.35):
    """crop = (x0, y0, w, h) in source pixels -> squashed to out_res x out_res."""
    x0, y0, cw, ch = crop
    labels, boxes, kps, idxs, rws, tcs, rcs = [], [], [], [], [], [], []
    for i in np.nonzero(sc.valid[t])[0]:
        b = sc.box[t, i]
        bx0, by0, bx1, by1 = max(b[0], x0), max(b[1], y0), min(b[2], x0 + cw), min(b[3], y0 + ch)
        area = (b[2] - b[0]) * (b[3] - b[1])
        if bx1 - bx0 < 3 or by1 - by0 < 3 or (bx1 - bx0) * (by1 - by0) < min_keep * area:
            continue
        if DICE_TYPES[sc.kind[i]] not in KINDS:
            continue
        k = NK[sc.kind[i]]
        kp = np.zeros((KOUT, 3), np.float32)
        kp[:k, 0] = (sc.kp[t, i, :k, 0] - x0) / cw
        kp[:k, 1] = (sc.kp[t, i, :k, 1] - y0) / ch
        inside = (kp[:k, 0] >= 0) & (kp[:k, 0] <= 1) & (kp[:k, 1] >= 0) & (kp[:k, 1] <= 1)
        # every real corner is supervised (v>=1) even when hidden or just outside the frame: PnP wants them all
        kp[:k, 2] = np.where((sc.vis[t, i, :k] == 2) & inside, 2, 1)
        labels.append(KINDS.index(DICE_TYPES[sc.kind[i]])); kps.append(kp); idxs.append(int(i)); rws.append(sc.die_R[t, i])
        tcs.append(sc.cam_R[t] @ sc.die_t[t, i] + sc.cam_t[t]); rcs.append(sc.cam_R[t] @ sc.die_R[t, i])
        boxes.append([(bx0 + bx1) / 2 / cw - x0 / cw, (by0 + by1) / 2 / ch - y0 / ch, (bx1 - bx0) / cw, (by1 - by0) / ch])
    return dict(labels=torch.tensor(labels, dtype=torch.long), boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                keypoints=torch.tensor(np.array(kps), dtype=torch.float32).reshape(-1, KOUT, 3), die_index=torch.tensor(idxs, dtype=torch.long),
                die_Rw=torch.tensor(np.array(rws), dtype=torch.float32).reshape(-1, 3, 3),
                die_tc=torch.tensor(np.array(tcs), dtype=torch.float32).reshape(-1, 3), die_Rc=torch.tensor(np.array(rcs), dtype=torch.float32).reshape(-1, 3, 3),
                die_scale=torch.tensor(sc.scale[idxs], dtype=torch.float32), K=torch.tensor(sc.K, dtype=torch.float32))


class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, root, res=384, train=True, frames_per_item=2, val_stride=6):
        roots = [Path(r) for r in str(root).split(",")]        # several datasets: "dirA,dirB"
        self.root = roots[0]
        self.paths = sorted(str(p)[:-4] for r in roots for p in r.glob("clip_*.npz") if p.with_suffix(".mp4").exists())
        self.clips = [Path(p).name for p in self.paths]
        self.res, self.train, self.fpi = res, train, frames_per_item
        self.T = 48
        if train:
            self.items = [(c, g) for c in range(len(self.clips)) for g in range(0, self.T, GOP)]
        else:
            self.items = [(c, g) for c in range(len(self.clips)) for g in range(0, self.T, GOP)]
        self.val_stride = val_stride
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def sidecar(self, ci) -> Sidecar:
        return Sidecar(self.paths[ci] + ".npz")

    def __getitem__(self, idx):
        ci, g = self.items[idx]
        sc = self.sidecar(ci)
        frames = decode_gop(self.paths[ci] + ".mp4", g)
        n = len(frames)
        rng = np.random.default_rng() if self.train else np.random.default_rng(idx)
        picks = rng.choice(n, size=min(self.fpi, n), replace=False) if self.train else [0]
        imgs, tgts = [], []
        for p in picks:
            im = frames[p]
            H, W = im.shape[:2]
            if self.train and rng.random() < 0.7:
                s = rng.uniform(0.55, 1.0)
                ar = np.exp(rng.uniform(-0.25, 0.25))
                cw, ch = min(W, s * W * ar), min(H, s * H / ar)
                x0, y0 = rng.uniform(0, W - cw), rng.uniform(0, H - ch)
                x0, y0, cw, ch = int(x0), int(y0), max(32, int(cw)), max(32, int(ch))
            else:
                x0, y0, cw, ch = 0, 0, W, H
            crop = im[y0:y0 + ch, x0:x0 + cw]
            interp = cv2.INTER_AREA if cw > self.res else cv2.INTER_LINEAR
            if self.train and rng.random() < 0.3:
                interp = int(rng.choice([cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
            out = cv2.resize(crop, (self.res, self.res), interpolation=interp)
            if self.train:
                if rng.random() < 0.5:  # photometric jitter on top of the renderer's own randomisation
                    out = np.clip(out.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
                if rng.random() < 0.1:
                    out = np.repeat(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)
            tg = make_targets(sc, g + int(p), (x0, y0, cw, ch), self.res, W, H)
            tg["meta"] = (ci, g + int(p), x0, y0, cw, ch, W, H)
            imgs.append(torch.from_numpy(out).permute(2, 0, 1).contiguous())
            tgts.append(tg)
        return imgs, tgts


def collate(batch):
    imgs = [i for b in batch for i in b[0]]
    tgts = [t for b in batch for t in b[1]]
    return torch.stack(imgs), tgts
