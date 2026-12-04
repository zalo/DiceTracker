"""Fast dense dice detector: a conv backbone with a per-cell corner head, no transformer decoder.

On a phone GPU (WebGPU) the RF-DETR decoder + heads cost 6.5-8 ms whatever the backbone (many small ops, each a
dispatch); a conv backbone costs 3-6 ms.  This model keeps the same outputs (box, 8 corners with a per-corner 2x2
precision, visibility, 24-way symmetry reading) but predicts them densely on a stride-8 grid, CenterNet style: a centre
heat-map says where the dice are and the cell at each peak regresses everything else.  Symmetric relabelling and the
symmetry head are as in train.py, so pnp.py / web/pnp.js are unchanged.

    python -m dicetracker.fastdet train --data D7,D8,D9,D10 --out runs/fast1 --variants s:mobilenetv4_conv_small:3:96
    python -m dicetracker.fastdet export --ckpt runs/fast1/s/best.pt --out web/model_fast
    python -m dicetracker.fastdet probes --out web/probes      # random-weight timing probes for web/sweep2.html
"""
from __future__ import annotations

import argparse, copy, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from dicetracker.dataset import ClipDataset, collate
from dicetracker.train import MEAN, STD, NSYM, best_symmetry, evaluate

STRIDE = 8
UNIT = 1.0 / 12          # regression unit for corner offsets and box size (normalised image units; 32 px at 384)
C_OUT = 1 + 4 + 16 + 16 + 24 + NSYM      # heat | box (dx, dy, log w, log h) | 8 x (dx, dy) | 8 x (findable, visible) | 8 x (log l11, l21, log l22) | sym
Q = 20


def cbr(cin, cout, k=1, groups=1, act=True):
    m = [nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    return nn.Sequential(*(m + [nn.ReLU(inplace=True)] if act else m))


class FastDice(nn.Module):
    """Returns (coarse, fine): coarse (B, C_OUT, G, G) at stride 8 (centre heat + everything regressed from the centre cell),
    fine (B, 4, 2G, 2G) at stride 4 (corner heat, sub-cell offset dx dy, log precision): label-free corner evidence that
    the decoder snaps the coarse corners to."""

    def __init__(self, backbone="mobilenetv4_conv_small", levels=3, width=96, tower=2, pretrained=True, k=5, fw=48, full=False, sn=False, groups=1):
        super().__init__()
        import timm
        self.cfg = dict(backbone=backbone, levels=levels, width=width, tower=tower, k=k, fw=fw, full=full, sn=sn, groups=groups)
        self.sn = sn                                  # corner offsets in units of the predicted die size instead of a fixed 32 px
        self.body = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4)[:levels + 1])
        ch = self.body.feature_info.channels()
        c2, ch = ch[0], ch[1:]
        self.lat = nn.ModuleList(cbr(c, width, 1, act=False) for c in ch)
        self.tower = nn.Sequential(*([cbr(width, width, 3, groups=groups) for _ in range(tower)] if full else       # full 3x3 convs: more FLOPs, same op count
                                     [m for _ in range(tower) for m in (cbr(width, width, k, groups=width), cbr(width, width, 1))]))
        self.out = nn.Conv2d(width, C_OUT, 1)
        self.fine_lat, self.fine_up = cbr(c2, fw, 1, act=False), cbr(width, fw, 1, act=False)
        self.fine = nn.Sequential(cbr(fw, fw, 3), cbr(fw, fw, k, groups=fw), cbr(fw, fw, 1), nn.Conv2d(fw, 4, 1))
        self.dproj = None                             # training only: 1x1 conv onto a teacher's stride-16 feature map (distillation)
        for m in (self.out, self.fine[-1]):
            nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)
            with torch.no_grad():
                m.bias[0] = -4.6                      # rare-positive prior for the heat-maps

    def forward(self, x):
        feats = self.body(x)
        f = [l(v) for l, v in zip(self.lat, feats[1:])]
        p = f[-1]; p16 = None
        for v in f[-2::-1]:
            p = v + F.interpolate(p, size=v.shape[-2:], mode="nearest")
            if p16 is None:
                p16 = p                               # merged stride-16 level
        t = self.tower(F.relu(p))
        if self.training and self.dproj is not None:
            self._d16 = self.dproj(F.relu(p16))
        fine = self.fine(F.relu(self.fine_lat(feats[0]) + F.interpolate(self.fine_up(t), size=feats[0].shape[-2:], mode="nearest")))
        return self.out(t), fine


def cell_centres(G, dev):
    c = (torch.arange(G, device=dev, dtype=torch.float32) + 0.5) / G
    return c.view(1, G).expand(G, G), c.view(G, 1).expand(G, G)     # x, y


def decode_rows(rows, ccx, ccy, G, sn=False):
    """rows (n, C_OUT) raw head outputs at cells with centres (ccx, ccy) -> box (n,4 cxcywh), kp (n,8,8), sym (n,24) in the RF-DETR layout."""
    box = torch.stack([ccx + rows[:, 1] / G, ccy + rows[:, 2] / G, rows[:, 3].clamp(-6, 3).exp() * UNIT, rows[:, 4].clamp(-6, 3).exp() * UNIT], -1)
    off = rows[:, 5:21].reshape(-1, 8, 2) * (torch.maximum(box[:, 2], box[:, 3]).detach()[:, None, None] if sn else UNIT)
    xy = torch.stack([ccx[:, None] + off[..., 0], ccy[:, None] + off[..., 1]], -1)
    kp = torch.cat([xy, rows[:, 21:37].reshape(-1, 8, 2), rows[:, 37:61].reshape(-1, 8, 3), torch.zeros_like(xy[..., :1])], -1)
    return box, kp, rows[:, 61:]


def decode(out, fine=None, q=Q, snap_thr=0.3, sn=False):
    """Dense maps -> the q best peaks as (logits (B,q,2), boxes (B,q,4), keypoints (B,q,8,8), sym (B,q,24)).
    With `fine`, each corner is snapped to the strongest corner evidence within 2.5 fine cells of its coarse position."""
    B, C, G, _ = out.shape
    heat = out[:, 0]
    peak = (F.max_pool2d(heat[:, None], 3, 1, 1)[:, 0] == heat)
    score, idx = torch.where(peak, heat, heat - 20.0).flatten(1).topk(q, dim=1)         # (B,q)
    rows = out.flatten(2).transpose(1, 2).gather(1, idx[..., None].expand(B, q, C)).reshape(B * q, C)
    ccx = ((idx % G).float() + 0.5).reshape(-1) / G; ccy = (torch.div(idx, G, rounding_mode="floor").float() + 0.5).reshape(-1) / G
    box, kp, sym = decode_rows(rows, ccx, ccy, G, sn)
    logits = torch.stack([score, torch.full_like(score, -20.0)], -1)
    box, kp = box.view(B, q, 4), kp.view(B, q, 8, 8)
    if fine is not None:
        kp = snap(kp, box, fine.float(), snap_thr)
    return logits, box, kp, sym.reshape(B, q, NSYM)


def snap(kp, box, fine, thr=0.3, M=192, rel=0.25):
    """Move each coarse corner onto a detected corner (a peak of the fine heat-map with its sub-cell offset): greedy
    one-to-one matching, closest pair first, within rel * die edge (at least 1.5 fine cells)."""
    B, _, Gf, _ = fine.shape; q = kp.shape[1]
    h = fine[:, 0]
    pk = (F.max_pool2d(h[:, None], 3, 1, 1)[:, 0] == h) & (h > math.log(thr / (1 - thr)))
    sc, idx = torch.where(pk, h, torch.full_like(h, -1e4)).flatten(1).topk(min(M, Gf * Gf), dim=1)               # (B,M)
    g = lambda c: fine[:, c].flatten(1).gather(1, idx)
    px = ((idx % Gf).float() + 0.5 + g(1)) / Gf; py = (torch.div(idx, Gf, rounding_mode="floor").float() + 0.5 + g(2)) / Gf
    ps = g(3).clamp(-3, 3)
    d = ((kp[..., 0, None] - px[:, None, None]) ** 2 + (kp[..., 1, None] - py[:, None, None]) ** 2).sqrt()         # (B,q,8,M)
    d = torch.where((sc > -1e3)[:, None, None], d, torch.full_like(d, 1e3))
    rad = (rel * (box[..., 2] + box[..., 3]) / 2 / 1.6).clamp(min=1.5 / Gf)                                       # (B,q)
    out = kp.clone(); out[..., 7] = 0
    lA = math.log(Gf) + 0.5 * (box[..., 2] * box[..., 3]).clamp(min=1e-8).log()
    bi, qi = torch.meshgrid(torch.arange(B, device=kp.device), torch.arange(q, device=kp.device), indexing="ij")
    for _ in range(8):
        m, j = d.flatten(2).min(-1)                                    # closest remaining (corner, peak) pair of each detection
        k, pi = torch.div(j, d.shape[-1], rounding_mode="floor"), j % d.shape[-1]
        ok = m <= rad
        if not ok.any():
            break
        b_, q_, k_, p_ = bi[ok], qi[ok], k[ok], pi[ok]
        ll = ps[b_, p_] + lA[b_, q_]
        out[b_, q_, k_, 0], out[b_, q_, k_, 1] = px[b_, p_], py[b_, p_]
        out[b_, q_, k_, 4], out[b_, q_, k_, 5], out[b_, q_, k_, 6], out[b_, q_, k_, 7] = ll, torch.zeros_like(ll), ll, torch.ones_like(ll)
        d[b_, q_, k_, :] = 1e3; d[b_, q_, :, p_] = 1e3
    return out


class EvalAdapter(nn.Module):
    """Makes a FastDice look like the RF-DETR model to train.evaluate()."""

    def __init__(self, net, snap=True):
        super().__init__(); self.net = net; self.sym_embed = nn.Identity(); self.snap = snap

    def forward(self, x):
        o, fine = self.net(x)
        logits, box, kp, sym = decode(o.float(), fine if self.snap else None, sn=self.net.sn)
        self._hs = sym
        return dict(pred_logits=logits, pred_boxes=box, pred_keypoints=kp)


def loss_fn(out, tgts, w_sym=2.0, sn=False):
    out, fine = out[0].float(), out[1].float()
    B, C, G, _ = out.shape; dev = out.device
    n_img = torch.tensor([len(t["boxes"]) for t in tgts], device=dev)
    boxes = torch.cat([t["boxes"] for t in tgts]).to(dev); kps = torch.cat([t["keypoints"] for t in tgts]).to(dev)       # (n,4), (n,8,3)
    bi = torch.repeat_interleave(torch.arange(B, device=dev), n_img)
    n = len(boxes)
    heat = out[:, 0]
    tgt = torch.zeros(B * G * G, device=dev)
    if n:
        cx, cy = boxes[:, 0].clamp(0, 1 - 1e-4), boxes[:, 1].clamp(0, 1 - 1e-4)
        gx, gy = (cx * G).long(), (cy * G).long()
        # --- heat target: a Gaussian around each centre cell (penalty-reduced focal loss)
        sig = (torch.minimum(boxes[:, 2], boxes[:, 3]) * G / 6).clamp(0.7, 2.5)
        d = torch.arange(-4, 5, device=dev)
        oy, ox = torch.meshgrid(d, d, indexing="ij"); ox, oy = ox.flatten(), oy.flatten()
        xx, yy = gx[:, None] + ox, gy[:, None] + oy
        inb = (xx >= 0) & (xx < G) & (yy >= 0) & (yy < G)
        g = torch.exp(-((xx + 0.5 - cx[:, None] * G) ** 2 + (yy + 0.5 - cy[:, None] * G) ** 2) / (2 * sig[:, None] ** 2))
        g = torch.where((ox == 0) & (oy == 0), torch.ones_like(g), g.clamp(max=0.95))
        flat = (bi[:, None] * G + yy.clamp(0, G - 1)) * G + xx.clamp(0, G - 1)
        tgt.scatter_reduce_(0, flat[inb], g[inb], "amax")
    tgt = tgt.view(B, G, G)
    p = heat.sigmoid().clamp(1e-5, 1 - 1e-5); pos = tgt == 1
    l_heat = -(torch.where(pos, (1 - p) ** 2 * p.log(), (1 - tgt) ** 4 * p ** 2 * (1 - p).log())).sum() / max(n, 1)
    if n == 0:
        z = out.sum() * 0
        return l_heat + z, dict(heat=l_heat.item())
    # --- regression positives: the 3x3 cells around each centre; a contested cell goes to the nearest die
    d = torch.arange(-1, 2, device=dev)
    oy, ox = torch.meshgrid(d, d, indexing="ij"); ox, oy = ox.flatten(), oy.flatten()
    xx, yy = gx[:, None] + ox, gy[:, None] + oy
    inb = (xx >= 0) & (xx < G) & (yy >= 0) & (yy < G)
    dist = (xx + 0.5 - cx[:, None] * G) ** 2 + (yy + 0.5 - cy[:, None] * G) ** 2
    flat = (bi[:, None] * G + yy.clamp(0, G - 1)) * G + xx.clamp(0, G - 1)
    die = torch.arange(n, device=dev)[:, None].expand_as(flat)
    flat, dist, die, xx, yy = flat[inb], dist[inb], die[inb], xx[inb], yy[inb]
    mind = torch.full((B * G * G,), 1e9, device=dev).scatter_reduce_(0, flat, dist, "amin")
    keep = dist <= mind[flat]
    flat, die, xx, yy, dist = flat[keep], die[keep], xx[keep], yy[keep], dist[keep]
    w = torch.where(dist < 0.5001, 1.0, 0.5); wn = w.sum()                       # centre cell counts double
    rows = out.flatten(2).transpose(1, 2).reshape(B * G * G, C)[flat]
    box, kp, sym = decode_rows(rows, (xx.float() + 0.5) / G, (yy.float() + 0.5) / G, G, sn)
    wm = lambda v: (v * w).sum() / wn
    l_box = wm(F.l1_loss(torch.cat([box[:, :2] * G, (box[:, 2:] / boxes[die, 2:].clamp(min=1e-3)).log()], -1),
                         torch.cat([boxes[die, :2] * G, torch.zeros_like(box[:, 2:])], -1), reduction="none").mean(-1))
    # --- symmetric relabelling: one labelling per die, the one nearest its cells' predictions
    with torch.no_grad():
        _, _, cost = best_symmetry(kp[..., :2], kps[die])                         # (m,24)
        s = torch.zeros(n, NSYM, device=dev).index_add_(0, die, cost * w[:, None]).argmin(1)
    from dicetracker.train import PERMS
    gt = kps[:, PERMS.to(dev)][die, s[die]]                                       # (m,8,3)
    e = kp[..., :2] - gt[..., :2]
    l_l1 = wm(e.abs().mean((1, 2))) / UNIT
    area = (boxes[die, 2] * boxes[die, 3]).clamp(min=1e-4)
    en = e / area.sqrt()[:, None, None]
    a, b, c = kp[..., 4].clamp(-4, 7), kp[..., 5], kp[..., 6].clamp(-4, 7)
    l_nll = wm((0.5 * ((a.exp() * en[..., 0] + b * en[..., 1]) ** 2 + (c.exp() * en[..., 1]) ** 2) - a - c).clamp(max=50).mean(1))
    l_vis = wm(F.binary_cross_entropy_with_logits(kp[..., 3], (gt[..., 2] == 2).float(), reduction="none").mean(1)) \
        + 0.2 * wm(F.binary_cross_entropy_with_logits(kp[..., 2], torch.ones_like(kp[..., 2]), reduction="none").mean(1))
    l_sym = wm(F.cross_entropy(sym, s[die], reduction="none"))
    loss = l_heat + 2 * l_box + 5 * l_l1 + 0.3 * l_nll + 0.5 * l_vis + w_sym * l_sym
    parts = dict(heat=l_heat.item(), box=l_box.item(), l1=l_l1.item(), nll=l_nll.item(), vis=l_vis.item(), sym=l_sym.item())
    lf, pf = fine_loss(fine, kps, bi)
    parts.update(pf)
    return loss + lf, parts


def fine_loss(fine, kps, bi):
    """Label-free corner evidence at stride 4: heat-map of the visible corners, sub-cell offset and an isotropic precision."""
    B, _, Gf, _ = fine.shape; dev = fine.device
    vis = kps[..., 2] == 2
    pts = kps[..., :2][vis]; pb = bi[:, None].expand(-1, 8)[vis]
    inside = (pts >= 0).all(-1) & (pts < 1).all(-1)
    pts, pb = pts[inside], pb[inside]; m = len(pts)
    tgt = torch.zeros(B * Gf * Gf, device=dev)
    px, py = pts[:, 0] * Gf, pts[:, 1] * Gf
    gx, gy = px.long(), py.long()

    def window(r):
        d = torch.arange(-r, r + 1, device=dev)
        oy, ox = torch.meshgrid(d, d, indexing="ij"); ox, oy = ox.flatten(), oy.flatten()
        xx, yy = gx[:, None] + ox, gy[:, None] + oy
        inb = (xx >= 0) & (xx < Gf) & (yy >= 0) & (yy < Gf)
        dx, dy = px[:, None] - (xx + 0.5), py[:, None] - (yy + 0.5)
        flat = (pb[:, None] * Gf + yy.clamp(0, Gf - 1)) * Gf + xx.clamp(0, Gf - 1)
        return flat[inb], dx[inb], dy[inb], ((ox == 0) & (oy == 0)).expand_as(xx)[inb]
    if m:
        flat, dx, dy, ctr = window(2)
        g = torch.where(ctr, torch.ones_like(dx), torch.exp(-(dx ** 2 + dy ** 2) / (2 * 0.8 ** 2)).clamp(max=0.95))
        tgt.scatter_reduce_(0, flat, g, "amax")
    tgt = tgt.view(B, Gf, Gf)
    p = fine[:, 0].sigmoid().clamp(1e-5, 1 - 1e-5)
    l_h = -(torch.where(tgt == 1, (1 - p) ** 2 * p.log(), (1 - tgt) ** 4 * p ** 2 * (1 - p).log())).sum() / max(m, 1)
    if m == 0:
        return l_h + fine.sum() * 0, dict(fh=l_h.item())
    flat, dx, dy, _ = window(1)
    d2 = dx ** 2 + dy ** 2
    keep = d2 <= torch.full((B * Gf * Gf,), 1e9, device=dev).scatter_reduce_(0, flat, d2, "amin")[flat]      # a contested cell follows its nearest corner
    flat, dx, dy = flat[keep], dx[keep], dy[keep]
    rows = fine.flatten(2).transpose(1, 2).reshape(B * Gf * Gf, 4)[flat]
    ex, ey = rows[:, 1] - dx, rows[:, 2] - dy
    sp = rows[:, 3].clamp(-3, 3)
    l_o = (ex.abs() + ey.abs()).mean()
    l_n = (0.5 * torch.exp(2 * sp) * (ex ** 2 + ey ** 2) - 2 * sp).clamp(max=50).mean()
    return l_h + 2 * l_o + 0.2 * l_n, dict(fh=l_h.item(), fo=l_o.item(), fn=l_n.item())


class EMA:
    def __init__(self, model, decay=0.9995):
        self.m = copy.deepcopy(model).eval(); self.decay, self.n = decay, 0
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1; d = min(self.decay, (1 + self.n) / (10 + self.n)); msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            v.mul_(d).add_(msd[k].detach(), alpha=1 - d) if v.dtype.is_floating_point else v.copy_(msd[k])


def parse_variant(s):
    name, bb, lv, wd = s.split(":")[:4]
    opts = s.split(":")[4].split("+") if len(s.split(":")) > 4 else []      # name:backbone:levels:width[:opt+opt...]  opts: full, sn, t<N>, fw<N>, lr<mult>
    cfg = dict(backbone=bb, levels=int(lv), width=int(wd), full="full" in opts, sn="sn" in opts)
    lr = 1.0
    for o in opts:
        if o.startswith("fw"): cfg["fw"] = int(o[2:])
        elif o.startswith("lr"): lr = float(o[2:])
        elif o.startswith("t") and o[1:].isdigit(): cfg["tower"] = int(o[1:])
        elif o.startswith("g") and o[1:].isdigit(): cfg["groups"] = int(o[1:])
    return name, cfg, lr


def train(a):
    dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = []
    teacher = None
    if a.teacher:      # a trained RF-DETR keypoint student: its stride-16 projector features are imitated
        from dicetracker.train import build
        tck = torch.load(a.teacher, map_location="cpu", weights_only=False)
        _, teacher = build(**tck["cfg"]); teacher.load_state_dict(tck["ema"]); teacher.to(dev).eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        tb = teacher.backbone[0]
        with torch.no_grad():
            tdim = tb.projector(tb.encoder(torch.zeros(1, 3, a.res, a.res, device=dev)))[0].shape[1]
        print("teacher", a.teacher, "feature dim", tdim, flush=True)
    for v in a.variants.split(","):
        name, cfg, lrm = parse_variant(v)
        net = FastDice(**cfg).to(dev).to(memory_format=torch.channels_last).train()
        if a.init:
            ck = torch.load(str(Path(a.init) / name / "last.pt"), map_location="cpu", weights_only=False); net.load_state_dict(ck["model"])
        ema = EMA(net)
        if teacher is not None:
            net.dproj = nn.Conv2d(cfg["width"], tdim, 1).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4, fused=True)
        if a.init:
            ema.m.load_state_dict(ck["ema"])
        (out / name).mkdir(exist_ok=True)
        runs.append(dict(name=name, cfg=cfg, net=net, opt=opt, ema=ema, log={}, best=1e9, lrm=lrm))
        print(name, cfg, "params (M)", sum(p.numel() for p in net.parameters()) / 1e6, flush=True)
    tr = ClipDataset(",".join(str(Path(d) / "train") for d in a.data.split(",")), res=a.res, train=True)
    val = ClipDataset(",".join(str(Path(d) / "val") for d in a.data.split(",")), res=a.res, train=False)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True, persistent_workers=True, prefetch_factor=4)
    vl = torch.utils.data.DataLoader(val, batch_size=32, shuffle=False, num_workers=4, collate_fn=collate)
    mean, std = MEAN.to(dev), STD.to(dev)
    it, t0 = 0, time.time()
    while it < a.iters:
        for imgs, tgts in dl:
            if it >= a.iters:
                break
            lr = a.lr * (min(1.0, (it + 1) / a.warmup) if it < a.warmup else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (it - a.warmup) / max(1, a.iters - a.warmup))))
            x = ((imgs.to(dev, non_blocking=True).float() - mean) / std).contiguous(memory_format=torch.channels_last)
            tf = None
            if teacher is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tf = tb.projector(tb.encoder(x))[0].float()
                    tf = tf / tf.std().clamp(min=1e-3)
            for r in runs:
                for g in r["opt"].param_groups:
                    g["lr"] = lr * r["lrm"]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = r["net"](x)
                loss, parts = loss_fn(o, tgts, sn=r["net"].sn)
                if tf is not None:
                    sf = r["net"]._d16.float()
                    l_d = F.mse_loss(sf if sf.shape[-1] == tf.shape[-1] else F.interpolate(sf, size=tf.shape[-2:], mode="bilinear"), tf)
                    loss = loss + a.distill_weight * l_d; parts["feat"] = l_d.item()
                if not torch.isfinite(loss):
                    print(r["name"], "non-finite loss, batch skipped", flush=True); r["opt"].zero_grad(set_to_none=True); continue
                r["opt"].zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(r["net"].parameters(), 2.0)
                r["opt"].step(); r["ema"].update(r["net"])
                for k, v in parts.items():
                    r["log"][k] = 0.98 * r["log"].get(k, v) + 0.02 * v
            it += 1
            if it % 100 == 0:
                for r in runs:
                    print(f"it {it} {r['name']} {it / (time.time() - t0):.2f} it/s lr {lr:.2e} " + " ".join(f"{k}={v:.3f}" for k, v in r["log"].items()), flush=True)
            if it % a.eval_every == 0 or it == a.iters:
                for r in runs:
                    m = evaluate(EvalAdapter(r["ema"].m), vl, dev, a.res, max_batches=40 if it < a.iters else 10 ** 9)
                    print("EVAL", it, r["name"], json.dumps({k: round(v, 3) for k, v in m.items()}), flush=True)
                    if it == a.iters or it == a.eval_every:     # how much the corner snapping buys
                        m0 = evaluate(EvalAdapter(r["ema"].m, snap=False), vl, dev, a.res, max_batches=40)
                        print("EVAL-nosnap", it, r["name"], json.dumps({k: round(v, 3) for k, v in m0.items()}), flush=True)
                    torch.save(dict(model=r["net"].state_dict(), ema=r["ema"].m.state_dict(), it=it, cfg=r["cfg"], res=a.res, metrics=m), out / r["name"] / "last.pt")
                    score = m["kp_px_mean"] - 10 * m["sym_acc"]
                    if score < r["best"]:
                        r["best"] = score
                        torch.save(dict(ema=r["ema"].m.state_dict(), it=it, cfg=r["cfg"], res=a.res, metrics=m), out / r["name"] / "best.pt")
    print("TRAINING DONE", flush=True)


# ----------------------------------------------------------------------------- export
class Flat(nn.Module):       # one output = one GPU read-back: [1, C_OUT*G*G + 4*Gf*Gf] (coarse map then fine map)
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, x):
        o, f = self.net(x)
        return torch.cat([o.flatten(1), f.flatten(1)], 1)


def split_flat(y, res):
    G = res // STRIDE
    y = torch.as_tensor(y)
    return y[:, :C_OUT * G * G].view(-1, C_OUT, G, G), y[:, C_OUT * G * G:].view(-1, 4, 2 * G, 2 * G)


def decode_flat(y, res, q=Q, snap_thr=0.3, sn=False):
    """ONNX output -> numpy (dets, labels, keypoints, sym) in the RF-DETR layout (used by eval_pose)."""
    o, f = split_flat(y, res)
    logits, box, kp, sym = decode(o, f, q, snap_thr, sn)
    return box.numpy(), logits.numpy(), kp.numpy(), sym.numpy()


def to_onnx(m, res, path, names):
    x = torch.randn(1, 3, res, res)
    m = m.cpu().eval()
    with torch.no_grad():
        ref = m(x)
    torch.onnx.export(m, x, str(path), opset_version=17, input_names=["input"], output_names=names, dynamo=False, do_constant_folding=True)
    try:
        import onnx, onnxsim
        mm, ok = onnxsim.simplify(onnx.load(str(path)))
        if ok:
            onnx.save(mm, str(path))
    except Exception as e:
        print("onnxsim skipped:", repr(e)[:200])
    return x, ref


def export(a):
    import onnxruntime as ort
    from dicetracker.dataset import KINDS
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = FastDice(pretrained=False, **ck["cfg"]); net.load_state_dict({k: v for k, v in ck["ema"].items() if not k.startswith("dproj.")}); net.eval()
    res = a.res or ck["res"]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    x, ref = to_onnx(Flat(net), res, out / "model.onnx", ["out"])
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    s = ort.InferenceSession(str(out / "model.onnx"), so, providers=["CPUExecutionProvider"])
    o = s.run(None, {"input": x.numpy()})[0]
    t = time.time(); [s.run(None, {"input": x.numpy()}) for _ in range(30)]; ms = (time.time() - t) / 30 * 1000
    x.numpy().tofile(out / "test_input.bin"); o.astype(np.float32).tofile(out / "test_ref.bin")
    import shutil
    shutil.copyfile(out / "model.onnx", out / "model_gpu.onnx")       # the same graph serves WASM and WebGPU (decoding is done in the worker)
    print("model.onnx", o.shape, "parity", float(np.abs(o - ref.numpy()).max()), f"cpu(4 threads) {ms:.1f} ms", (out / "model.onnx").stat().st_size / 1e6, "MB")
    meta = dict(head="dense", resolution=res, num_queries=Q, grid=res // STRIDE, channels=C_OUT, unit=UNIT, snap_thr=a.snap_thr, score_thr=0.35, classes=KINDS, kmax=8, num_keypoints=[8], num_sym=NSYM,
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], iters=ck.get("it"), metrics=ck.get("metrics"), cfg=ck["cfg"], cpu_ms=ms)
    if a.default:
        meta["default"] = True
    (out / "model.json").write_text(json.dumps(meta, indent=1))


def probes(a):
    """Random-weight timing probes (web/sweep2.html?man=manifest_fast.json)."""
    out = Path(a.out); man = []
    S, M = "mobilenetv4_conv_small", "mobilenetv4_conv_medium"
    specs = [("fast_small_w96dw_384", S, 96, 384, {}), ("fast_small_w160full_384", S, 160, 384, dict(full=True)), ("fast_small_w160g4_384", S, 160, 384, dict(full=True, groups=4)),
             ("fast_small_w160g4_320", S, 160, 320, dict(full=True, groups=4)), ("fast_medium_w160full_384", M, 160, 384, dict(full=True)),
             ("fast_medium_w160g4_384", M, 160, 384, dict(full=True, groups=4)), ("fast_medium_w160g4_320", M, 160, 320, dict(full=True, groups=4))]
    for name, bb, wd, res, kw in specs:
        net = FastDice(bb, 3, wd, pretrained=False, **kw).eval()
        f = out / f"{name}.onnx"; to_onnx(Flat(net), res, f, ["out"])
        man.append(dict(name=name, file=f.name, res=res, mb=round(f.stat().st_size / 1e6, 1), params_m=round(sum(p.numel() for p in net.parameters()) / 1e6, 1)))
        print(man[-1], flush=True)
    (out / "manifest_fast.json").write_text(json.dumps(man, indent=1))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--variants", default="s:mobilenetv4_conv_small:3:96"); t.add_argument("--iters", type=int, default=30000); t.add_argument("--bs", type=int, default=16)
    t.add_argument("--res", type=int, default=384); t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--workers", type=int, default=12)
    t.add_argument("--warmup", type=int, default=500); t.add_argument("--eval-every", dest="eval_every", type=int, default=3000); t.add_argument("--init", default=None)
    t.add_argument("--teacher", default=None); t.add_argument("--distill-weight", dest="distill_weight", type=float, default=1.0)
    e = sub.add_parser("export"); e.add_argument("--ckpt", required=True); e.add_argument("--out", required=True); e.add_argument("--res", type=int, default=None)
    e.add_argument("--snap-thr", dest="snap_thr", type=float, default=0.3); e.add_argument("--default", action="store_true", help="make the page use this detector by default")
    p = sub.add_parser("probes"); p.add_argument("--out", required=True)
    a = ap.parse_args()
    dict(train=train, export=export, probes=probes)[a.cmd](a)


if __name__ == "__main__":
    main()
