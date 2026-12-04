"""Train a small RF-DETR keypoint model for pip d6 dice on the clip dataset.

    python -m dicetracker.train --data /fast/.../dataset6 --out /fast/.../runs/d6 --iters 20000

Model: RF-DETR's GroupPose keypoint architecture (RFDETRKeypointPreview) shrunk for CPU
real-time (patch 16, truncated DINOv2-S, 2 decoder layers, a dozen queries, half-width
keypoint stream), initialised from the COCO-pretrained Nano detector.

Symmetry handling.  A cube looks the same under 24 rotations; which corner is "corner 0" is
only defined by the pips.  Regressing strictly-labelled corners collapses to the die centre
whenever the pips cannot be read.  Instead:
  * the keypoint loss is taken against the symmetric relabelling of the ground truth closest
    to the prediction, so the 8 corners are always a geometrically valid cube (pose up to
    symmetry is always available, even under motion blur), and
  * an extra 24-way head per query classifies which symmetry element relates the predicted
    labelling to the true (pip-defined) one.  True rotation = R_pnp @ S_k^T.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dicetracker.dataset import KINDS, ClipDataset, collate
from dicetracker.dice_geom import NUM_KEYPOINTS, all_dice

warnings.filterwarnings("ignore")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
NKPC = [NUM_KEYPOINTS[k] for k in KINDS]
DIE = all_dice()[KINDS[0]]
PERMS = torch.as_tensor(DIE.sym_perms, dtype=torch.long)       # (24, 8): S_s v_j = v_{PERMS[s, j]}
NSYM = len(PERMS)


class ConvEncoder(torch.nn.Module):
    """Drop-in for RF-DETR's DINOv2 encoder: a timm conv backbone whose stride-8/16/32 features are folded into
    four stride-16 maps (space-to-depth for the fine level, upsampling for the coarse one), which is the interface
    the RF-DETR projector expects.  On a phone GPU (WebGPU) conv backbones measured ~10-20x faster than the ViT."""

    def __init__(self, name, width=128, pretrained=True):
        super().__init__()
        import timm
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(-3, -2, -1))
        c3, c4, c5 = self.body.feature_info.channels()

        def cbs(cin, k):
            return torch.nn.Sequential(torch.nn.Conv2d(cin, width, k, padding=k // 2, bias=False), torch.nn.BatchNorm2d(width), torch.nn.SiLU())
        self.fine, self.mid, self.mid3, self.coarse = cbs(4 * c3, 1), cbs(c4, 1), cbs(c4, 3), cbs(c5, 1)
        self.width = width

    def forward(self, x):
        s8, s16, s32 = self.body(x)
        up = F.interpolate(s32, size=s16.shape[-2:], mode="nearest")
        return [self.fine(F.pixel_unshuffle(s8, 2)), self.mid(s16), self.mid3(s16), self.coarse(up)]


def build(res=384, queries=12, dec_layers=2, vit_layers=8, kp_downscale=2, pretrain="rf-detr-nano.pth", group_detr=4, backbone=None, dual=True,
          backbone_pretrained=True):
    """Returns (rfdetr wrapper, nn.Module).  backbone=None: truncated DINOv2-S (vit_layers); else a timm conv backbone name."""
    from rfdetr import RFDETRKeypointPreview
    step = max(vit_layers // 4, 1)
    wrapper = RFDETRKeypointPreview(pretrain_weights=pretrain, patch_size=16, resolution=res, dec_layers=dec_layers, num_queries=queries,
                                    num_select=queries, num_keypoints_per_class=NKPC, num_classes=len(KINDS),
                                    out_feature_indexes=[step, 2 * step, 3 * step, 4 * step], grouppose_keypoint_dim_downscale=kp_downscale,
                                    group_detr=group_detr, dual_projector=dual, dual_projector_kp_only=dual)
    net = wrapper.model.model
    bb = net.backbone[0]
    if backbone:
        enc = ConvEncoder(backbone, pretrained=backbone_pretrained)
        bb.encoder = enc
        for proj in (bb.projector, getattr(bb, "cross_attn_projector", None)):
            if proj is not None:     # first projector conv now takes 4 x width channels instead of 4 x 384
                old = proj.stages[0][0].cv1.conv
                proj.stages[0][0].cv1.conv = torch.nn.Conv2d(4 * enc.width, old.out_channels, 1, bias=old.bias is not None)
    else:
        enc = bb.encoder.encoder.encoder
        if len(enc.layer) > 4 * step:        # drop the unused tail of the ViT
            enc.layer = torch.nn.ModuleList(list(enc.layer)[:4 * step])
    d = net.class_embed.in_features
    net.sym_embed = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.ReLU(), torch.nn.Linear(d, NSYM))
    net._hs = None
    net.class_embed.register_forward_hook(lambda m, inp, out: setattr(net, "_hs", inp[0]))
    return wrapper, net


def param_groups(net, ns, lr, backbone):
    """RF-DETR's layer-decayed groups for the ViT; plain groups (backbone / decoder / rest) for a conv backbone."""
    if not backbone:
        from rfdetr.training.param_groups import get_param_dict
        return get_param_dict(ns, net)
    enc = [p for n, p in net.named_parameters() if n.startswith("backbone.0.encoder.body.") and p.requires_grad]
    dec = [p for n, p in net.named_parameters() if "transformer.decoder" in n and p.requires_grad]
    ids = {id(p) for p in enc + dec}
    rest = [p for p in net.parameters() if p.requires_grad and id(p) not in ids]
    return [dict(params=enc, lr=lr * 1.5), dict(params=dec, lr=lr * 0.7), dict(params=rest, lr=lr)]


def sym_logits(net):
    """Symmetry-element logits for the queries of the last forward pass: (B, Qtot, 24)."""
    hs = net._hs
    return net.sym_embed(hs[-1] if hs.dim() == 4 else hs)


CFG_KEYS = ("res", "queries", "dec_layers", "vit_layers", "kp_downscale", "group_detr", "backbone", "dual")


def model_cfg(a):
    return {k: getattr(a, k) for k in CFG_KEYS}


class EMA:
    def __init__(self, model, decay=0.9995):
        self.m = copy.deepcopy(model).eval()
        self.m.class_embed.register_forward_hook(lambda m, inp, out, n=self.m: setattr(n, "_hs", inp[0]))
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def best_symmetry(pred_xy, gt):
    """pred_xy (n,8,2), gt (n,8,3) -> (s* (n,), relabelled gt (n,8,3), per-candidate cost (n,24))."""
    cand = gt[:, PERMS.to(gt.device)]                                # (n,24,8,3)
    cost = (pred_xy[:, None] - cand[..., :2]).abs().sum(-1).mean(-1)  # (n,24)
    s = cost.argmin(1)
    return s, cand[torch.arange(len(gt), device=gt.device), s], cost


@torch.no_grad()
def evaluate(net, loader, dev, res, max_batches=40, thr=0.4):
    """Detection P/R, corner error after symmetric alignment (px in the source frame), symmetry-head accuracy."""
    net.eval()
    tp = fp = fn = 0
    errs, sym_ok, sym_conf, top_ok, top_conf, pos_mm, rot_sym, pos_depth, pos_lat, pos_rel = [], [], [], [], [], [], [], [], [], []
    from dicetracker import pnp
    S = DIE.sym_rots
    for bi, (imgs, tgts) in enumerate(loader):
        if bi >= max_batches:
            break
        x = (imgs.to(dev).float() - MEAN.to(dev)) / STD.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
            sl = sym_logits(net).float().cpu()
        sc_all = out["pred_logits"].float().sigmoid()[..., 0].cpu()
        boxes = out["pred_boxes"].float().cpu()
        kps = out["pred_keypoints"].float().cpu()
        for b, tg in enumerate(tgts):
            keep = (sc_all[b] > thr).nonzero()[:, 0]
            pb = boxes[b][keep]
            gb = tg["boxes"]
            used = set()
            W, H = tg["meta"][6], tg["meta"][7]
            cw, ch = tg["meta"][4], tg["meta"][5]
            for gi in range(len(gb)):
                if len(pb) == 0:
                    fn += 1
                    continue
                d = ((pb[:, :2] - gb[gi, :2]).abs() / gb[gi, 2:].clamp(min=1e-3)).max(1).values
                d[list(used)] = 1e9
                j = int(d.argmin())
                if d[j] < 0.5:
                    used.add(j); tp += 1
                    q = int(keep[j])
                    s, gt_r, _ = best_symmetry(kps[b, q, :8, :2][None], tg["keypoints"][gi][None])
                    e = (kps[b, q, :8, :2] - gt_r[0, :, :2]) * torch.tensor([cw, ch])
                    errs.append(e.norm(dim=1).mean().item())
                    sym_ok.append(int(sl[b, q].argmax()) == int(s))
                    sym_conf.append(float(sl[b, q].softmax(0).max()))
                    # 6-way reading: which face is up.  The predicted labelling differs from the true one by S_s,
                    # so the estimated world rotation under head choice k is Rw @ S_s @ S_k^T; marginalise over k.
                    Rw = tg["die_Rw"][gi].numpy(); p = sl[b, q].softmax(0).numpy(); votes = np.zeros(7)
                    for k in range(NSYM):
                        votes[DIE.top_value(Rw @ S[int(s)] @ S[k].T)] += p[k]
                    top_ok.append(int(votes.argmax()) == DIE.top_value(Rw)); top_conf.append(float(votes.max()))
                    # 3-D position / orientation through the confidence-weighted PnP (validation frames are uncropped)
                    if cw == W and ch == H:
                        xy, A = pnp.whitening_from_pred(kps[b, q, :8].numpy().astype(np.float64), boxes[b, q, 2:].numpy(), W, H)
                        bx = boxes[b, q].numpy() * [W, H, W, H]
                        r = pnp.solve_pnp(KINDS[0], xy, A, tg["K"].numpy().astype(np.float64), bx, scale=float(tg["die_scale"][gi]))
                        tgt_c = tg["die_tc"][gi].numpy().astype(np.float64); dvec = r["t"] - tgt_c; ray = tgt_c / np.linalg.norm(tgt_c)
                        pos_mm.append(float(np.linalg.norm(dvec) * 1000))
                        pos_depth.append(float(abs(dvec @ ray) * 1000)); pos_lat.append(float(np.linalg.norm(dvec - (dvec @ ray) * ray) * 1000))
                        pos_rel.append(float(np.linalg.norm(dvec) / np.linalg.norm(tgt_c) * 100))
                        rot_sym.append(pnp.rot_err_sym_deg(KINDS[0], r["R"], tg["die_Rc"][gi].numpy().astype(np.float64)))
                else:
                    fn += 1
            fp += len(pb) - len(used)
    net.train()
    return dict(recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1), kp_px_mean=float(np.mean(errs)) if errs else 99.0,
                kp_px_med=float(np.median(errs)) if errs else 99.0, sym_acc=float(np.mean(sym_ok)) if sym_ok else 0.0,
                sym_conf=float(np.mean(sym_conf)) if sym_conf else 0.0,
                top6_acc=float(np.mean(top_ok)) if top_ok else 0.0, top6_conf=float(np.mean(top_conf)) if top_conf else 0.0,
                top6_acc_conf80=float(np.mean([o for o, c in zip(top_ok, top_conf) if c > 0.8])) if any(c > 0.8 for c in top_conf) else 0.0,
                top6_frac_conf80=float(np.mean([c > 0.8 for c in top_conf])) if top_conf else 0.0,
                pos_mm_med=float(np.median(pos_mm)) if pos_mm else 0.0, pos_mm_mean=float(np.mean(pos_mm)) if pos_mm else 0.0,
                pos_mm_p90=float(np.percentile(pos_mm, 90)) if pos_mm else 0.0, rot_sym_deg_med=float(np.median(rot_sym)) if rot_sym else 0.0,
                pos_depth_mm_med=float(np.median(pos_depth)) if pos_depth else 0.0, pos_lateral_mm_med=float(np.median(pos_lat)) if pos_lat else 0.0,
                pos_rel_pct_med=float(np.median(pos_rel)) if pos_rel else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=16, help="items per batch (x2 frames each)")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--queries", type=int, default=12)
    ap.add_argument("--dec-layers", dest="dec_layers", type=int, default=2)
    ap.add_argument("--vit-layers", dest="vit_layers", type=int, default=8)
    ap.add_argument("--kp-downscale", dest="kp_downscale", type=int, default=2)
    ap.add_argument("--group-detr", dest="group_detr", type=int, default=4)
    ap.add_argument("--backbone", default=None, help="timm conv backbone name (e.g. mobilenetv4_conv_small); default: truncated DINOv2-S")
    ap.add_argument("--no-dual", dest="dual", action="store_false", help="single projector (cheaper) instead of the dual keypoint projector")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--sym-weight", type=float, default=2.0)
    ap.add_argument("--teacher", default=None, help="checkpoint of a trained model whose projector features the student imitates (and whose decoder/heads it starts from)")
    ap.add_argument("--distill-weight", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--eval-only", action="store_true", help="evaluate --resume checkpoint (EMA weights) on the whole val set and exit")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    wrapper, net = build(**model_cfg(a))
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.models._defaults import MODEL_DEFAULTS
    from rfdetr.models.lwdetr import build_criterion_and_postprocessors
    tc = wrapper._train_config_class(dataset_dir=str(a.data), tensorboard=False, lr=a.lr, lr_encoder=a.lr * 1.5, batch_size=a.bs * 2)
    ns = _namespace_from_configs(wrapper.model_config, tc, MODEL_DEFAULTS)
    criterion, _ = build_criterion_and_postprocessors(ns)
    criterion.to(dev)
    # match on class + box only: keypoint costs depend on the (symmetric) labelling we are about to choose
    for k in ("keypoint_l1_loss_coef", "keypoint_findable_loss_coef", "keypoint_visible_loss_coef", "keypoint_nll_loss_coef"):
        setattr(criterion.matcher, k, 0.0)
    net.to(dev).train()
    (out / "model_cfg.json").write_text(json.dumps(model_cfg(a)))
    print("params (M):", sum(p.numel() for p in net.parameters()) / 1e6, "group_detr", ns.group_detr, flush=True)
    opt = torch.optim.AdamW(param_groups(net, ns, a.lr, a.backbone), lr=a.lr, weight_decay=1e-4, fused=True)
    base_lrs = [g["lr"] for g in opt.param_groups]
    warm = a.warmup

    def lr_at(it):
        if it < warm:
            return it / warm
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, a.iters - warm)))

    ema = EMA(net)
    it0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); ema.m.load_state_dict(ck["ema"])
    teacher = None
    if a.teacher:
        tck = torch.load(a.teacher, map_location="cpu", weights_only=False)
        _, teacher = build(**tck["cfg"])
        teacher.load_state_dict(tck["ema"]); teacher.to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        # start from the teacher's decoder, heads and projector body: everything outside the backbone encoder with a matching shape
        sd, n_copied = net.state_dict(), 0
        for k, v in ({} if a.resume else tck["ema"]).items():     # a resumed student keeps its own trained decoder and heads
            if not k.startswith("backbone.0.encoder.") and not k.startswith("backbone.0.cross_attn_projector.") and k in sd and sd[k].shape == v.shape:
                sd[k] = v.clone(); n_copied += 1
        net.load_state_dict(sd); ema.m.load_state_dict(sd)
        feat = {}
        net.backbone[0].projector.register_forward_hook(lambda m, i, o: feat.__setitem__("s", o))
        print(f"distilling from {a.teacher}: copied {n_copied} tensors from the teacher", flush=True)
    if a.eval_only:
        val = ClipDataset(",".join(str(Path(d) / "val") for d in a.data.split(",")), res=a.res, train=False)
        vl = torch.utils.data.DataLoader(val, batch_size=32, shuffle=False, num_workers=6, collate_fn=collate)
        m = evaluate(ema.m.to(dev), vl, dev, a.res, max_batches=10 ** 9)
        print("EVAL", json.dumps({k: round(v, 4) for k, v in m.items()}), flush=True)
        (out / "val_metrics.json").write_text(json.dumps(m, indent=1))
        return
    train = ClipDataset(",".join(str(Path(d) / "train") for d in a.data.split(",")), res=a.res, train=True)
    val = ClipDataset(",".join(str(Path(d) / "val") for d in a.data.split(",")), res=a.res, train=False)
    print("train items", len(train), "val items", len(val), flush=True)
    dl = torch.utils.data.DataLoader(train, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
                                     persistent_workers=True, prefetch_factor=4)
    vl = torch.utils.data.DataLoader(val, batch_size=32, shuffle=False, num_workers=6, collate_fn=collate)
    wd = criterion.weight_dict
    it, t0, log = it0, time.time(), {}
    mean, std = MEAN.to(dev), STD.to(dev)
    best = 1e9
    Q = a.queries
    while it < a.iters:
        for imgs, tgts in dl:
            if it >= a.iters:
                break
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * lr_at(it)
            x = (imgs.to(dev, non_blocking=True).float() - mean) / std
            tg = [{k: v.to(dev) for k, v in t.items() if k in ("labels", "boxes", "keypoints")} for t in tgts]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outp = net(x, tg)
                sl = sym_logits(net)[:, :Q].float()
                # --- symmetric relabelling from the first query group's own predictions
                with torch.no_grad():
                    main0 = {k: outp[k][:, :Q].float() for k in ("pred_logits", "pred_boxes", "pred_keypoints")}
                    idx = criterion.matcher(main0, tg, group_detr=1)
                sym_l, sym_t = [], []
                for b, (src, tgt) in enumerate(idx):
                    if len(src) == 0:
                        continue
                    src, tgt = src.to(dev), tgt.to(dev)
                    s, relabelled, _ = best_symmetry(main0["pred_keypoints"][b, src, :8, :2], tg[b]["keypoints"][tgt])
                    tg[b]["keypoints"][tgt] = relabelled
                    sym_l.append(sl[b, src]); sym_t.append(s)
                ld = criterion(outp, tg)
            loss = sum(ld[k].float() * wd[k] for k in ld if k in wd)
            if teacher is not None:   # imitate the frozen teacher's projector feature map (same 24x24 grid, same width)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tb = teacher.backbone[0]
                    tf = tb.projector(tb.encoder(x))
                loss_feat = sum(F.mse_loss(s_.float() / t_.float().std().clamp(min=1e-3), t_.float() / t_.float().std().clamp(min=1e-3)) for s_, t_ in zip(feat["s"], tf))
                loss = loss + a.distill_weight * loss_feat
                log["feat"] = 0.98 * log.get("feat", loss_feat.item()) + 0.02 * loss_feat.item()
            if sym_l:
                loss_sym = F.cross_entropy(torch.cat(sym_l), torch.cat(sym_t))
                loss = loss + a.sym_weight * loss_sym
                log["sym"] = 0.98 * log.get("sym", loss_sym.item()) + 0.02 * loss_sym.item()
            if not torch.isfinite(loss):
                print("non-finite loss, skipping batch", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            opt.step()
            ema.update(net)
            it += 1
            for k in ("loss_ce", "loss_bbox", "loss_giou", "loss_keypoints_l1", "loss_keypoints_nll", "loss_keypoints_visible"):
                if k in ld:
                    log[k] = 0.98 * log.get(k, ld[k].item()) + 0.02 * ld[k].item()
            log["loss"] = 0.98 * log.get("loss", loss.item()) + 0.02 * loss.item()
            if it % 100 == 0:
                el = time.time() - t0
                print(f"it {it} {(it - it0) / el:.2f} it/s lr {opt.param_groups[0]['lr']:.2e} " + " ".join(f"{k.replace('loss_', '').replace('keypoints_', 'kp_')}={v:.3f}" for k, v in log.items()), flush=True)
            if it % a.eval_every == 0 or it == a.iters:
                m = evaluate(ema.m, vl, dev, a.res)
                print("EVAL", it, json.dumps({k: round(v, 3) for k, v in m.items()}), flush=True)
                torch.save(dict(model=net.state_dict(), ema=ema.m.state_dict(), it=it, cfg=model_cfg(a), metrics=m), out / "last.pt")
                score = m["kp_px_mean"] - 10 * m["sym_acc"]
                if score < best:
                    best = score
                    torch.save(dict(ema=ema.m.state_dict(), cfg=model_cfg(a), it=it, metrics=m), out / "best.pt")
    print("TRAINING DONE", flush=True)


if __name__ == "__main__":
    main()
