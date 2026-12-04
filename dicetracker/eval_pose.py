"""End-to-end evaluation on validation clips: detection -> corners -> weighted PnP -> symmetry head -> pose.

    python -m dicetracker.eval_pose --onnx web/model/model.onnx --data /fast/.../dataset6/val

Reports recall / false positives, corner error (px, after symmetric alignment), translation error,
rotation error modulo cube symmetry (geometry), exact rotation error (geometry + pip identity),
top-face accuracy for dice at rest, and the same with unweighted PnP for comparison.
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from dicetracker import pnp
from dicetracker.dataset import ClipDataset, decode_gop
from dicetracker.dice_geom import all_dice

warnings.filterwarnings("ignore")
DIE = all_dice()["d6"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def preprocess(im, res):
    return np.ascontiguousarray(((cv2.resize(im, (res, res), interpolation=cv2.INTER_LINEAR).astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--stride", type=int, default=8); ap.add_argument("--max-clips", type=int, default=200); ap.add_argument("--thr", type=float, default=0.4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import onnxruntime as ort
    s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    res = s.get_inputs()[0].shape[-1]
    ds = ClipDataset(a.data, res=res, train=False)
    st = defaultdict(list)
    n_fp = n_img = 0
    for ci in range(min(len(ds.clips), a.max_clips)):
        sc = ds.sidecar(ci)
        path = str(ds.root / (ds.clips[ci] + ".mp4"))
        for g in range(0, sc.T, 8):
            frames = decode_gop(path, g)
            for off in range(0, len(frames), a.stride):
                t = g + off
                im = frames[off]
                H, W = im.shape[:2]
                o_ = s.run(None, {"input": preprocess(im, res)})
                if len(o_) == 1:      # dense model (fastdet): one flat map, decoded here exactly as the web worker does
                    from dicetracker import fastdet
                    o_ = fastdet.decode_flat(o_[0], res)
                d_, l_, k_, s_ = o_
                dets = pnp.decode(l_[0], d_[0], k_[0], s_[0], W, H, a.thr)
                n_img += 1
                used = set()
                tn = min(t + 1, sc.T - 1); tp = max(t - 1, 0)
                moving = np.linalg.norm(sc.die_t[tn] - sc.die_t[tp], axis=1) > 3e-4
                for i in np.nonzero(sc.valid[t])[0]:
                    b = sc.box[t, i]; c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); sz = max(b[2] - b[0], b[3] - b[1])
                    best, bd = None, 0.5 * sz
                    for j, d in enumerate(dets):
                        dd = np.linalg.norm(d["box"][:2] - c)
                        if j not in used and dd < bd:
                            best, bd = j, dd
                    st["found"].append(best is not None)
                    st["size"].append(float(sz)); st["moving"].append(bool(moving[i])); st["visfrac"].append(float(sc.visfrac[t, i]))
                    if best is None:
                        for k in ("kp_px", "trans_w", "rotsym_w", "rot_w", "top_w", "trans_u", "rotsym_u", "rot_u", "top_u", "top_conf"):
                            st[k].append(np.nan)
                        continue
                    used.add(best)
                    d = dets[best]
                    gt = sc.kp[t, i, :8]
                    st["kp_px"].append(float(min(np.linalg.norm(d["xy"] - gt[perm], axis=1).mean() for perm in DIE.sym_perms)))
                    R_gt = sc.cam_R[t] @ sc.die_R[t, i]; t_gt = sc.cam_R[t] @ sc.die_t[t, i] + sc.cam_t[t]
                    for name, A in (("w", d["A"]), ("u", np.tile(np.eye(2) * np.abs(np.linalg.det(d["A"])).mean() ** 0.5, (8, 1, 1)))):
                        r = pnp.solve_pnp("d6", d["xy"], A, sc.K, d["box"], scale=float(sc.scale[i]))
                        R_true, k, pk, tops = pnp.resolve_identity("d6", r["R"], d["sym_p"], sc.cam_R[t].T)
                        st[f"trans_{name}"].append(float(np.linalg.norm(r["t"] - t_gt) * 1000))
                        st[f"rotsym_{name}"].append(pnp.rot_err_sym_deg("d6", r["R"], R_gt))
                        st[f"rot_{name}"].append(pnp.rot_err_deg(R_true, R_gt))
                        top = max(tops, key=tops.get)
                        st[f"top_{name}"].append(float(top == DIE.top_value(sc.die_R[t, i])))
                        if name == "w":
                            st["top_conf"].append(tops[top])
                n_fp += len(dets) - len(used)
    A = {k: np.array(v, float) for k, v in st.items()}
    rest = A["moving"] == 0

    def row(mask):
        f = mask & (A["found"] == 1)
        r = dict(n=int(mask.sum()), recall=float(A["found"][mask].mean()), kp_px_med=float(np.nanmedian(A["kp_px"][f])))
        for nm in ("w", "u"):
            r[f"trans_mm_med_{nm}"] = float(np.nanmedian(A[f"trans_{nm}"][f])); r[f"rotsym_med_{nm}"] = float(np.nanmedian(A[f"rotsym_{nm}"][f]))
            r[f"rotsym<5_{nm}"] = float((A[f"rotsym_{nm}"][f] < 5).mean()); r[f"rot<10_{nm}"] = float((A[f"rot_{nm}"][f] < 10).mean())
            r[f"top_acc_{nm}"] = float(np.nanmean(A[f"top_{nm}"][f]))
        conf = f & (A["top_conf"] > 0.8)
        r["top_acc_conf>0.8"] = float(np.nanmean(A["top_w"][conf])) if conf.any() else float("nan"); r["frac_conf>0.8"] = float(conf.sum() / max(f.sum(), 1))
        return {k: round(v, 3) for k, v in r.items()}

    rows = {"all": row(np.ones(len(rest), bool)), "at rest": row(rest), "moving": row(~rest)}
    for lo, hi in ((0, 40), (40, 60), (60, 100), (100, 1e9)):
        rows[f"rest, {lo}-{int(min(hi, 999))}px"] = row(rest & (A["size"] >= lo) & (A["size"] < hi))
    for lo, hi, nm in ((0, 0.5, "under half visible"), (0.5, 0.8, "50-80% visible"), (0.8, 9, "over 80% visible")):
        rows[f"rest, {nm}"] = row(rest & (A["visfrac"] >= lo) & (A["visfrac"] < hi))
    cols = ["n", "recall", "kp_px_med", "trans_mm_med_w", "rotsym_med_w", "rotsym<5_w", "rot<10_w", "top_acc_w", "top_acc_conf>0.8", "frac_conf>0.8", "rotsym<5_u", "top_acc_u"]
    print(f"{'subset':26}" + " ".join(f"{c:>16}" for c in cols))
    for k, r in rows.items():
        print(f"{k:26}" + " ".join(f"{r[c]:>16}" for c in cols))
    rows["false_pos_per_image"] = round(n_fp / max(n_img, 1), 4); rows["images"] = n_img
    print("false positives / image:", rows["false_pos_per_image"], " images:", n_img)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
