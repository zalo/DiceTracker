"""Corner-failure rate by die tilt (0 deg = lying flat on a face) and motion blur.

    python -m dicetracker.tilt_table --onnx web/model/model.onnx --data /fast/.../dataset7/val
"""
import argparse, json, warnings
import numpy as np
warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--onnx", required=True); ap.add_argument("--data", required=True)
    a = ap.parse_args()
    import onnxruntime as ort
    from dicetracker import pnp
    from dicetracker.dataset import ClipDataset, decode_gop
    from dicetracker.eval_pose import preprocess
    from dicetracker.dice_geom import all_dice
    P = all_dice()["d6"].sym_perms
    s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    res = s.get_inputs()[0].shape[-1]
    ds = ClipDataset(a.data, res=res, train=False)
    rows, missed = [], []
    for ci in range(len(ds.clips)):
        sc = ds.sidecar(ci)
        sh = json.loads(str(np.load(ds.paths[ci] + ".npz")["meta"]))["shutter"]
        for g in range(0, sc.T, 8):
            fr = decode_gop(ds.paths[ci] + ".mp4", g)
            for off in (0, 4):
                if off >= len(fr):
                    continue
                t = g + off; im = fr[off]; H, W = im.shape[:2]
                d_, l_, k_, s_ = s.run(None, {"input": preprocess(im, res)})
                dets = pnp.decode(l_[0], d_[0], k_[0], s_[0], W, H, 0.4)
                tn, tp = min(t + 1, sc.T - 1), max(t - 1, 0)
                for i in np.nonzero(sc.valid[t])[0]:
                    if sc.visfrac[t, i] < 0.8:
                        continue
                    b = sc.box[t, i]; c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); sz = max(b[2] - b[0], b[3] - b[1])
                    up = np.abs(sc.die_R[t, i].T @ np.array([0, 0, 1.0])).max(); tilt = np.degrees(np.arccos(min(up, 1)))
                    blur = np.linalg.norm(sc.kp[tn, i, :8] - sc.kp[tp, i, :8], axis=1).mean() / 2 * sh
                    dd = [np.linalg.norm(d["box"][:2] - c) for d in dets]
                    if not dd or min(dd) > 0.5 * sz:
                        missed.append((tilt, blur)); continue
                    d = dets[int(np.argmin(dd))]
                    err = min(np.linalg.norm(d["xy"] - sc.kp[t, i, :8][p], axis=1).mean() for p in P) / sz
                    rows.append((err, tilt, blur))
    R = np.array(rows); E, tilt, blur = R[:, 0], R[:, 1], R[:, 2]; bad = E > 0.10
    M = np.array(missed).reshape(-1, 2)
    print(f"{len(R)} dice matched, {len(M)} missed; overall failure rate (corners off by > 10% of die width) {100 * bad.mean():.1f}%")
    for label, mask, mm in (("sharp (blur < 1 px)", blur < 1, M[:, 1] < 1), ("blurred (1-8 px)", (blur >= 1) & (blur < 8), (M[:, 1] >= 1) & (M[:, 1] < 8))):
        print(label)
        for lo, hi in [(0, 2), (2, 10), (10, 25), (25, 40), (40, 55)]:
            m = mask & (tilt >= lo) & (tilt < hi); nm = int((mm & (M[:, 0] >= lo) & (M[:, 0] < hi)).sum())
            if m.sum():
                print(f"   tilt {lo:2d}-{hi:2d} deg: n={m.sum():5d}  failure rate {100 * bad[m].mean():5.1f}%  median err {np.median(E[m]):.3f}  not detected {100 * nm / (nm + m.sum()):4.1f}%")


if __name__ == "__main__":
    main()
