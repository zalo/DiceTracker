"""Overlay model predictions (keypoints, covariance-weighted PnP pose wireframes, type and top
value) on dataset clips and write a side-by-side mp4 / contact sheet.

    python -m dicetracker.viz_clip --onnx web/model/model.onnx --data dataset/val --clips 0 3 7 --out out.mp4
"""
from __future__ import annotations

import argparse

import av
import cv2
import numpy as np

from dicetracker import pnp
from dicetracker.dataset import ClipDataset, decode_gop
from dicetracker.dice_geom import DICE_TYPES, all_dice

DICE = all_dice()
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
COL = dict(d4=(255, 90, 90), d6=(90, 220, 90), d8=(90, 160, 255), d10=(255, 200, 60), d12=(230, 110, 255), d20=(80, 240, 240))


def draw(im, dets, K, cam_R, S=2):
    im = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    for d in dets:
        die = DICE[d["kind"]]
        r = pnp.solve_pnp(d["kind"], d["xy"], d["A"], K, d["box"], scale=d.get("scale", 1.0))
        P = die.verts * d.get("scale", 1.0) @ r["R"].T + r["t"]
        uv = P @ K.T; uv = (uv[:, :2] / uv[:, 2:] * S).astype(int)
        c = COL[d["kind"]]
        for f in die.faces:
            cv2.polylines(im, [uv[f]], True, c, 1, cv2.LINE_AA)
        for p in (d["xy"] * S).astype(int):
            cv2.circle(im, tuple(p), 2, (255, 255, 255), -1, cv2.LINE_AA)
        _, _, _, tops = pnp.resolve_identity(d["kind"], r["R"], d["sym_p"], cam_R.T)
        top = max(tops, key=tops.get)
        x, y = int((d["box"][0] - d["box"][2] / 2) * S), int((d["box"][1] - d["box"][3] / 2) * S) - 4
        lab = f"{top} ({tops[top] * 100:.0f}%)"
        cv2.putText(im, lab, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, lab, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c if tops[top] > 0.6 else (160, 160, 160), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True); ap.add_argument("--data", required=True); ap.add_argument("--clips", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="viz.mp4"); ap.add_argument("--sheet", default=None, help="also write a contact sheet jpg (one frame per clip)")
    a = ap.parse_args()
    import onnxruntime as ort
    s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    res = s.get_inputs()[0].shape[-1]
    ds = ClipDataset(a.data, train=False)
    container = av.open(a.out, "w"); stream = None
    sheet = []
    for ci in a.clips:
        sc = ds.sidecar(ci)
        path = str(ds.root / (ds.clips[ci] + ".mp4"))
        for g in range(0, sc.T, 8):
            for off, im in enumerate(decode_gop(path, g)):
                t = g + off
                H, W = im.shape[:2]
                x = ((cv2.resize(im, (res, res), interpolation=cv2.INTER_LINEAR).astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
                d_, l_, k_, s_ = s.run(None, {"input": np.ascontiguousarray(x)})
                dets = pnp.decode(l_[0], d_[0], k_[0], s_[0], W, H)
                out = draw(im, dets, sc.K, sc.cam_R[t])
                out = cv2.resize(out, (1280, 960))
                if stream is None:
                    stream = container.add_stream("libx264", rate=30); stream.width, stream.height, stream.pix_fmt = 1280, 960, "yuv420p"
                    stream.options = {"crf": "20"}
                for pkt in stream.encode(av.VideoFrame.from_ndarray(out, format="rgb24")):
                    container.mux(pkt)
                if t == sc.T - 4:
                    sheet.append(cv2.resize(out, (640, 480)))
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    if a.sheet and sheet:
        n = int(np.ceil(len(sheet) / 3))
        sheet += [np.zeros_like(sheet[0])] * (n * 3 - len(sheet))
        cv2.imwrite(a.sheet, cv2.cvtColor(np.concatenate([np.concatenate(sheet[i * 3:i * 3 + 3], 1) for i in range(n)], 0), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
