"""Export the per-die tracker (dienet.DieNet.step) to ONNX for the web demo.

    python -m dicetracker.export_dienet --ckpt runs/dienet4/last.pt --out web/model

Fixed batch of N track slots.  Inputs: crops [N,3,96,96] (ImageNet-normalised perspective crops), f_v [N] (crop focal
length in pixels), h [N,384] (recurrent state), rp [N,9] (the previous pose's rotation in the crop's virtual camera
frame, row-major: it tells the network which of the 24 corner labellings to continue).  One output `out` [N, 50 + 384]: head output then the new state
(a single tensor = a single GPU read-back).
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

from dicetracker import dienet as dn


class Step(torch.nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, crops, f_v, h, rp):
        pm, r6 = dn.prior_maps(rp.view(-1, 3, 3), f_v)
        o, hn = self.net.step(crops, f_v, h, pm, r6)
        return torch.cat([o, hn], 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--slots", type=int, default=12)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu")
    net = dn.DieNet(ck["backbone"], pretrained=False); net.load_state_dict(ck["model"]); net.eval()
    m = Step(net).eval(); N = a.slots
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(N, 3, dn.S, dn.S, generator=g), torch.rand(N, generator=g) * 800 + 300, torch.randn(N, net.hidden, generator=g) * 0.3,
         torch.linalg.qr(torch.randn(N, 3, 3, generator=g))[0].flatten(1))
    with torch.no_grad():
        ref = m(*x).numpy()                     # before export (the exporter leaves the module in a different state)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); f = out / "tracker.onnx"
    torch.onnx.export(m, x, str(f), input_names=["crops", "f_v", "h", "rp"], output_names=["out"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    feed = {k: v.numpy() for k, v in zip(("crops", "f_v", "h", "rp"), x)}
    y = s.run(None, feed)[0]
    t = time.time(); [s.run(None, feed) for _ in range(20)]; ms = (time.time() - t) / 20 * 1000
    meta = dict(prior=True, slots=N, crop=dn.S, fill=dn.FILL, hidden=net.hidden, nout=50, iters=int(ck.get("it", 0)), ckpt=str(a.ckpt), cpu_ms=ms, parity=float(np.abs(y - ref).max()))
    (out / "tracker.json").write_text(json.dumps(meta, indent=1))
    x[0].numpy().tofile(out / "tracker_test_crops.bin"); x[1].numpy().tofile(out / "tracker_test_fv.bin"); x[2].numpy().tofile(out / "tracker_test_h.bin"); x[3].numpy().tofile(out / "tracker_test_rp.bin"); ref.tofile(out / "tracker_test_ref.bin")
    print(meta, f.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
