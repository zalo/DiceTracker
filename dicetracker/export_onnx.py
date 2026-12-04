"""Export a trained checkpoint to ONNX (+ model.json for the web demo) and time it on CPU.

    python -m dicetracker.export_onnx --ckpt runs/d6/best.pt --out web/model

ONNX I/O:  input  [1,3,R,R]  RGB, ImageNet-normalised
           dets   [1,Q,4]    boxes cx,cy,w,h in [0,1]
           labels [1,Q,2]    class logits (column 0 = d6)
           keypoints [1,Q,8,8]  x,y (normalised), findable, visible, log l11, l21, log l22, class-contribution
           sym    [1,Q,24]   logits over the cube rotation group (index into dice_spec.json d6.sym_rots)
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from dicetracker.dataset import KINDS
from dicetracker.dice_geom import NUM_KEYPOINTS

warnings.filterwarnings("ignore")


class ExportWrap(torch.nn.Module):
    def __init__(self, net, single_output=False):
        super().__init__()
        self.net, self.single_output = net, single_output

    def forward(self, x):
        boxes, logits, kps = self.net(x)[:3]
        hs = self.net._hs
        sym = self.net.sym_embed(hs[-1] if hs.dim() == 4 else hs)
        if self.single_output:   # one tensor = one GPU->CPU read-back: [1, Q, 4 + 2 + 8*8 + 24]
            return torch.cat([boxes, logits, kps.flatten(2), sym], -1)
        return boxes, logits, kps, sym


_SEL_K = 1e30     # 3e4 for the float16 export (1e30 overflows to inf there and inf * 0 = NaN)


def _select_top_rows_float(scores, k):
    """Drop-in for rfdetr's ``select_top_rows`` built only from float ops (ReduceMax, Sub, Mul, Clip, MatMul).

    onnxruntime-web's WebGPU backend has no TopK kernel and runs int64 index arithmetic on the CPU, so the stock
    graph bounces GPU -> CPU -> GPU in the middle of the network.  Here the k best rows are picked with a float
    one-hot selection matrix instead: S[b, j, n] = 1 where token n is the j-th best, and rows are S @ rows.
    """
    x, sel = scores, []
    for _ in range(int(k)):
        v = x.max(dim=1, keepdim=True)[0]
        hit = 1.0 - torch.clamp((v - x) * _SEL_K, 0.0, 1.0)     # 1 at the current maximum, 0 elsewhere
        sel.append(hit)
        x = x - hit * _SEL_K
    S = torch.stack(sel, 1)                                      # (B, k, N)
    return lambda rows: torch.matmul(S, rows)


def export(net, res, path, webgpu=False):
    m = copy.deepcopy(net).cpu().eval()
    m.class_embed._forward_hooks.clear()
    m.class_embed.register_forward_hook(lambda mod, inp, out: setattr(m, "_hs", inp[0]))
    m.export()
    x = torch.randn(1, 3, res, res)
    with torch.no_grad():
        ref = ExportWrap(m)(x)
        if webgpu:
            m.transformer.select_top_rows = _select_top_rows_float
            torch.onnx.export(ExportWrap(m, single_output=True), x, str(path), opset_version=17, input_names=["input"], output_names=["out"],
                              dynamo=False, do_constant_folding=True)
        else:
            torch.onnx.export(ExportWrap(m), x, str(path), opset_version=17, input_names=["input"], output_names=["dets", "labels", "keypoints", "sym"],
                              dynamo=False, do_constant_folding=True)
    try:
        import onnx, onnxsim
        mm, ok = onnxsim.simplify(onnx.load(str(path)))
        if ok:
            onnx.save(mm, str(path))
    except Exception as e:
        print("onnxsim skipped:", repr(e)[:200])
    return x.numpy(), [r.numpy() for r in ref]


def split_to_slice(model):
    """Rewrite every Split as Slices: onnxruntime-web has no float16 WebGPU kernel for Split."""
    import onnx
    from onnx import helper, numpy_helper, shape_inference
    model = shape_inference.infer_shapes(model)
    g = model.graph
    init = {i.name: i for i in g.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input) + list(g.output)}
    const = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
    new_nodes, k = [], 0
    for n in g.node:
        if n.op_type != "Split":
            new_nodes.append(n)
            continue
        axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
        if len(n.input) > 1 and n.input[1]:
            sizes = (numpy_helper.to_array(init[n.input[1]]) if n.input[1] in init else const[n.input[1]]).tolist()
        else:
            dim = shapes[n.input[0]][axis]
            sizes = [dim // len(n.output)] * len(n.output)
        start = 0
        for o, sz in zip(n.output, sizes):
            names = []
            for tag, val in (("s", start), ("e", start + sz), ("a", axis)):
                nm = f"_s2s_{k}_{tag}"; g.initializer.append(numpy_helper.from_array(np.array([val], np.int64), nm)); names.append(nm)
            new_nodes.append(helper.make_node("Slice", [n.input[0]] + names, [o], name=f"_s2s_{k}"))
            start += sz; k += 1
    del g.node[:]
    g.node.extend(new_nodes)
    return model


def bench(path, x, threads=(1, 4, 8)):
    import onnxruntime as ort
    out = {}
    for th in threads:
        so = ort.SessionOptions(); so.intra_op_num_threads = th
        s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        for _ in range(5):
            o = s.run(None, {"input": x})
        t = time.time()
        for _ in range(30):
            s.run(None, {"input": x})
        out[th] = (time.time() - t) / 30 * 1000
    return out, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from dicetracker.train import build
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    _, net = build(**cfg)
    net.load_state_dict(ck["ema"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    x, ref = export(net, cfg["res"], out / "model.onnx")
    meta = dict(resolution=cfg["res"], num_queries=cfg["queries"], classes=KINDS, kmax=max(NUM_KEYPOINTS[k] for k in KINDS),
                num_keypoints=[NUM_KEYPOINTS[k] for k in KINDS], num_sym=24, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
                iters=ck.get("it"), metrics=ck.get("metrics"))
    (out / "model.json").write_text(json.dumps(meta, indent=1))
    print("size MB", round((out / "model.onnx").stat().st_size / 1e6, 1))
    times, o = bench(out / "model.onnx", x)
    for th, ms in times.items():
        print(f"onnxruntime CPU threads={th}: {ms:.1f} ms")
    print("parity (max abs diff):", [float(np.abs(a_ - b_).max()) for a_, b_ in zip(o, ref)])
    # WebGPU-friendly variant: no TopK, single concatenated output
    xg, refg = export(net, cfg["res"], out / "model_gpu.onnx", webgpu=True)
    import onnx, onnxruntime as ort, collections
    og = ort.InferenceSession(str(out / "model_gpu.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": xg})[0]
    cat = np.concatenate([refg[0], refg[1], refg[2].reshape(1, refg[2].shape[1], -1), refg[3]], -1)
    ops = collections.Counter(n.op_type for n in onnx.load(str(out / "model_gpu.onnx")).graph.node)
    # float16 variant for WebGPU: float16-safe selection constants, Split -> Slice, float32 I/O kept
    global _SEL_K
    _SEL_K = 3e4
    export(net, cfg["res"], out / "_tmp16.onnx", webgpu=True)
    _SEL_K = 1e30
    from onnxconverter_common import float16
    m16 = float16.convert_float_to_float16(split_to_slice(onnx.load(str(out / "_tmp16.onnx"))), keep_io_types=True)
    onnx.save(m16, str(out / "model_gpu_fp16.onnx")); (out / "_tmp16.onnx").unlink()
    o16 = ort.InferenceSession(str(out / "model_gpu_fp16.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": xg})[0]
    d16 = np.abs(o16 - cat)
    print("model_gpu_fp16.onnx: MB", round((out / "model_gpu_fp16.onnx").stat().st_size / 1e6, 1), "max diff vs float32: boxes %.4f logits %.3f keypoint-xy %.4f sym %.3f nan %d"
          % (d16[..., :4].max(), d16[..., 4:6].max(), d16[..., 6:70].reshape(1, -1, 8, 8)[..., :2].max(), d16[..., 70:].max(), int(np.isnan(o16).sum())),
          "ops:", {k: v for k, v in collections.Counter(n.op_type for n in m16.graph.node).items() if k in ("Split", "Slice", "Cast")})
    print("model_gpu.onnx: output", og.shape, "parity", float(np.abs(og - cat).max()), "TopK nodes:", ops.get("TopK", 0), "int64-index ops:", {k: v for k, v in ops.items() if k in ("ArgMax", "Equal", "GatherElements", "Gather")})


if __name__ == "__main__":
    main()
