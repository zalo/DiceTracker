"""Timing probes for the browser (random weights): candidate backbones and pieces of the current model.

    python -m dicetracker.make_probes         -> web/probes/*.onnx + manifest.json   (read by web/sweep2.html)
"""
import json, os, warnings
from pathlib import Path

import numpy as np
import onnx
import torch

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "web" / "probes"


class Pool(torch.nn.Module):
    """Reduce feature maps to a tiny vector so the read-back is negligible but everything is computed."""
    def __init__(self, m, fn):
        super().__init__(); self.m, self.fn = m, fn

    def forward(self, x):
        f = self.fn(self.m, x)
        f = f if isinstance(f, (list, tuple)) else [f]
        return torch.cat([t.float().flatten(2).mean(-1) if t.dim() == 4 else t.float().mean(1) for t in f], 1)


def save(name, module, res, note, manifest):
    module.eval()
    x = torch.randn(1, 3, res, res)
    p = OUT / f"{name}.onnx"
    with torch.no_grad():
        torch.onnx.export(module, x, str(p), opset_version=17, input_names=["input"], output_names=["out"], dynamo=False, do_constant_folding=True)
    try:
        import onnxsim
        m, ok = onnxsim.simplify(onnx.load(str(p)))
        if ok:
            onnx.save(m, str(p))
    except Exception:
        pass
    import onnxruntime as ort, time
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    xn = x.numpy(); s.run(None, {"input": xn}); t = time.time()
    for _ in range(5):
        s.run(None, {"input": xn})
    params = sum(p_.numel() for p_ in module.parameters()) / 1e6
    manifest.append(dict(name=name, file=p.name, res=res, mb=round(os.path.getsize(p) / 1e6, 1), params_m=round(params, 1), native_ms=round((time.time() - t) / 5 * 1000, 1), note=note))
    print(manifest[-1], flush=True)


def main():
    import timm
    OUT.mkdir(parents=True, exist_ok=True)
    man = []
    # ---- pieces of the current RF-DETR model (random weights, float32)
    from dicetracker.train import build
    from dicetracker.export_onnx import ExportWrap, _select_top_rows_float
    import copy
    for res, vit, tag in [(384, 8, "current size"), (256, 8, "smaller input"), (384, 4, "half the backbone depth")]:
        _, net = build(res=res, vit_layers=vit, queries=20)
        m = copy.deepcopy(net).eval(); m.class_embed._forward_hooks.clear()
        m.class_embed.register_forward_hook(lambda mod, inp, out, m=m: setattr(m, "_hs", inp[0]))
        m.export(); m.transformer.select_top_rows = _select_top_rows_float
        save(f"rfdetr_full_{res}_{vit}L", ExportWrap(m, single_output=True), res, f"full RF-DETR keypoint model, {tag}", man)
        if (res, vit) == (384, 8):
            save("rfdetr_backbone_only_384_8L", Pool(m, lambda mm, x: [s for s in mm.backbone(x)[0]]), res, "ViT-S backbone + projector only (no decoder)", man)
            enc = m.backbone[0].encoder
            save("rfdetr_vit_only_384_8L", Pool(enc, lambda mm, x: list(mm(x))), res, "ViT-S encoder only", man)
    # ---- candidate student backbones (timm, random weights), features at stride 8/16/32, 320 px
    cands = ["mobilenetv4_conv_small", "mobilenetv4_conv_medium", "repvit_m1", "efficientvit_b0", "efficientvit_b1", "fastvit_t8", "convnext_atto",
             "resnet18", "regnety_008", "edgenext_x_small", "efficientformerv2_s0", "mobilenetv3_large_100"]
    for c in cands:
        try:
            net = timm.create_model(c, pretrained=False, features_only=True, out_indices=(-3, -2, -1))
            try:
                from timm.utils.model import reparameterize_model
                net = reparameterize_model(net)
            except Exception:
                pass
            save(f"timm_{c}_320", Pool(net, lambda mm, x: mm(x)), 320, "candidate student backbone (conv / hybrid), 3 feature levels", man)
        except Exception as e:
            print("skip", c, repr(e)[:120], flush=True)
    for c, res in [("vit_tiny_patch16_224", 320), ("vit_small_patch16_224", 320)]:
        try:
            net = timm.create_model(c, pretrained=False, img_size=res, num_classes=0)
            save(f"timm_{c}_{res}", Pool(net, lambda mm, x: mm.forward_features(x)), res, "plain ViT, 12 layers", man)
        except Exception as e:
            print("skip", c, repr(e)[:120], flush=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("total MB", sum(m["mb"] for m in man))


if __name__ == "__main__":
    main()
