# DiceTracker

Real-time 6-DoF tracking of traditional pip dice (d6) from a single camera. A small RF-DETR
keypoint model predicts the 8 corners of every die with a per-corner uncertainty; a
confidence-weighted PnP turns them into a pose; a 24-way "symmetry" head reads the pips to say
which face is which. Trained purely on synthetic throw clips, demonstrated live in three.js.

**Live demo:** https://zalo.github.io/DiceTracker/ (three.js scene, the model runs in your browser through
onnxruntime-web; WebGPU by default, WASM fallback). `?det=fast` selects the small dense detector, `?det=fastm` the medium
one, `?pose=trk` the temporal tracker.

![demo](web/screenshot.png)

**Models** are attached to the [releases](https://github.com/zalo/DiceTracker/releases) (ONNX files and PyTorch
checkpoints). To run the demo locally:

```bash
scripts/fetch_models.sh        # unpacks the ONNX files into web/model, web/model_fast, web/model_fast_m
python3 web/serve.py           # http://localhost:8791/
```

**Symmetry handling.** A cube looks identical under 24 rotations, so "corner 0" is only defined
by the pips. Strictly labelled corners collapse to the die centre whenever pips are unreadable
(we observed exactly this in the first run). Instead the corner loss is taken against the
symmetric relabelling of the ground truth nearest the prediction (the corners are always a valid
cube), and a per-detection head classifies the rotation-group element that maps that labelling to
the true pip numbering: `R_true = R_pnp @ S_k^T`. The top face is read by marginalising over `k`.

```
dicetracker/
  dice_geom.py            canonical dice: corners (= keypoints), faces, numbering, symmetry groups
  make_atlas.py           number / pip ink atlases (6 fonts, 2 pip styles)
  blender_build_assets.py Blender CLI: bevelled dice (3 bevels x 6 types) + 56 parametric desk props -> GLB + NPZ
  textures.py             procedural clutter textures (play-mats, printed pages, cards with digits ...)
  renderer.py             moderngl/EGL rasteriser: HDRI image-based lighting, PCSS shadows, scanned PBR tables,
                          recessed pips, SSAO, dice reflections, motion blur, depth of field, camera post
  scene.py                scene randomisation, MuJoCo throw physics, camera paths, label projection
  gen_dataset.py          clips -> mp4 (H.264, GOP 8) + npz sidecar (poses, intrinsics, keypoints, visibility)
  envmaps.py              HDRI preparation (key-light extraction, SH irradiance); fetch_polyhaven.py downloads the CC0 HDRIs / PBR sets
  dataset.py              training ingestion straight from mp4 + sidecar (GOP-aligned random access)
  train.py                RF-DETR keypoint model (shrunk) + RF-DETR SetCriterion, custom loop
  pnp.py                  covariance-weighted multi-start LM PnP (reference for web/pnp.js)
  eval_pose.py            end-to-end pose evaluation on validation clips
  export_onnx.py          ONNX export + CPU timing + parity check
  viz_clip.py             prediction overlays on clips
  dienet.py               per-die temporal tracker (crop + GRU, 3-D corner losses), closed-loop training and evaluation
  export_dienet.py        tracker ONNX export (fixed track slots, state in / state out)
  fastdet.py              fast dense detector (no transformer decoder): model, training, export, phone timing probes
web/                      three.js + Rapier + onnxruntime-web demo
```

Datasets and training runs are not in the repository (`$D` below is any scratch directory with a few hundred GB free).

## Reproduce

```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt && export PYTHONPATH=$PWD
python dicetracker/dice_geom.py && python -m dicetracker.make_atlas
blender -b --python dicetracker/blender_build_assets.py -- assets
D=/path/to/scratch; export DICE_EXT=$D/ext
python3 -I dicetracker/fetch_polyhaven.py $D/ext && python -m dicetracker.envmaps
python -m dicetracker.gen_dataset --out $D/dataset7/val   --clips 240  --seed0 900000 --workers 10
python -m dicetracker.gen_dataset --out $D/dataset7/train --clips 7000 --seed0 0      --workers 10
python -m dicetracker.train --data $D/dataset7 --out $D/runs/d6v7 --iters 20000 --res 384 --queries 20
python -m dicetracker.export_onnx --ckpt $D/runs/d6v7/best.pt --out web/model
python -m dicetracker.eval_pose --onnx web/model/model.onnx --data $D/dataset7/val
python3 web/serve.py                              # http://localhost:8791/
```

## Results (final model: 384 px input, 8-layer ViT-S backbone, 2 decoder layers, 20 queries, 23 M params)

Validation set: 240 unseen synthetic clips, 1,200 frames, 4,021 labelled dice (`web/model/eval_float32.json`).

| Subset | Dice | Found | Corner err (px, median) | Position err (mm, median) | Rotation err mod symmetry (deg, median) | Top face correct | Top face correct when confident (>80%) |
|---|---|---|---|---|---|---|---|
| all | 4,021 | 98.7% | 1.4 | 5.3 | 3.2 | 85.1% | 97.0% (79% of dice) |
| at rest | 3,420 | 99.2% | 1.3 | 4.9 | 2.9 | 88.7% | 97.4% (84%) |
| moving | 601 | 95.7% | 3.5 | 10.6 | 9.4 | 63.5% | 93.0% (52%) |
| at rest, under 40 px wide | 833 | 98.3% | 1.2 | 8.7 | 4.1 | 75.5% | 92.4% (66%) |
| at rest, 40-60 px | 1,690 | 99.2% | 1.2 | 5.4 | 3.0 | 92.3% | 98.3% (87%) |
| at rest, 60-100 px | 649 | 100% | 1.3 | 3.1 | 2.2 | 94.0% | 99.2% (94%) |
| at rest, over 100 px | 248 | 99.6% | 2.1 | 1.1 | 1.8 | 94.3% | 98.7% (92%) |
| at rest, under half visible | 170 | 84.7% | 5.0 | 19.8 | 7.9 | 37.5% | 66.7% (19%) |
| at rest, 50-80% visible | 279 | 99.6% | 2.2 | 8.0 | 4.3 | 78.4% | 93.8% (70%) |
| at rest, over 80% visible | 2,971 | 100% | 1.2 | 4.5 | 2.7 | 92.2% | 98.0% (88%) |

False positives: 0.025 per image. Full 24-way orientation (symmetry head) accuracy: 73.5%. Position error is almost
entirely along the viewing ray (median 5.3 mm depth vs 0.25 mm sideways; 2.0% of the camera distance); die size is
assumed known. Covariance-weighted PnP is only marginally better than unweighted PnP on this data (71.3% vs 70.5% of
dice under 5 deg). The int8 model (`model_int8.onnx`) scores 1.9 px / 5.8 mm / 85.0% top face on the same set.

Speed (RTX 4090 workstation, Ryzen 9 9950X):

| Runtime | float32 (88 MB) | int8 (33 MB) |
|---|---|---|
| onnxruntime native CPU, 1 / 8 threads | 90 / 25 ms | 65 / 18 ms |
| Browser WASM, 1 / 8 / 16 threads | 514 / 80 / 69 ms | 306 / 55 / 54 ms |
| Browser WebGPU | about 1,500 ms (unusable) | not measured |

WebGPU diagnosis (2026-12-02, `web/diag.html`): on an identical input WASM and WebGPU both match native
onnxruntime to 2e-5 for the float32 model. The stock export was slow on WebGPU because (1) onnxruntime-web
submits a command buffer every 16 kernels and each submit / read-back costs milliseconds of round-trip latency
(about 40 submits per inference), and (2) `TopK` has no WebGPU kernel, forcing a GPU -> CPU -> GPU bounce plus
four separate output read-backs. `model_gpu.onnx` (float one-hot row selection instead of TopK, one concatenated
output) with `vendor/ort/ort.all.batch.mjs` (maxDispatchNumber 16 -> 2048) runs entirely on the GPU: about
1,200 ms -> 86 ms in the test browser, where a single trivial submit + wait already costs about 77 ms, so that
figure is the floor of this virtual-display Chrome, not of the model. The int8 model must not be used on WebGPU:
its integer ops fall back to the CPU (about 10 s per inference) and its detections differ (top scores 0.94 -> 0.89
... 0.44). The demo now forces `model_gpu.onnx` whenever the GPU backend is selected.

Phone-speed student (2026-12-03). On an iPhone (WebGPU) the ViT backbone took 88 of the model's 93 ms, while conv
backbones ran in 4-7 ms, so `train.py --backbone mobilenetv4_conv_medium --no-dual` swaps the encoder for an
ImageNet-pretrained MobileNetV4 (`ConvEncoder`) and keeps the RF-DETR decoder, heads and PnP. Timing probe on the
phone: 16.6 ms (ViT: 93 ms); native CPU 8.6 ms on 4 threads. Trained from scratch it reached 82.0% top-face / 6.6 mm;
distilled from the ViT (`--teacher runs/d6v7/best.pt`: decoder and heads copied from the teacher, MSE on the projector
feature map plus the normal losses, 14k steps) it reaches 85.6% top-face, 72.6% orientation, 6.0 mm, 1.6 px corners,
97.4% of dice found (ViT: 85.1%, 73.5%, 5.3 mm, 1.4 px, 98.7%). The demo serves this model (`web/model/`); the earlier ViT
and undistilled student exports are not published. `web/sweep.html`, `web/sweep2.html` and `web/diag.html` are the on-device
timing pages (the probe graphs are regenerated with `python -m dicetracker.make_probes` and `python -m dicetracker.fastdet probes`).
When served by `web/serve.py` the demo posts a small status record (device, backend, timings, accuracy; no images, no input
events, no IP address; `?telemetry=0` disables it) to `web/telemetry/telemetry.jsonl`, which `python -m dicetracker.telemetry`
summarises. The GitHub Pages copy sends nothing.

Longer student training (2026-12-03, `runs/s_medium384_v9`, served from `web/model/`): the distilled student was
resumed for 40k steps on dataset7 + dataset9 (24k more standard clips) + dataset8/10 (tumbling clips with uniformly
distributed orientations). Same validation set: 88.4% top face (98.4% when confident, 81% of dice), 78.6% full
orientation, 5.0 mm, 1.26 px corners, 2.8 deg, 97.5% found (`web/model/eval_float32.json`; int8 in `eval_int8.json`).

Temporal tracker (`dicetracker/dienet.py`, `export_dienet.py`; UmeTrack-style). Each tracked die gets a 96 px
perspective crop from a virtual camera aimed at its predicted position; MobileNetV4-small + GRU predicts the 8 corners
as heat-maps with relative depth plus a global depth, a 24-way pip reading and a presence score; a differentiable
Procrustes fit gives the pose, and the 3-D corners / fitted pose / acceleration are all in the loss. It is trained in
closed loop (crops cut on the GPU from its own previous estimate). Because no continuous choice of one of the 24
corner labellings exists from the image alone, the previous pose is an input (corner maps + 6-D rotation) and the
target is the true pose in the labelling nearest that prior; the pip head says which labelling it is. The demo's
"Pose from" selector switches between RF-DETR + PnP (default) and the tracker (`?pose=trk`); the detector starts and
restarts tracks. In the browser both sessions must be graph-captured: a plain WebGPU session next to a captured one
leaks GPU memory. `python -m dicetracker.dienet eval --ckpt ... --data .../val` reports closed-loop numbers.

Fast dense detector (2026-12-03, `dicetracker/fastdet.py`, `web/model_fast/` and `web/model_fast_m/`). On the iPhone the
RF-DETR decoder and heads cost 6.5-8 ms whatever the backbone, so a 4x speed-up needs a model without them. `FastDice` is
a MobileNetV4 backbone + FPN with a CenterNet-style head on a stride-8 grid: a centre heat-map, and at each centre cell
the box, 8 corner offsets with 2x2 precision, visibility and the 24-way symmetry reading (same symmetric relabelling and
PnP as before). A stride-4 map of label-free corner evidence (heat, sub-cell offset, precision) lets the decoder snap each
coarse corner onto a detected corner (greedy one-to-one within a quarter of the die edge); this is done in the worker /
`fastdet.decode`, so the graph is ~150 plain conv ops with one flat output. Trained 30k steps on dataset7-10 with feature
distillation from the RF-DETR student (`--teacher`). Same validation set and procedure as above (score threshold 0.35):

| Detector | iPhone WebGPU | Native CPU (4 threads) | Found | Corner err | Position | Rotation mod sym | Top face | False pos / image |
|---|---|---|---|---|---|---|---|---|
| RF-DETR student (`web/model`) | 18.4 ms | 11.2 ms | 97.5% | 1.26 px | 5.0 mm | 2.8 deg | 88.4% | 0.035 |
| Dense, MobileNetV4-medium (`web/model_fast_m`) | 12.5 ms (probe) | 7.2 ms | 97.3% | 1.67 px | 5.3 mm | 3.0 deg | 89.5% | 0.048 |
| Dense, MobileNetV4-small (`web/model_fast`) | 4.8 ms (probe) | 1.8 ms | 96.0% | 2.37 px | 7.6 mm | 4.4 deg | 86.1% | 0.052 |

The iPhone times for the dense models are from random-weight probes of the same graphs (`web/sweep2.html?man=manifest_fast.json`).
What did not work: sampling features at the coarse corners with GridSample (10-15% gain, slow on CPU), offsets in units of the
die size, and a wider head (better corners but +1.7-2.5 ms on the phone). The page's "Detector" selector (`?det=fast|fastm|rfdetr`)
switches models; RF-DETR stays the default (`fastdet export --default` flips it).

Dataset rendering: about 1,000 frames/s with 10 worker processes on one GPU (335,760 frames in 328 s).
In the demo (8 dice, int8, 8 threads) end-to-end tracking ran at 13.8 fps in the test browser.

Known limits: one fixed pip layout; dice size must be known for metric depth; trained only on synthetic
images (never tested on real photographs); translucent dice and heavily occluded dice are the weakest cases.

## Conventions

* World: metres, z up. Camera: OpenCV (x right, y down, z forward), pinhole, no distortion.
* Keypoints are the polyhedron corners in `dice_spec.json` order; their identity is defined
  relative to the printed numbers (our own fixed numbering layout, opposite faces sum to N+1). Other die types (d4-d20) remain in
  `dice_geom.py` / the asset builder, but the trained model and demo cover d6 only.
* ONNX outputs: `dets[Q,4]` (cxcywh, normalised), `labels[Q,2]` (logit 0 = d6), `keypoints[Q,8,8]`
  (x, y normalised; findable; visible; Cholesky factor of the 2x2 precision: log l11, l21, log l22),
  `sym[Q,24]` (logits over `dice_spec.json` d6 `sym_rots`).
* The pip layout (opposite faces sum to 7, fixed handedness and pip orientations) is our own fixed
  convention; a physical die with a different layout would get the right box but a wrong exact rotation.

## Third-party files in this repository

* `web/vendor/three` (three.js, MIT), `web/vendor/rapier` (Rapier, Apache-2.0), `web/vendor/ort` (onnxruntime-web, MIT;
  `ort.all.batch.mjs` is the stock bundle with `maxDispatchNumber` raised from 16 to 2048; the two
  `ort-wasm-simd-threaded*.mjs` loaders take their maximum heap from `ORT_WASM_MAX_PAGES` (the worker sets 1 GB instead of the
  stock 4 GB shared reservation, which iOS Safari runs out of after a few reloads)).
* `web/env/*.hdr` and `web/pbr/*` are CC0 HDRIs and PBR texture sets from Poly Haven.

## License

Apache License 2.0 (see `LICENSE`): the code, the generated assets (dice, props, atlases, textures), the demo and the
released model weights. The third-party files listed above keep their own licences (MIT, Apache-2.0, CC0).
