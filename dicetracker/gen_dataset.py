"""Synthetic dataset generator: temporally coherent throw clips -> mp4 + sidecar.

    python -m dicetracker.gen_dataset --out /fast/.../dataset/train --clips 6000 --workers 8

Each clip is  clip_XXXXXX.mp4  (H.264, short GOP for cheap random access) plus
clip_XXXXXX.npz with everything needed to supervise and evaluate:

    K[3,3]                 pinhole intrinsics (pixels), no distortion
    cam_R[T,3,3] cam_t[T,3]   world->camera (OpenCV: x right, y down, z forward)
    die_R[T,N,3,3] die_t[T,N,3]  die->world rigid pose at the centre of the exposure
    kp[T,N,20,2]           projected keypoints (die corners, canonical order) in pixels
    kp_vis[T,N,20]         0 = not in frame / padding, 1 = in frame but occluded, 2 = visible
    box[T,N,4]             amodal box of the die clipped to the image (x0,y0,x1,y1)
    valid[T,N]             die is labelled in this frame (in view, not almost fully occluded)
    visfrac[T,N]           visible pixels / unoccluded silhouette area
    kind[N] scale[N]       die type index into DICE_TYPES, size multiplier
    meta                   JSON string with the full sampled scene description
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return np.round(o, 5).tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def render_clip(renderer, n_tex, seed, out_stem: Path | None, sizes, return_frames=False, n_frames=48, crf=None, many=None, tumble=False):
    import av
    from dicetracker import scene as S
    from dicetracker.dice_geom import DICE_TYPES

    rng = np.random.default_rng(seed)
    W, H = sizes[int(rng.choice(len(sizes), p=[0.7, 0.15, 0.15][:len(sizes)] if len(sizes) == 3 else None))]
    sc = S.sample_scene(rng, n_tex, W, H, n_frames=n_frames, many=bool(seed % 2) if many is None else many, tumble=tumble)
    for _try in range(8):
        try:
            pos, quat = S.simulate(sc, rng)
            break
        except RuntimeError:
            sc["walls"] = True
            if _try >= 2:   # crowded desk: clear the props around the landing zone
                sc["props"] = [p for p in sc["props"] if np.linalg.norm(np.asarray(p["pos"])[:2] - sc["focus"][:2]) > 0.1 * (_try + 1)]
    else:
        raise RuntimeError("could not find a stable throw")
    T, N, fps = sc["n_frames"], len(sc["dice"]), sc["fps"]
    spf = 1.0 / fps / S.PHYS_DT  # physics steps per frame
    mids = [int(round((t + 0.5) * spf)) for t in range(T)]
    sc["focus"] = pos[-1].mean(0) * [1, 1, 0]
    sc["light"] = S.sample_light(rng, sc["focus"])
    renderer.set_scene(sc)
    # line-of-sight check: re-draw the viewpoint until props / tray walls do not hide the dice
    best = None
    for _cam in range(8):
        cand = S.sample_camera(sc, rng, pos[-1], T, pos[mids])
        s_end, n_end = S.view_score(sc, renderer, cand[0], cand[1][-1], cand[2][-1], quat[mids[-1]], pos[mids[-1]])
        s_mid, _ = S.view_score(sc, renderer, cand[0], cand[1][T // 2], cand[2][T // 2], quat[mids[T // 2]], pos[mids[T // 2]])
        score = min(s_end, s_mid + 0.15) + 0.02 * min(n_end, 8)
        if best is None or score > best[0]:
            best = (score, cand)
        if s_end >= 0.9 and s_mid >= 0.75 and n_end >= min(N, 2):
            break
    K, cam_R, cam_t, cam_dist = best[1]
    spf = 1.0 / fps / S.PHYS_DT  # physics steps per frame
    out = dict(K=K.astype(np.float32), cam_R=cam_R.astype(np.float32), cam_t=cam_t.astype(np.float32),
               die_R=np.zeros((T, N, 3, 3), np.float32), die_t=np.zeros((T, N, 3), np.float32), kp=np.zeros((T, N, 20, 2), np.float32),
               kp_vis=np.zeros((T, N, 20), np.uint8), box=np.zeros((T, N, 4), np.float32), valid=np.zeros((T, N), bool),
               visfrac=np.zeros((T, N), np.float32), kind=np.array([DICE_TYPES.index(d["kind"]) for d in sc["dice"]], np.uint8),
               scale=np.array([d["scale"] for d in sc["dice"]], np.float32))
    container = stream = None
    if out_stem is not None:
        container = av.open(str(out_stem) + ".mp4", "w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        crf = int(rng.integers(16, 31)) if crf is None else crf
        stream.options = {"crf": str(crf), "preset": "veryfast", "g": "8", "keyint_min": "8", "sc_threshold": "0", "bf": "0", "threads": "2"}
    frames = []
    f_px = K[0, 0]
    post = dict(sc["post"])
    post["aperture"] *= f_px * 0.012 if False else 1.0
    focus_err = float(rng.normal(1.0, 0.06))
    half_sh = 0.5 * sc["shutter"] * spf
    for t in range(T):
        s_mid = int(round((t + 0.5) * spf))
        # adaptive number of motion-blur sub-samples from the on-screen motion over the shutter
        s0, s1 = int(max(0, s_mid - half_sh)), int(min(len(pos) - 1, s_mid + half_sh))
        zc = np.maximum((pos[s_mid] @ cam_R[t].T + cam_t[t])[:, 2], 0.05)
        ang = 2 * np.arccos(np.clip(np.abs((quat[s0] * quat[s1]).sum(1)), 0, 1))
        rad = np.array([d["radius"] for d in sc["dice"]])
        motion_px = ((np.linalg.norm(pos[s1] - pos[s0], axis=1) + ang * rad) * f_px / zc).max() if N else 0
        n_sub = int(np.clip(np.ceil(motion_px / 2.0), 1, 12)) if s1 > s0 else 1
        subs = np.linspace(s0, s1, n_sub).round().astype(int) if n_sub > 1 else [s_mid]
        samples = [[(S.quat_to_R(quat[s, i]), pos[s, i]) for i in range(N)] for s in subs]
        mid = [(S.quat_to_R(quat[s_mid, i]), pos[s_mid, i]) for i in range(N)]
        if n_sub > 1:
            samples[len(samples) // 2] = mid
        post["seed"] = float(rng.uniform(0, 1000))
        # focus on the dice (with a little focus error); CoC in px = aperture_m * f_px * |1/zf - 1/z|
        zd = (pos[s_mid] @ cam_R[t].T + cam_t[t])[:, 2]
        post["focus"] = float(np.clip(np.median(zd) if N else cam_dist, 0.05, 5.0) * focus_err)
        post["aperture"] = sc["post"]["aperture"] * 0.004 * f_px
        post["fpx"] = float(f_px)
        rgb, ids = renderer.render(cam_R[t], cam_t[t], K, samples, post)
        dR = np.array([m[0] for m in mid]).reshape(N, 3, 3); dt = np.array([m[1] for m in mid]).reshape(N, 3)
        kp, vis, box, valid, vf = S.project_labels(sc, K, cam_R[t], cam_t[t], dR, dt, ids)
        out["die_R"][t], out["die_t"][t], out["kp"][t], out["kp_vis"][t], out["box"][t], out["valid"][t], out["visfrac"][t] = dR, dt, kp, vis, box, valid, vf
        if container is not None:
            fr = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in stream.encode(fr):
                container.mux(pkt)
        if return_frames:
            frames.append(rgb.copy())
    if container is not None:
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
        sc.pop("light", None)
        np.savez_compressed(str(out_stem) + ".npz", meta=json.dumps(_jsonable(dict(W=W, H=H, fps=fps, crf=crf, shutter=sc["shutter"], clip_mode=sc["clip_mode"],
                            dice=[dict(kind=d["kind"], mesh=d["mesh"], atlas=d["atlas"], scale=d["scale"]) for d in sc["dice"]], seed=int(seed)))), **out)
    return (out, frames, sc) if return_frames else T


def worker(wid, seeds, out_dir, sizes, n_frames, q, tumble=False):
    from dicetracker.renderer import Renderer
    from dicetracker.textures import load_all
    tex = load_all()
    r = Renderer(textures=tex)
    for seed in seeds:
        try:
            n = render_clip(r, len(tex), seed, Path(out_dir) / f"clip_{seed:06d}", sizes, n_frames=n_frames, tumble=tumble)
            q.put(n)
        except Exception as e:  # keep going: a degenerate scene should not kill the run
            q.put(0)
            print(f"[worker {wid}] clip {seed} failed: {e!r}", flush=True)
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--tumble", action="store_true", help="every clip has dice held / spinning at arbitrary orientations")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    sizes = [(640, 480), (640, 360), (480, 480)]
    from dicetracker import envmaps
    [envmaps.prepare(p) for p in envmaps.list_hdris()]
    seeds = [s for s in range(a.seed0, a.seed0 + a.clips) if not (Path(a.out) / f"clip_{s:06d}.npz").exists()]
    q = mp.get_context("spawn").Queue()
    procs = [mp.get_context("spawn").Process(target=worker, args=(i, seeds[i::a.workers], a.out, sizes, a.frames, q, a.tumble)) for i in range(a.workers)]
    [p.start() for p in procs]
    done, frames, t0, last = 0, 0, time.time(), time.time()
    while done < a.workers:
        m = q.get()
        if m is None:
            done += 1
            continue
        frames += m
        if time.time() - last > 10:
            last = time.time()
            print(f"{frames} frames, {frames / (time.time() - t0):.0f} fps", flush=True)
    [p.join() for p in procs]
    print(f"DONE {frames} frames in {time.time() - t0:.0f}s = {frames / (time.time() - t0):.0f} fps")


if __name__ == "__main__":
    main()
