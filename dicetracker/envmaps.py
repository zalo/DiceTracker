"""HDRI environment preparation for image-based lighting.

For each equirect HDRI: extract the dominant light as an explicit (shadow-casting) key light,
clamp the remainder for stable specular reflections, and project it to SH9 for diffuse irradiance.
Convention: texture row 0 = straight up (+z), u = phi / 2pi, direction = (sin t cos p, sin t sin p, cos t).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

EXT = Path(os.environ.get("DICE_EXT", "ext"))


def sh_basis(d):
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([0.282095 * np.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x, 1.092548 * x * y, 1.092548 * y * z,
                     0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y)], -1)


def prepare(path: Path) -> dict:
    import cv2
    cache = EXT / "cache" / (path.stem + ".npz")
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
    im = cv2.resize(im, (1024, 512), interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]
    th = (np.arange(H) + 0.5) / H * np.pi
    ph = (np.arange(W) + 0.5) / W * 2 * np.pi
    T, P = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    dw = (np.sin(T) * (np.pi / H) * (2 * np.pi / W)).astype(np.float32)
    lum = im @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mean = float((lum * dw).sum() / dw.sum())
    C = 10.0 * mean
    excess = im * np.clip(1 - C / np.maximum(lum, 1e-6), 0, 1)[..., None]
    base = im - excess
    # dominant light: peak of the blurred excess energy in the upper hemisphere
    e = (excess @ np.array([0.2126, 0.7152, 0.0722], np.float32)) * dw * (d[..., 2] > 0.1)
    eb = cv2.GaussianBlur(e, (0, 0), 12)
    r, c = np.unravel_index(int(eb.argmax()), eb.shape)
    peak = d[r, c]
    near = (d @ peak) > np.cos(np.radians(22))
    w = e * near
    if w.sum() > 0:
        key_dir = (d * w[..., None]).sum((0, 1)); key_dir /= np.linalg.norm(key_dir)
        key_E = (excess * (dw * near)[..., None]).sum((0, 1))            # irradiance at normal incidence
    else:
        key_dir, key_E = np.array([0.3, 0.2, 0.93]), np.zeros(3)
    rest = excess * (~near)[..., None]                                   # other bright lights stay in the map, softened
    base = base + np.minimum(rest, 3 * C)
    Y = sh_basis(d)
    L = np.einsum("hwc,hwk,hw->kc", base, Y, dw)
    A = np.array([np.pi] + [2 * np.pi / 3] * 3 + [np.pi / 4] * 5)[:, None]
    sh = (A * L / np.pi).astype(np.float32)                              # radiance of a white lambertian surface
    up = sh_basis(np.array([0, 0, 1.0])) @ sh + key_E * max(key_dir[2], 0) / np.pi
    out = dict(tex=base.astype(np.float16), sh=sh, key_dir=key_dir.astype(np.float32), key_E=key_E.astype(np.float32),
               up=np.float32(up @ [0.2126, 0.7152, 0.0722]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def list_hdris():
    return sorted((EXT / "hdri").glob("*.hdr"))


def list_pbr():
    return sorted(p for p in (EXT / "pbr").iterdir() if (p / "rough.jpg").exists())


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(prepare, list_hdris()))
    for p, r in zip(list_hdris(), res):
        print(f"{p.stem:34s} up={float(r['up']):.3f} keyE={r['key_E'].round(2)} elev={np.degrees(np.arcsin(r['key_dir'][2])):.0f}")
