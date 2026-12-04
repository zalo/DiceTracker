"""Procedural clutter textures (play-mats, printed pages, maps, cards with numbers...) used for
table surfaces and paper sheets.  Deterministic; cached as JPEG in assets/textures/."""
from __future__ import annotations

import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent.parent / "assets" / "textures"
N_TEX = 72
S = 768
FONTS = ["/usr/share/fonts/noto/NotoSans-Bold.ttf", "/usr/share/fonts/liberation/LiberationSerif-Bold.ttf",
         "/usr/share/fonts/liberation/LiberationMono-Bold.ttf", "/usr/share/fonts/gsfonts/C059-Bold.otf"]


def _col(rng, s=(0.1, 0.9), v=(0.15, 0.95)):
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb(rng.random(), rng.uniform(*s), rng.uniform(*v)))


def _noise(rng, octaves=5):
    out = np.zeros((S, S), np.float32)
    for o in range(octaves):
        n = 4 * 2 ** o
        g = rng.random((n, n)).astype(np.float32)
        out += np.array(Image.fromarray(g).resize((S, S), Image.BICUBIC)) / 2 ** o
    out -= out.min()
    return out / out.max()


def make(i: int) -> Image.Image:
    rng = np.random.default_rng(1000 + i)
    kind = i % 9
    bg = _col(rng, (0.0, 0.6), (0.25, 0.97))
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    if kind == 0:  # square grid mat
        step = int(rng.integers(24, 96)); c = _col(rng)
        for x in range(0, S, step):
            d.line([(x, 0), (x, S)], fill=c, width=int(rng.integers(1, 4))); d.line([(0, x), (S, x)], fill=c, width=int(rng.integers(1, 4)))
    elif kind == 1:  # printed page with text + numbers
        y = 20; ink = _col(rng, (0, 0.5), (0.0, 0.35))
        while y < S - 20:
            fs = int(rng.integers(10, 40)); f = ImageFont.truetype(FONTS[int(rng.integers(len(FONTS)))], fs)
            txt = "".join(rng.choice(list("0123456789  ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz +-d")) for _ in range(int(S / fs * 2.2)))
            d.text((int(rng.integers(10, 60)), y), txt, fill=ink, font=f); y += int(fs * rng.uniform(1.2, 2.2))
    elif kind == 2:  # blobs / map
        n = _noise(rng); a = np.array(im, np.float32); c1, c2 = np.array(_col(rng)), np.array(_col(rng))
        m = (n > 0.5)[..., None]; a = np.where(m, c1, a); a = np.where((np.abs(n - 0.5) < 0.012)[..., None], c2, a)
        im = Image.fromarray(a.astype(np.uint8))
    elif kind == 3:  # stripes
        w = int(rng.integers(8, 80)); c = _col(rng)
        for x in range(-S, 2 * S, 2 * w):
            d.polygon([(x, 0), (x + w, 0), (x + w + S // 2, S), (x + S // 2, S)], fill=c)
    elif kind == 4:  # random shapes
        for _ in range(int(rng.integers(10, 80))):
            x, y, r = rng.integers(0, S), rng.integers(0, S), rng.integers(6, 90)
            (d.ellipse if rng.random() < 0.5 else d.rectangle)([x - r, y - r, x + r, y + r], fill=_col(rng))
    elif kind == 5:  # colourful fbm ("photo"-like)
        a = np.stack([_noise(rng) for _ in range(3)], -1); a = (a * rng.uniform(0.5, 1.0, 3) * 255)
        im = Image.fromarray(a.astype(np.uint8))
    elif kind == 6:  # cards / tokens with big digits and pips: hard negatives for dice faces
        for _ in range(int(rng.integers(8, 40))):
            x, y, r = int(rng.integers(0, S)), int(rng.integers(0, S)), int(rng.integers(18, 70))
            d.rounded_rectangle([x - r, y - r, x + r, y + r], radius=r // 5, fill=_col(rng), outline=_col(rng), width=2)
            if rng.random() < 0.7:
                f = ImageFont.truetype(FONTS[int(rng.integers(len(FONTS)))], int(r * 1.2))
                d.text((x, y), str(int(rng.integers(0, 21))), fill=_col(rng), font=f, anchor="mm")
            else:
                for _ in range(int(rng.integers(1, 7))):
                    px, py = x + rng.integers(-r // 2, r // 2 + 1), y + rng.integers(-r // 2, r // 2 + 1)
                    d.ellipse([px - r // 8, py - r // 8, px + r // 8, py + r // 8], fill=_col(rng))
    elif kind == 7:  # hex-ish dots / polka
        step = int(rng.integers(20, 70)); c = _col(rng); r = step * rng.uniform(0.15, 0.4)
        for yi, y in enumerate(range(0, S + step, step)):
            for x in range(0, S + step, step):
                xx = x + (step // 2 if yi % 2 else 0); d.ellipse([xx - r, y - r, xx + r, y - r + 2 * r], fill=c)
    else:  # plain paper with faint noise
        a = np.array(im, np.float32) * (0.9 + 0.2 * _noise(rng)[..., None]); im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < 0.4:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    return im


def load_all() -> list[np.ndarray]:
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(N_TEX):
        p = OUT / f"tex_{i:03d}.jpg"
        if not p.exists():
            make(i).save(p, quality=90)
        out.append(np.array(Image.open(p).convert("RGB")))
    return out


if __name__ == "__main__":
    print(len(load_all()), "textures")
