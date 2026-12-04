"""Render ink-mask atlases (numbers / pips) for every die type and glyph style.

Output: assets/atlas/<kind>_<style>.png  (8-bit, 255 = ink), one square tile per face laid out
as described by Die.face_uv.  Style list is written to assets/atlas/styles.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dicetracker.dice_geom import all_dice

FONTS = {
    "sans": "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "black": "/usr/share/fonts/noto/NotoSans-Black.ttf",
    "lib": "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "serif": "/usr/share/fonts/liberation/LiberationSerif-Bold.ttf",
    "narrow": "/usr/share/fonts/gsfonts/NimbusSansNarrow-Bold.otf",
    "century": "/usr/share/fonts/gsfonts/C059-Bold.otf",
}
TILE = 256
SS = 4  # supersample
DIGIT_SCALE = {"d4": 0.62, "d6": 1.15, "d8": 1.0, "d10": 1.0, "d12": 1.0, "d20": 0.95}  # cap height / inradius


def glyph_image(text: str, font_path: str, cap_px: float, max_w: float, underline: bool) -> Image.Image:
    font = ImageFont.truetype(font_path, 200)
    x0, y0, x1, y1 = font.getbbox(text)
    w, h = x1 - x0, y1 - y0
    pad = 30
    im = Image.new("L", (w + 2 * pad, h + 2 * pad + 40), 0)
    d = ImageDraw.Draw(im)
    d.text((pad - x0, pad - y0), text, fill=255, font=font)
    if underline:
        d.rectangle([pad + w * 0.1, pad + h + 12, pad + w * 0.9, pad + h + 30], fill=255)
    bbox = im.getbbox()
    im = im.crop(bbox)
    s = cap_px / h
    if im.width * s > max_w:
        s = max_w / im.width
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def paste_rot(canvas: Image.Image, g: Image.Image, cx: float, cy: float, angle_deg: float):
    if abs(angle_deg) > 1e-3:
        g = g.rotate(angle_deg, expand=True, resample=Image.BICUBIC)
    x, y = int(round(cx - g.width / 2)), int(round(cy - g.height / 2))
    canvas.paste(Image.fromarray(np.maximum(np.array(canvas.crop((x, y, x + g.width, y + g.height))), np.array(g))), (x, y))


def render(kind: str, style: str) -> Image.Image:
    die = all_dice()[kind]
    n = die.atlas_n
    T = TILE * SS
    px_per_m = T / (2 * die.atlas_half)
    canvas = Image.new("L", (n * T, n * T), 0)
    draw = ImageDraw.Draw(canvas)
    height = np.zeros((n * T, n * T), np.float32)
    has69 = kind in ("d10", "d12", "d20")
    for f, fr in enumerate(die.face_frames):
        col, row = f % n, f // n
        cx, cy = (col + 0.5) * T, canvas.height - (row + 0.5) * T  # image y is down
        inr = fr["inradius"] * px_per_m
        if kind == "d4":
            for vi in die.faces[f]:
                d = die.verts[vi] - fr["center"]
                dx, dy = d @ fr["right"], d @ fr["up"]
                ang = np.degrees(np.arctan2(dy, dx)) - 90  # rotate glyph so its up points at the corner
                g = glyph_image(str(die.vertex_values[vi]), FONTS[style], DIGIT_SCALE[kind] * inr, inr, False)
                k = 0.5
                paste_rot(canvas, g, cx + k * dx * px_per_m, cy - k * dy * px_per_m, ang)
        elif style.startswith("pips"):
            r = inr * (0.21 if style == "pips" else 0.26)
            s = inr * (0.54 if style == "pips" else 0.50)
            v = die.values[f]
            pts = {1: [(0, 0)], 2: [(-1, 1), (1, -1)], 3: [(-1, 1), (0, 0), (1, -1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
                   5: [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)], 6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)]}[v]
            for px, py in pts:
                rr = r * (1.35 if (v == 1 and style == "pips") else 1.0)
                draw.ellipse([cx + px * s - rr, cy - py * s - rr, cx + px * s + rr, cy - py * s + rr], fill=255)
                # height channel: spherical dimple profile (1 at the pip centre)
                x0, y0, R = int(cx + px * s), int(cy - py * s), int(rr * 1.12) + 2
                yy, xx = np.mgrid[y0 - R:y0 + R + 1, x0 - R:x0 + R + 1]
                dd = np.clip(1 - ((xx - x0) ** 2 + (yy - y0) ** 2) / (rr * 1.1) ** 2, 0, 1) ** 0.5
                height[y0 - R:y0 + R + 1, x0 - R:x0 + R + 1] = np.maximum(height[y0 - R:y0 + R + 1, x0 - R:x0 + R + 1], dd)
        else:
            v = die.values[f]
            g = glyph_image(str(v), FONTS[style], DIGIT_SCALE[kind] * inr, 1.45 * inr, has69 and v in (6, 9))
            off = 0.0
            if kind == "d10":
                off = 0.12 * inr  # kite: visual centre sits toward the apex
            paste_rot(canvas, g, cx, cy - off, 0)
    ink = canvas.resize((n * TILE, n * TILE), Image.LANCZOS)
    if not height.any():   # engraved numerals: a blurred copy of the ink mask is a fine height field
        from PIL import ImageFilter
        hgt = ink.filter(ImageFilter.GaussianBlur(1.5))
    else:
        hgt = Image.fromarray((height * 255).astype(np.uint8)).resize((n * TILE, n * TILE), Image.LANCZOS)
    return Image.merge("RGB", [ink, hgt, Image.new("L", ink.size, 0)])   # R = ink mask, G = recess height


def main():
    out = Path(__file__).resolve().parent.parent / "assets" / "atlas"
    out.mkdir(parents=True, exist_ok=True)
    styles = {}
    for kind in all_dice():
        st = list(FONTS)
        if kind == "d6":
            st += ["pips", "pips_big"]
        styles[kind] = st
        for s in st:
            render(kind, s).save(out / f"{kind}_{s}.png")
    (out / "styles.json").write_text(json.dumps(styles))
    print("wrote", sum(len(v) for v in styles.values()), "atlases to", out)


if __name__ == "__main__":
    main()
