"""Download CC0 HDRIs (lighting) and PBR table materials from Poly Haven."""
import json, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(sys.argv[1])
UA = {"User-Agent": "dataset-builder"}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def fetch_hdri(name):
    p = OUT / "hdri" / f"{name}.hdr"
    if not p.exists():
        f = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
        p.write_bytes(get(f["hdri"]["1k"]["hdr"]["url"]))
    return name


def fetch_tex(name):
    d = OUT / "pbr" / name
    if (d / "rough.jpg").exists():
        return name
    f = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
    try:
        urls = dict(diff=f["Diffuse"]["1k"]["jpg"]["url"], nor=f["nor_gl"]["1k"]["jpg"]["url"], rough=f["Rough"]["1k"]["jpg"]["url"])
    except KeyError:
        return None
    d.mkdir(parents=True, exist_ok=True)
    for k, u in urls.items():
        (d / f"{k}.jpg").write_bytes(get(u))
    return name


def _safe(fn, n):
    try:
        return fn(n)
    except Exception as e:
        print('skip', n, repr(e)[:80]); return None


rng = random.Random(0)
h = json.loads(get("https://api.polyhaven.com/assets?t=hdris&c=indoor"))
hn = sorted(h); rng.shuffle(hn)
t = json.loads(get("https://api.polyhaven.com/assets?t=textures"))
want = ("wood", "fabric", "leather", "marble", "plastic", "concrete", "carpet", "paper", "tiles")
tn = sorted(k for k, v in t.items() if any(c in v.get("categories", []) for c in want) and not any(c in v.get("categories", []) for c in ("outdoor", "road", "roofing", "wall", "terrain", "rock")))
rng.shuffle(tn)
with ThreadPoolExecutor(12) as ex:
    a = [r for r in ex.map(lambda n: _safe(fetch_hdri, n), hn[:72]) if r]
    b = [r for r in ex.map(lambda n: _safe(fetch_tex, n), tn[:110]) if r]
print("hdris", len(a), "textures", len(b))
