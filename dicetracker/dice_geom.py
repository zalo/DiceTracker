"""Canonical dice definitions shared by the asset builder, renderer, trainer, PnP and web demo.

Every die type is a convex polyhedron in its own local frame (metres).  For each type we define

* ``verts``      (V,3)  polyhedron corners -- THESE ARE THE KEYPOINTS, in this exact order
* ``faces``      list of vertex-index loops (CCW seen from outside)
* ``values``     the number printed on each face (d4: the number owned by each *vertex*)
* ``face_frames`` per face: centre, unit normal, in-plane "up" and "right" of the printed glyph
* ``symmetries`` (S,3,3) proper rotations mapping the bare polyhedron onto itself (for
                 symmetry-aware evaluation) and the vertex permutation each one induces

Numbering layout is our own fixed convention (opposite faces sum to N+1, like real dice) and the
model is tied to it: keypoint identity is defined relative to the printed numbers.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

PHI = (1 + 5 ** 0.5) / 2
DICE_TYPES = ["d4", "d6", "d8", "d10", "d12", "d20"]
# nominal circumradius in metres (roughly a standard 16 mm polyhedral set)
NOMINAL_RADIUS = {"d4": 0.0125, "d6": 0.0139, "d8": 0.0125, "d10": 0.0125, "d12": 0.0125, "d20": 0.0130}


def _raw_verts(kind: str) -> np.ndarray:
    if kind == "d4":
        v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    elif kind == "d6":
        v = np.array(list(itertools.product([-1, 1], repeat=3)), float)
    elif kind == "d8":
        v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    elif kind == "d10":
        h = 1.12
        c = h * (1 - np.cos(np.pi / 5)) / (1 + np.cos(np.pi / 5))
        v = [[0, 0, h], [0, 0, -h]]
        for k in range(5):
            a = 2 * np.pi * k / 5
            v.append([np.cos(a), np.sin(a), c])
        for k in range(5):
            a = 2 * np.pi * (k + 0.5) / 5
            v.append([np.cos(a), np.sin(a), -c])
        v = np.array(v, float)
    elif kind == "d12":
        v = [list(p) for p in itertools.product([-1, 1], repeat=3)]
        for a, b in itertools.product([-1, 1], repeat=2):
            v += [[0, a / PHI, b * PHI], [a / PHI, b * PHI, 0], [a * PHI, 0, b / PHI]]
        v = np.array(v, float)
    elif kind == "d20":
        v = []
        for a, b in itertools.product([-1, 1], repeat=2):
            v += [[0, a, b * PHI], [a, b * PHI, 0], [a * PHI, 0, b]]
        v = np.array(v, float)
    else:
        raise ValueError(kind)
    return v / np.linalg.norm(v, axis=1).max()


def _hull_faces(v: np.ndarray) -> list[list[int]]:
    """Merge coplanar hull triangles into CCW polygon loops."""
    hull = ConvexHull(v)
    groups: dict[tuple, set] = {}
    for simplex, eq in zip(hull.simplices, hull.equations):
        key = tuple(np.round(eq[:3], 4))
        groups.setdefault(key, set()).update(int(i) for i in simplex)
    faces = []
    for key, idx in groups.items():
        n = np.array(key)
        idx = sorted(idx)
        c = v[idx].mean(0)
        a = v[idx[0]] - c
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        ang = [np.arctan2((v[i] - c) @ b, (v[i] - c) @ a) for i in idx]
        loop = [i for _, i in sorted(zip(ang, idx))]
        faces.append(loop)
    return faces


def _rotation_group(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All proper rotations mapping vertex set to itself + induced vertex permutations."""
    n = len(v)
    # pick a non-degenerate reference triple
    ref = None
    for tri in itertools.combinations(range(n), 3):
        if abs(np.linalg.det(v[list(tri)])) > 1e-3:
            ref = list(tri)
            break
    A = v[ref].T
    Ainv = np.linalg.inv(A)
    rots, perms = [], []
    for tri in itertools.permutations(range(n), 3):
        R = v[list(tri)].T @ Ainv
        if abs(np.linalg.det(R) - 1) > 1e-6 or np.abs(R @ R.T - np.eye(3)).max() > 1e-6:
            continue
        w = v @ R.T
        d = np.linalg.norm(w[:, None] - v[None], axis=2)
        perm = d.argmin(1)
        if d.min(1).max() > 1e-6:
            continue
        rots.append(R)
        perms.append(perm)
    return np.array(rots), np.array(perms)


class Die:
    def __init__(self, kind: str):
        self.kind = kind
        self.radius = NOMINAL_RADIUS[kind]
        unit = _raw_verts(kind)
        faces = _hull_faces(unit)
        normals = []
        for f in faces:
            c = unit[f].mean(0)
            normals.append(c / np.linalg.norm(c))
        normals = np.array(normals)
        # canonical face order: sort by (-z, angle) of normal so the layout is deterministic
        order = sorted(range(len(faces)), key=lambda i: (-round(normals[i][2], 3), round(np.arctan2(normals[i][1], normals[i][0]) % (2 * np.pi), 3)))
        faces = [faces[i] for i in order]
        normals = normals[order]
        self.unit_verts = unit
        self.verts = unit * self.radius
        self.faces = faces
        self.normals = normals
        nf = len(faces)
        # ---- face values -------------------------------------------------
        if kind == "d4":
            self.vertex_values = [1, 2, 3, 4]
            self.values = [0] * nf  # d4 faces carry 3 numbers each (those of their corners)
            self.sides = 4
        else:
            self.sides = nf
            lo = 0 if kind == "d10" else 1
            values = [None] * nf
            pair_i = 0
            for i in range(nf):
                if values[i] is not None:
                    continue
                j = int(np.argmin(normals @ normals[i]))  # opposite face
                # spread high/low values around: alternate which side of the pair gets the low one
                a, b = lo + pair_i, lo + nf - 1 - pair_i
                if pair_i % 2:
                    a, b = b, a
                values[i], values[j] = a, b
                pair_i += 1
            self.values = values
        # ---- glyph frames ------------------------------------------------
        self.face_frames = []
        for f, n in zip(faces, normals):
            c = self.verts[f].mean(0)
            if kind == "d6":
                tgt = (self.verts[f[0]] + self.verts[f[1]]) / 2  # up -> an edge midpoint
            elif kind == "d10":
                apex = [i for i in f if i < 2][0]
                tgt = self.verts[apex]
            else:
                tgt = self.verts[f[0]]
            up = tgt - c
            up -= n * (up @ n)
            up /= np.linalg.norm(up)
            right = np.cross(up, n)
            def _edge_dist(i):
                a, b = self.verts[f[i]], self.verts[f[(i + 1) % len(f)]]
                return np.linalg.norm(np.cross(b - a, c - a)) / np.linalg.norm(b - a)
            inr = min(_edge_dist(i) for i in range(len(f)))
            ext = max(np.linalg.norm(self.verts[i] - c) for i in f)
            self.face_frames.append(dict(center=c, normal=n, up=up, right=right, inradius=float(inr), extent=float(ext)))
        self.sym_rots, self.sym_perms = _rotation_group(unit)
        # ---- texture atlas layout: one square tile per face ---------------
        self.atlas_n = int(np.ceil(np.sqrt(nf)))
        self.atlas_half = 1.3 * max(fr["extent"] for fr in self.face_frames)  # metres covered by half a tile

    def face_uv(self, f: int, p: np.ndarray) -> np.ndarray:
        """UV (v up, 0..1) of local point(s) p projected into face f's atlas tile."""
        fr = self.face_frames[f]
        d = np.asarray(p) - fr["center"]
        x = d @ fr["right"] / (2 * self.atlas_half) + 0.5
        y = d @ fr["up"] / (2 * self.atlas_half) + 0.5
        col, row = f % self.atlas_n, f // self.atlas_n
        return np.stack([(col + x) / self.atlas_n, (row + y) / self.atlas_n], -1)

    @property
    def num_keypoints(self) -> int:
        return len(self.verts)

    def top_value(self, R: np.ndarray, up=np.array([0, 0, 1.0])) -> int:
        """Rolled value for world-from-die rotation R."""
        if self.kind == "d4":
            return self.vertex_values[int(np.argmax(self.unit_verts @ R.T @ up))]
        return self.values[int(np.argmax(self.normals @ R.T @ up))]

    def to_json(self) -> dict:
        return dict(
            kind=self.kind,
            radius=self.radius,
            verts=self.verts.tolist(),
            faces=self.faces,
            normals=self.normals.tolist(),
            values=self.values,
            vertex_values=getattr(self, "vertex_values", None),
            face_frames=[{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fr.items()} for fr in self.face_frames],
            sym_rots=np.round(self.sym_rots, 9).tolist(),
            sym_perms=self.sym_perms.tolist(),
            atlas_n=self.atlas_n,
            atlas_half=self.atlas_half,
        )


_CACHE: dict[str, Die] = {}


def get_die(kind: str) -> Die:
    if kind not in _CACHE:
        _CACHE[kind] = Die(kind)
    return _CACHE[kind]


ALL = None


def all_dice() -> dict[str, Die]:
    return {k: get_die(k) for k in DICE_TYPES}


NUM_KEYPOINTS = {"d4": 4, "d6": 8, "d8": 6, "d10": 12, "d12": 20, "d20": 12}
KMAX = 20

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "assets" / "dice_spec.json"
    out.parent.mkdir(exist_ok=True)
    spec = {k: d.to_json() for k, d in all_dice().items()}
    out.write_text(json.dumps(spec))
    for k, d in all_dice().items():
        print(k, "V", len(d.verts), "F", len(d.faces), "sym", len(d.sym_rots), "values", d.values, "inr/ext", round(d.face_frames[0]["inradius"] * 1000, 2), round(d.face_frames[0]["extent"] * 1000, 2))
        assert len(d.verts) == NUM_KEYPOINTS[k]
