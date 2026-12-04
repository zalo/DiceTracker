"""Blender (CLI) parametric asset builder.

    blender -b --python dicetracker/blender_build_assets.py -- <out_dir>

Builds
  * dice meshes: every die type x bevel variant, bevelled from the canonical polyhedra in
    assets/dice_spec.json, UV-mapped onto the per-face ink atlas (see make_atlas.py)
  * parametric desk props (mug, books, pencil, cards, dice tray, keyboard, ...) with vertex colours
and writes each as GLB (for three.js) and NPZ triangle soup (for the rasteriser), plus a
manifest (assets/manifest.json) with collider primitives for physics.
"""
import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else ROOT / "assets"
(OUT / "dice").mkdir(parents=True, exist_ok=True)
(OUT / "props").mkdir(parents=True, exist_ok=True)
SPEC = json.loads((ROOT / "assets" / "dice_spec.json").read_text())
BEVELS = {"crisp": 0.035, "soft": 0.09, "round": 0.17}  # bevel width / circumradius


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def new_obj(name, bm, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for p in me.polygons:
        p.use_smooth = smooth
    return ob


def add_weighted_normals(ob):
    m = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
    m.keep_sharp = True
    m.weight = 100


def eval_soup(ob):
    """Triangle soup (pos, normal, uv, color) of the evaluated object, in object space."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = ob.evaluated_get(dg).to_mesh()
    me.calc_loop_triangles()
    n_loops = len(me.loops)
    co = np.zeros(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lv = np.zeros(n_loops, np.int32)
    me.loops.foreach_get("vertex_index", lv)
    nrm = np.zeros(n_loops * 3, np.float32)
    me.corner_normals.foreach_get("vector", nrm)
    nrm = nrm.reshape(-1, 3)
    tri = np.zeros(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri)
    out = dict(pos=co[lv][tri], normal=nrm[tri])
    if me.uv_layers:
        uv = np.zeros(n_loops * 2, np.float32)
        me.uv_layers[0].data.foreach_get("uv", uv)
        out["uv"] = uv.reshape(-1, 2)[tri]
    if me.color_attributes:
        ca = me.color_attributes[0]
        col = np.zeros(len(ca.data) * 4, np.float32)
        ca.data.foreach_get("color", col)
        col = col.reshape(-1, 4)
        out["color"] = (col[tri] if ca.domain == "CORNER" else col[lv][tri])[:, :3]
    return out


def export_glb(ob, path):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True, export_apply=True,
                              export_yup=False, export_normals=True, export_texcoords=True,
                              export_materials="EXPORT", export_colors=True)


# ----------------------------------------------------------------------------- dice
def build_die(kind, bevel_name):
    d = SPEC[kind]
    verts = [Vector(v) for v in d["verts"]]
    bm = bmesh.new()
    bv = [bm.verts.new(v) for v in verts]
    for f in d["faces"]:
        bm.faces.new([bv[i] for i in f])
    bm.normal_update()
    w = BEVELS[bevel_name] * d["radius"]
    bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=w, offset_type="OFFSET", segments=3,
                    profile=0.5, affect="EDGES", clamp_overlap=True)
    bm.normal_update()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    normals = np.array(d["normals"])
    frames = d["face_frames"]
    n, half = d["atlas_n"], d["atlas_half"]
    for face in bm.faces:
        fn = np.array(face.normal)
        fi = int(np.argmax(normals @ fn))
        fr = frames[fi]
        c, right, up = np.array(fr["center"]), np.array(fr["right"]), np.array(fr["up"])
        col, row = fi % n, fi // n
        for loop in face.loops:
            p = np.array(loop.vert.co) - c
            x = p @ right / (2 * half) + 0.5
            y = p @ up / (2 * half) + 0.5
            loop[uv_layer].uv = ((col + x) / n, (row + y) / n)
    ob = new_obj(f"{kind}_{bevel_name}", bm)
    add_weighted_normals(ob)
    mat = bpy.data.materials.new("die")
    mat.use_nodes = True
    ob.data.materials.append(mat)
    return ob


# ----------------------------------------------------------------------------- props
def color_all(bm, rgb, faces=None):
    layer = bm.loops.layers.color.get("Col") or bm.loops.layers.color.new("Col")
    for f in (faces if faces is not None else bm.faces):
        for l in f.loops:
            l[layer] = (*rgb, 1.0)


def add_box(bm, size, loc=(0, 0, 0), rgb=(0.5, 0.5, 0.5), bevel=0.0, rot_z=0.0):
    r = bmesh.ops.create_cube(bm, size=1.0)
    vs = r["verts"]
    bmesh.ops.scale(bm, vec=size, verts=vs)
    faces = list({f for v in vs for f in v.link_faces})
    if bevel > 0:
        edges = list({e for v in vs for e in v.link_edges})
        rb = bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, profile=0.5, affect="EDGES")
        faces = list({f for v in rb["verts"] for f in v.link_faces} | set(f for f in faces if f.is_valid))
        vs = list({v for f in faces for v in f.verts})
    if rot_z:
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(rot_z, 3, "Z"), verts=vs)
    bmesh.ops.translate(bm, vec=loc, verts=vs)
    color_all(bm, rgb, faces)
    return faces


def add_cyl(bm, r1, r2, h, loc=(0, 0, 0), rgb=(0.5, 0.5, 0.5), seg=32, caps=True, rot=None):
    r = bmesh.ops.create_cone(bm, cap_ends=caps, cap_tris=False, segments=seg, radius1=r1, radius2=r2, depth=h)
    vs = r["verts"]
    if rot is not None:
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=rot, verts=vs)
    bmesh.ops.translate(bm, vec=loc, verts=vs)
    faces = list({f for v in vs for f in v.link_faces})
    color_all(bm, rgb, faces)
    return faces


def add_sphere(bm, r, loc, rgb, scale=(1, 1, 1)):
    res = bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=r)
    vs = res["verts"]
    bmesh.ops.scale(bm, vec=scale, verts=vs)
    bmesh.ops.translate(bm, vec=loc, verts=vs)
    color_all(bm, rgb, list({f for v in vs for f in v.link_faces}))


def rnd_color(rng, sat=(0.2, 0.9), val=(0.2, 0.95)):
    import colorsys
    return colorsys.hsv_to_rgb(rng.random(), rng.uniform(*sat), rng.uniform(*val))


def prop_mug(rng):
    bm = bmesh.new()
    r, h = rng.uniform(0.035, 0.045), rng.uniform(0.08, 0.105)
    body = rnd_color(rng)
    add_cyl(bm, r, r * rng.uniform(0.9, 1.05), h, (0, 0, h / 2), body, caps=True)
    add_cyl(bm, r * 0.88, r * 0.9, 0.004, (0, 0, h - 0.0015), tuple(c * 0.25 for c in (0.35, 0.2, 0.1)))  # coffee
    # handle: torus section
    R, t = h * 0.28, 0.006
    for k in range(9):
        a = -math.pi / 2 + math.pi * k / 8
        loc = (r + R * math.cos(a) * 0.9 - 0.004, 0, h * 0.52 + R * math.sin(a))
        add_sphere(bm, t, loc, body, (1, 1.2, 1))
    return bm, [dict(type="cylinder", pos=[0, 0, h / 2], size=[r + 0.002, h / 2]),
                dict(type="box", pos=[r + R * 0.5, 0, h * 0.52], size=[R * 0.55, 0.007, R])]


def prop_books(rng):
    bm = bmesh.new()
    z, cols = 0, []
    n = rng.randint(1, 3)
    w0, d0 = rng.uniform(0.13, 0.19), rng.uniform(0.19, 0.25)
    for i in range(n):
        w, d, t = w0 * rng.uniform(0.85, 1), d0 * rng.uniform(0.85, 1), rng.uniform(0.012, 0.035)
        rz = rng.uniform(-0.15, 0.15)
        c = rnd_color(rng, (0.3, 0.9), (0.15, 0.8))
        add_box(bm, (w, d, t), (0, 0, z + t / 2), c, bevel=0.0015, rot_z=rz)
        add_box(bm, (w - 0.004, d - 0.008, t - 0.005), (0.004, 0, z + t / 2), (0.92, 0.9, 0.82), rot_z=rz)
        z += t
    return bm, [dict(type="box", pos=[0, 0, z / 2], size=[w0 / 2, d0 / 2, z / 2])]


def prop_pencil(rng):
    bm = bmesh.new()
    L, r = rng.uniform(0.12, 0.18), 0.0037
    rot = Matrix.Rotation(math.pi / 2, 3, "Y")
    c = rnd_color(rng, (0.6, 1), (0.6, 1))
    add_cyl(bm, r, r, L, (0, 0, r), c, seg=6, rot=rot)
    add_cyl(bm, 0.0005, r, 0.016, (L / 2 + 0.008, 0, r), (0.85, 0.7, 0.5), seg=6, rot=rot)
    add_cyl(bm, r * 1.05, r * 1.05, 0.012, (-L / 2 - 0.006, 0, r), (0.85, 0.4, 0.45), seg=12, rot=rot)
    return bm, [dict(type="box", pos=[0, 0, r], size=[L / 2 + 0.012, r, r])]


def prop_cards(rng):
    bm = bmesh.new()
    n = rng.randint(1, 5)
    back = rnd_color(rng, (0.5, 0.9), (0.3, 0.8))
    z = 0
    if rng.random() < 0.5:  # a deck
        t = rng.uniform(0.006, 0.02)
        add_box(bm, (0.063, 0.088, t), (0, 0, t / 2), (0.95, 0.95, 0.93), bevel=0.001)
        add_box(bm, (0.057, 0.082, 0.0004), (0, 0, t + 0.0002), back)
        z = t
        ext = (0.032, 0.044)
    else:  # fanned loose cards
        for i in range(n):
            rz = rng.uniform(-0.6, 0.6)
            off = (rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02))
            add_box(bm, (0.063, 0.088, 0.0005), (off[0], off[1], z + 0.0003), (0.96, 0.96, 0.94), rot_z=rz)
            add_box(bm, (0.055, 0.080, 0.0002), (off[0], off[1], z + 0.0007), back if rng.random() < 0.5 else (0.9, 0.88, 0.85), rot_z=rz)
            z += 0.0008
        ext = (0.06, 0.07)
    return bm, [dict(type="box", pos=[0, 0, z / 2], size=[ext[0], ext[1], max(z / 2, 0.0005)])]


def prop_tray(rng):
    bm = bmesh.new()
    w, d, h, t = rng.uniform(0.18, 0.3), rng.uniform(0.18, 0.3), rng.uniform(0.02, 0.04), rng.uniform(0.006, 0.012)
    wall = rnd_color(rng, (0.2, 0.7), (0.15, 0.6))
    felt = rnd_color(rng, (0.3, 0.9), (0.15, 0.6))
    add_box(bm, (w, d, 0.003), (0, 0, 0.0015), felt)
    cols = []
    for sx, sy, sw, sd in [(0, d / 2, w + t, t), (0, -d / 2, w + t, t), (w / 2, 0, t, d + t), (-w / 2, 0, t, d + t)]:
        add_box(bm, (sw, sd, h), (sx, sy, h / 2), wall, bevel=0.0015)
        cols.append(dict(type="box", pos=[sx, sy, h / 2], size=[sw / 2, sd / 2, h / 2]))
    cols.append(dict(type="box", pos=[0, 0, 0.0015], size=[w / 2, d / 2, 0.0015]))
    return bm, cols


def prop_keyboard(rng):
    bm = bmesh.new()
    w, d, h = rng.uniform(0.28, 0.42), rng.uniform(0.11, 0.14), 0.014
    base = (0.08, 0.08, 0.09) if rng.random() < 0.6 else (0.85, 0.85, 0.83)
    key = (0.16, 0.16, 0.18) if base[0] < 0.5 else (0.95, 0.95, 0.93)
    add_box(bm, (w, d, h), (0, 0, h / 2), base, bevel=0.003)
    nx, ny = int(w / 0.019), int(d / 0.02)
    for i in range(nx):
        for j in range(ny):
            x = -w / 2 + 0.012 + i * (w - 0.024) / max(nx - 1, 1)
            y = -d / 2 + 0.013 + j * (d - 0.026) / max(ny - 1, 1)
            add_box(bm, (0.015, 0.015, 0.005), (x, y, h + 0.0025), key)
    return bm, [dict(type="box", pos=[0, 0, (h + 0.005) / 2], size=[w / 2, d / 2, (h + 0.005) / 2])]


def prop_mouse(rng):
    bm = bmesh.new()
    c = rnd_color(rng, (0, 0.5), (0.05, 0.9))
    add_sphere(bm, 1.0, (0, 0, 0.004), c, (0.031, 0.055, 0.03))
    for v in list(bm.verts):
        if v.co.z < 0:
            v.co.z = 0
    return bm, [dict(type="box", pos=[0, 0, 0.015], size=[0.03, 0.053, 0.015])]


def prop_phone(rng):
    bm = bmesh.new()
    w, d, h = rng.uniform(0.068, 0.078), rng.uniform(0.145, 0.165), 0.008
    add_box(bm, (w, d, h), (0, 0, h / 2), rnd_color(rng, (0, 0.6), (0.05, 0.6)), bevel=0.003)
    add_box(bm, (w - 0.006, d - 0.008, 0.0004), (0, 0, h + 0.0002), (0.02, 0.02, 0.03))
    return bm, [dict(type="box", pos=[0, 0, h / 2], size=[w / 2, d / 2, h / 2])]


def prop_plant(rng):
    bm = bmesh.new()
    r, h = rng.uniform(0.035, 0.055), rng.uniform(0.05, 0.08)
    add_cyl(bm, r * 0.75, r, h, (0, 0, h / 2), rnd_color(rng, (0.2, 0.7), (0.4, 0.9)))
    add_cyl(bm, r * 0.93, r * 0.93, 0.003, (0, 0, h - 0.001), (0.12, 0.08, 0.05))
    for _ in range(rng.randint(5, 9)):
        a, rr = rng.uniform(0, 6.28), rng.uniform(0, r * 0.6)
        g = (rng.uniform(0.1, 0.25), rng.uniform(0.35, 0.6), rng.uniform(0.1, 0.25))
        add_sphere(bm, rng.uniform(0.015, 0.03), (rr * math.cos(a), rr * math.sin(a), h + rng.uniform(0.01, 0.05)), g, (1, 1, rng.uniform(0.8, 1.6)))
    return bm, [dict(type="cylinder", pos=[0, 0, h / 2 + 0.02], size=[r, h / 2 + 0.02])]


def prop_coins(rng):
    bm = bmesh.new()
    cols = []
    metal = [(0.83, 0.68, 0.22), (0.75, 0.75, 0.78), (0.72, 0.45, 0.2)]
    for _ in range(rng.randint(1, 3)):
        x, y = rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03)
        r, n = rng.uniform(0.009, 0.014), rng.randint(1, 8)
        c = rng.choice(metal)
        for i in range(n):
            add_cyl(bm, r, r, 0.0018, (x + rng.uniform(-.001, .001), y + rng.uniform(-.001, .001), 0.001 + i * 0.002), tuple(ch * rng.uniform(0.85, 1) for ch in c), seg=24)
        cols.append(dict(type="cylinder", pos=[x, y, n * 0.001], size=[r, n * 0.001]))
    return bm, cols


def prop_figure(rng):
    """Tabletop miniature: base + body + head."""
    bm = bmesh.new()
    c = rnd_color(rng, (0.1, 0.8), (0.3, 0.8))
    add_cyl(bm, 0.0125, 0.0125, 0.003, (0, 0, 0.0015), (0.05, 0.05, 0.05), seg=24)
    add_cyl(bm, 0.007, 0.004, 0.02, (0, 0, 0.013), c, seg=12)
    add_sphere(bm, 0.0045, (0, 0, 0.027), rnd_color(rng, (0.2, 0.6), (0.5, 0.9)))
    add_box(bm, (0.002, 0.002, 0.026), (0.008, 0, 0.018), (0.6, 0.6, 0.65))
    return bm, [dict(type="cylinder", pos=[0, 0, 0.016], size=[0.0125, 0.016])]


def prop_notebook(rng):
    bm = bmesh.new()
    w, d = rng.uniform(0.14, 0.21), rng.uniform(0.2, 0.297)
    t = rng.uniform(0.001, 0.012)
    add_box(bm, (w, d, t), (0, 0, t / 2), (0.96, 0.96, 0.94) if rng.random() < 0.6 else rnd_color(rng))
    for j in range(int(d / 0.012)):  # ruled lines
        add_box(bm, (w * 0.86, 0.0006, 0.0002), (0, -d / 2 + 0.012 + j * 0.012, t + 0.0001), (0.55, 0.65, 0.85))
    return bm, [dict(type="box", pos=[0, 0, t / 2], size=[w / 2, d / 2, t / 2])]


def prop_box(rng):
    bm = bmesh.new()
    w, d, h = rng.uniform(0.05, 0.2), rng.uniform(0.05, 0.2), rng.uniform(0.03, 0.12)
    add_box(bm, (w, d, h), (0, 0, h / 2), rnd_color(rng), bevel=rng.uniform(0.001, 0.006))
    if rng.random() < 0.6:
        add_box(bm, (w * 0.6, d * 0.6, 0.0004), (0, 0, h + 0.0002), rnd_color(rng))
    return bm, [dict(type="box", pos=[0, 0, h / 2], size=[w / 2, d / 2, h / 2])]


def prop_cup(rng):
    """Dice cup / tumbler."""
    bm = bmesh.new()
    r, h = rng.uniform(0.03, 0.04), rng.uniform(0.08, 0.11)
    c = rnd_color(rng, (0.2, 0.8), (0.1, 0.6))
    add_cyl(bm, r * 0.8, r, h, (0, 0, h / 2), c)
    add_cyl(bm, r * 0.9, r * 0.9, 0.002, (0, 0, h), tuple(x * 0.3 for x in c))
    return bm, [dict(type="cylinder", pos=[0, 0, h / 2], size=[r, h / 2])]


PROPS = dict(mug=prop_mug, books=prop_books, pencil=prop_pencil, cards=prop_cards, tray=prop_tray,
             keyboard=prop_keyboard, mouse=prop_mouse, phone=prop_phone, plant=prop_plant, coins=prop_coins,
             figure=prop_figure, notebook=prop_notebook, box=prop_box, cup=prop_cup)
PROP_VARIANTS = 4


def main():
    manifest = dict(dice={}, props={})
    for kind in SPEC:
        for bevel in BEVELS:
            reset()
            ob = build_die(kind, bevel)
            soup = eval_soup(ob)
            name = f"{kind}_{bevel}"
            np.savez_compressed(OUT / "dice" / f"{name}.npz", **soup)
            export_glb(ob, OUT / "dice" / f"{name}.glb")
            manifest["dice"].setdefault(kind, []).append(name)
    for pname, fn in PROPS.items():
        for v in range(PROP_VARIANTS):
            reset()
            rng = random.Random(hash((pname, v)) & 0xFFFF)
            rng = random.Random(f"{pname}{v}")
            bm, colliders = fn(rng)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
            ob = new_obj(f"{pname}_{v}", bm, smooth=pname in ("mug", "mouse", "plant", "cup", "figure", "coins"))
            if ob.data.polygons and ob.data.polygons[0].use_smooth:
                add_weighted_normals(ob)
                ob.modifiers["wn"].keep_sharp = False
                m = ob.modifiers.new("es", "EDGE_SPLIT")
                m.split_angle = math.radians(50)
            mat = bpy.data.materials.new("prop")
            mat.use_nodes = True
            bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            vc = mat.node_tree.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = "Col"
            mat.node_tree.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
            ob.data.materials.append(mat)
            soup = eval_soup(ob)
            name = f"{pname}_{v}"
            np.savez_compressed(OUT / "props" / f"{name}.npz", **soup)
            export_glb(ob, OUT / "props" / f"{name}.glb")
            mn, mx = soup["pos"].reshape(-1, 3).min(0), soup["pos"].reshape(-1, 3).max(0)
            manifest["props"][name] = dict(kind=pname, colliders=colliders, bbox=[mn.tolist(), mx.tolist()])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("ASSETS DONE", len(manifest["props"]), "props")


main()
