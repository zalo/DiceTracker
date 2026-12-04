"""Randomised scene description + MuJoCo throw simulation + label projection."""
from __future__ import annotations

import colorsys
import functools
import json
from pathlib import Path

import mujoco
import numpy as np

from dicetracker.dice_geom import DICE_TYPES, KMAX, all_dice
from dicetracker.renderer import look_at_cv

ASSETS = Path(__file__).resolve().parent.parent / "assets"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text())
STYLES = json.loads((ASSETS / "atlas" / "styles.json").read_text())
DICE = all_dice()
BEVELS = ["crisp", "soft", "round"]
PHYS_DT = 0.001
MIN_VISIBLE = 0.25      # a die is labelled only if at least this fraction of its silhouette is visible


def hsv(rng, s=(0, 1), v=(0, 1), h=None):
    return np.array(colorsys.hsv_to_rgb(rng.random() if h is None else h, rng.uniform(*s), rng.uniform(*v)))


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rand_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


# ----------------------------------------------------------------------------- sampling
def sample_die_material(rng):
    """Traditional pip-dice looks: body / pip colours with strong contrast, glossy plastic finishes."""
    look = rng.choice(["white", "black", "red", "colour", "pastel", "gem", "swirl"], p=[0.3, 0.1, 0.14, 0.18, 0.08, 0.14, 0.06])
    white, black = np.array([0.85, 0.84, 0.8]) * rng.uniform(0.85, 1.05), np.array([0.012, 0.012, 0.014]) * rng.uniform(0.5, 3)
    if look == "white":
        bodyA = white * (np.array([1.0, 0.97, 0.85]) if rng.random() < 0.3 else 1.0)       # white / ivory
        ink = black if rng.random() < 0.85 else hsv(rng, (0.7, 1), (0.25, 0.6), h=rng.choice([0.0, 0.6, 0.35]))
    elif look == "black":
        bodyA, ink = black, white if rng.random() < 0.8 else np.array([0.8, 0.6, 0.15])
    elif look == "red":
        bodyA, ink = hsv(rng, (0.85, 1), (0.35, 0.75), h=rng.uniform(-0.02, 0.03) % 1.0), white
    elif look == "colour":
        bodyA, ink = hsv(rng, (0.6, 1.0), (0.12, 0.65)), white
    elif look == "pastel":
        bodyA, ink = hsv(rng, (0.25, 0.7), (0.7, 0.95)), black
    elif look == "gem":
        bodyA, ink = hsv(rng, (0.75, 1.0), (0.25, 0.7), h=rng.choice([0.0, 0.33, 0.6, 0.12, 0.8, rng.random()])), white
    else:
        bodyA, ink = hsv(rng, (0.5, 1.0), (0.1, 0.5)), white
    mat = dict(bodyA=bodyA, bodyB=np.clip(bodyA * rng.uniform(0.35, 0.75), 0, 1), ink=ink, pattern=0, pfreq=float(rng.uniform(1.0, 4.0)), transl=0.0,
               seed=float(rng.uniform(0, 50)), rough=float(np.exp(rng.uniform(np.log(0.06), np.log(0.45)))), metal=0.0,
               inkgloss=float(rng.uniform(0.25, 0.7)), spec=float(rng.uniform(0.8, 1.3)), pipdepth=float(rng.uniform(0.0003, 0.0009)))
    if look == "gem":
        mat["transl"] = float(rng.uniform(0.5, 1.0)); mat["rough"] = float(rng.uniform(0.04, 0.15))
    elif look == "swirl":
        mat["pattern"] = 1
    return mat


@functools.lru_cache(maxsize=None)
def _env_meta(i):
    from dicetracker import envmaps
    z = np.load(envmaps.EXT / "cache" / (envmaps.list_hdris()[i].stem + ".npz"))
    return z["key_dir"], z["key_E"], float(z["up"])


N_ENV = None


def sample_light(rng, focus):
    """Image-based lighting from a random HDRI (random yaw); its dominant light, or an added lamp, casts the shadows."""
    global N_ENV
    if N_ENV is None:
        from dicetracker import envmaps
        N_ENV = len(envmaps.list_hdris())
    env = int(rng.integers(N_ENV))
    kd, kE, up = _env_meta(env)
    yaw = float(rng.uniform(0, 2 * np.pi))
    envscale = float(rng.uniform(0.8, 1.25) / max(up, 1e-3))
    keypoint = False
    if rng.random() < 0.6 and kE.sum() > 0.05:
        c, s_ = np.cos(-yaw), np.sin(-yaw)
        d = np.array([c * kd[0] - s_ * kd[1], s_ * kd[0] + c * kd[1], max(kd[2], np.sin(np.radians(rng.uniform(9, 20))))])
        d /= np.linalg.norm(d)
        keycol = kE * envscale
        keyvec = d
        soft = float(rng.uniform(2.0, 8.0))
    else:   # a lamp / spot / sun patch on top of a dimmed room
        envscale *= float(rng.uniform(0.2, 0.9))
        el, az = np.radians(rng.uniform(25, 88)), rng.uniform(0, 2 * np.pi)
        d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        temp = rng.uniform(-1, 1)
        keycol = np.array([1 + 0.25 * temp, 1.0, 1 - 0.3 * temp]) * rng.uniform(1.0, 5.0)
        keypoint = bool(rng.random() < 0.5)
        dist = rng.uniform(0.4, 1.2)
        keyvec = (focus + d * dist) if keypoint else d
        if keypoint:
            keycol = keycol * (1 + 2 * dist * dist)
        soft = float(rng.uniform(0.8, 6.0))
    lum = keycol @ [0.2126, 0.7152, 0.0722]
    if lum > 14:
        keycol = keycol * 14 / lum
    nfill = int(rng.choice([0, 0, 1]))
    fillpos = np.array([focus + np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.2, 1.0)]) for _ in range(2)])
    fillcol = np.array([hsv(rng, (0, 0.5), (1, 1)) * rng.uniform(0.3, 2.5) * (i < nfill) for i in range(2)])
    return dict(env=env, yaw=yaw, envscale=envscale, bglod=float(rng.choice([rng.uniform(0, 1.5), rng.uniform(1.5, 5)])), keyvec=keyvec, keypoint=keypoint,
                keycol=keycol, lightsize=float(rng.uniform(0.6, 1.6)), shadow_soft=soft, shadow_strength=float(rng.uniform(0.75, 1.0)), fillpos=fillpos, fillcol=fillcol)


N_PBR = None


def sample_surface(rng, n_tex):
    global N_PBR
    if N_PBR is None:
        from dicetracker import envmaps
        N_PBR = len(envmaps.list_pbr())
    mode = int(rng.choice([6, 0, 2, 3, 4, 5], p=[0.78, 0.05, 0.09, 0.03, 0.02, 0.03]))
    if mode == 2:
        colA = hsv(rng, (0.2, 0.95), (0.03, 0.4)); colB = colA * rng.uniform(0.6, 1.3)
    elif mode == 6:
        colA = np.clip(rng.normal(1.0, 0.08, 3), 0.6, 1.3) * rng.uniform(0.7, 1.15); colB = colA
    else:
        colA = hsv(rng, (0, 0.6), (0.03, 0.8)); colB = hsv(rng, (0, 0.6), (0.03, 0.8)) if rng.random() < 0.5 else colA * rng.uniform(0.5, 0.9)
    d = dict(mode=mode, colA=colA, colB=np.clip(colB, 0, 1.3), scale=float(rng.uniform(0.6, 3.0)), angle=float(rng.uniform(0, 6.28)),
             rough=float(rng.uniform(0.15, 0.9)), seed=float(rng.uniform(0, 100)), tex=int(rng.integers(n_tex)),
             texscale=float(rng.uniform(0.8, 4.0)), spec=float(rng.uniform(0.3, 1.2)), pbr=int(rng.integers(N_PBR)))
    if mode == 6:
        d.update(scale=float(1.0 / rng.uniform(0.3, 1.1)), rough=float(rng.uniform(0.55, 1.25)), spec=float(rng.uniform(0.5, 1.6)))
    return d


def sample_scene(rng, n_tex, W=640, H=480, n_frames=48, fps=30, many=False, tumble=False):
    table = sample_surface(rng, n_tex)
    table.update(half=[rng.uniform(0.3, 0.9), rng.uniform(0.3, 0.7)], center=[0.0, 0.0], height=float(rng.uniform(0.5, 0.9)))
    floor = None
    focus = np.array([rng.uniform(-0.6, 0.6) * table["half"][0], rng.uniform(-0.6, 0.6) * table["half"][1], 0.0])
    # ---- dice set: traditional pip d6
    if many:   # a full handful: 5..12 dice, mean ~8
        n_dice = int(rng.choice([5, 6, 7, 8, 9, 10, 11, 12], p=[0.1, 0.13, 0.15, 0.17, 0.15, 0.13, 0.1, 0.07]))
    else:
        n_dice = int(rng.choice([1, 2, 3, 4, 5, 6, 8], p=[0.14, 0.24, 0.2, 0.15, 0.12, 0.1, 0.05]))
    shared_mat = sample_die_material(rng)
    shared = dict(bevel=rng.choice(BEVELS, p=[0.15, 0.4, 0.45]), style=rng.choice(["pips", "pips_big"], p=[0.7, 0.3]), scale=float(rng.uniform(0.75, 1.25)))
    all_matched = rng.random() < 0.45
    dice = []
    for i in range(n_dice):
        kind = "d6"
        matched = all_matched or rng.random() < 0.3
        scale = shared["scale"] if matched else float(rng.uniform(0.75, 1.25))
        style = shared["style"] if matched else rng.choice(["pips", "pips_big"], p=[0.7, 0.3])
        mat = dict(shared_mat) if matched else sample_die_material(rng)
        bevel = shared["bevel"] if matched else rng.choice(BEVELS, p=[0.15, 0.4, 0.45])
        dice.append(dict(kind=str(kind), mesh=f"{kind}_{bevel}", atlas=f"{kind}_{style}", scale=scale, radius=DICE[kind].radius * scale, mat=mat))
    # ---- props & papers
    props = []
    names = list(MANIFEST["props"])
    for _ in range(int(rng.integers(0, 9))):
        name = str(rng.choice(names))
        for _try in range(10):
            pos = np.array([rng.uniform(-1, 1) * table["half"][0], rng.uniform(-1, 1) * table["half"][1], 0.0])
            if np.linalg.norm(pos - focus) > rng.uniform(0.04, 0.18):
                break
        props.append(dict(name=name, pos=pos, yaw=float(rng.uniform(0, 6.28)), scale=float(rng.uniform(0.85, 1.2)), tint=rng.uniform(0.6, 1.0, 3)))
    tray = False
    if many and rng.random() < 0.55:   # roll the handful into a dice tray: keeps them together and in frame
        tray = True
        props = [p for p in props if np.linalg.norm(p["pos"] - focus) > 0.3]
        props.append(dict(name=f"tray_{int(rng.integers(4))}", pos=focus.copy(), yaw=float(rng.uniform(0, 6.28)), scale=float(rng.uniform(0.9, 1.15)), tint=rng.uniform(0.6, 1.0, 3)))
    papers = []
    for i in range(int(rng.choice([0, 0, 0, 1, 1, 2, 3]))):
        papers.append(dict(tex=int(rng.integers(n_tex)), pos=focus[:2] + rng.uniform(-0.35, 0.35, 2), yaw=float(rng.uniform(0, 6.28)),
                           half=[rng.uniform(0.03, 0.15), rng.uniform(0.03, 0.2)], z=0.0004 * (i + 1), tint=rng.uniform(0.7, 1.0, 3), rough=float(rng.uniform(0.3, 0.9))))
    light = sample_light(rng, focus)
    post = dict(exposure=float(np.exp(rng.uniform(np.log(0.45), np.log(1.5)))), wb=(1 + rng.uniform(-0.1, 0.1), 1.0, 1 + rng.uniform(-0.1, 0.1)),
                blur=float(rng.choice([0.0, rng.uniform(0, 0.9), rng.uniform(0, 2.0)], p=[0.5, 0.42, 0.08])), vignette=float(rng.uniform(0, 0.7)),
                noise=float(rng.choice([rng.uniform(0, 0.015), rng.uniform(0.0, 0.06)], p=[0.75, 0.25])), sat=float(rng.uniform(0.7, 1.15)),
                gamma=float(rng.uniform(0.85, 1.2)), aperture=float(rng.choice([0.0, rng.uniform(0.3, 2.5)], p=[0.35, 0.65])), focus=0.4,
                maxcoc=float(rng.uniform(4, 9)), aorad=float(rng.uniform(0.004, 0.009)), aostr=float(rng.uniform(0.3, 0.8)), fpx=500.0, seed=0.0)
    return dict(W=W, H=H, n_frames=n_frames, fps=fps, table=table, floor=floor, focus=focus, dice=dice, props=props, papers=papers,
                many=many, tray=tray, prop_pbr=int(rng.integers(N_PBR)), prop_texscale=float(rng.uniform(3, 14)), prop_detail=float(rng.uniform(0.2, 0.8)), light=light, post=post, walls=bool(rng.random() < 0.85), prop_rough=float(rng.uniform(0.25, 0.8)), shadow_radius=0.45,
                shutter=float(rng.choice([0.0, rng.uniform(0.05, 0.4), rng.uniform(0.4, 0.8)], p=[0.35, 0.5, 0.15])),
                clip_mode="tumble" if tumble else str(rng.choice(["throw", "drop", "rest"], p=[0.6, 0.15, 0.25])))


# ----------------------------------------------------------------------------- physics
def simulate(scene, rng):
    """Returns pos[S,N,3], quat[S,N,4] sampled every PHYS_DT over the clip duration (+margin)."""
    T = scene["table"]
    fr = f'{rng.uniform(0.25, 0.9):.3f} 0.004 0.0003'
    x = [f'<mujoco><option timestep="{PHYS_DT}" cone="elliptic" impratio="3"/><default><geom condim="6" friction="{fr}" solref="0.002 {rng.uniform(0.25, 0.9):.2f}"/></default><asset>']
    for i, d in enumerate(scene["dice"]):
        v = DICE[d["kind"]].verts * d["scale"]
        x.append(f'<mesh name="m{i}" vertex="{" ".join(f"{c:.6f}" for c in v.ravel())}"/>')
    x.append("</asset><worldbody>")
    x.append(f'<geom type="box" pos="{T["center"][0]} {T["center"][1]} -0.02" size="{T["half"][0]} {T["half"][1]} 0.02"/>')
    x.append(f'<geom type="plane" pos="0 0 {-T["height"]}" size="5 5 0.1"/>')
    if scene.get("walls", True):  # invisible rails keep (most) throws on the table
        hx, hy = T["half"]
        for px, py, sx, sy in [(hx + 0.01, 0, 0.01, hy), (-hx - 0.01, 0, 0.01, hy), (0, hy + 0.01, hx, 0.01), (0, -hy - 0.01, hx, 0.01)]:
            x.append(f'<geom type="box" pos="{px} {py} 1.5" size="{sx} {sy} 1.5"/>')
    for pr in scene["props"]:
        c, s = np.cos(pr["yaw"]), np.sin(pr["yaw"])
        for col in MANIFEST["props"][pr["name"]]["colliders"]:
            p = np.array(col["pos"]) * pr["scale"]
            p = np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]) + pr["pos"]
            size = " ".join(f"{v * pr['scale']:.5f}" for v in col["size"])
            x.append(f'<geom type="{col["type"]}" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" euler="0 0 {pr["yaw"]:.4f}" size="{size}"/>')
    for i, d in enumerate(scene["dice"]):
        x.append(f'<body name="d{i}"><freejoint/><geom type="mesh" mesh="m{i}" density="{rng.uniform(900, 1800):.0f}"/></body>')
    x.append('</worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string("<mujoco><compiler angle=\"radian\"/>" + "".join(x)[len("<mujoco>"):])
    data = mujoco.MjData(model)
    n = len(scene["dice"])
    focus = scene["focus"]
    mode = scene["clip_mode"]
    hx, hy = T["half"][0] - 0.04, T["half"][1] - 0.04

    def inb(p):
        p[0], p[1] = np.clip(p[0], -hx, hx), np.clip(p[1], -hy, hy)
        return p

    for attempt in range(12):   # re-draw the launch state until nothing starts inside a prop, a rail or another die
        mujoco.mj_resetData(model, data)
        az = rng.uniform(0, 2 * np.pi)
        if mode == "throw":
            start = inb(focus + np.array([np.cos(az), np.sin(az), 0]) * rng.uniform(0.1, 0.3) * (0.6 if n > 6 else 1.0))
            speed = rng.uniform(0.3, 1.4) * (0.7 if n > 6 else 1.0)
            if scene.get("tray"):
                start = focus + np.array([np.cos(az), np.sin(az), 0]) * rng.uniform(0.0, 0.05); speed = rng.uniform(0.1, 0.5)
        for i in range(n):
            q = data.qpos[7 * i:7 * i + 7]; v = data.qvel[6 * i:6 * i + 6]
            q[3:] = rand_quat(rng)
            if mode == "throw":
                q[:3] = inb(start + rng.normal(0, 0.02 if scene.get('tray') else 0.03, 3)) + [0, 0, rng.uniform(0.06, 0.15) + 0.028 * i]
                dirv = focus - start; dirv[2] = 0; dirv /= np.linalg.norm(dirv) + 1e-9
                v[:3] = dirv * speed * rng.uniform(0.7, 1.3) + rng.normal(0, 0.12, 3)
                v[3:] = rng.normal(0, rng.uniform(3, 25), 3)
            elif mode == "drop":
                q[:3] = inb(focus + [rng.normal(0, 0.035), rng.normal(0, 0.035), 0]) + [0, 0, rng.uniform(0.05, 0.3) + 0.03 * i]
                v[:3] = rng.normal(0, 0.15, 3); v[3:] = rng.normal(0, 6, 3)
            else:
                q[:3] = inb(focus + [rng.normal(0, 0.045), rng.normal(0, 0.045), 0]) + [0, 0, 0.05 + 0.04 * i]
                v[3:] = rng.normal(0, 3, 3)
        mujoco.mj_forward(model, data)
        if data.ncon == 0 or min(c.dist for c in data.contact) > -0.001:
            break
    else:
        raise RuntimeError("no free launch state")
    dur = scene["n_frames"] / scene["fps"]
    pre = {"throw": rng.uniform(0.0, 0.35), "drop": rng.uniform(0, 0.2), "rest": 2.5, "tumble": 2.5}[mode]
    if mode != "rest" and rng.random() < 0.15:
        pre = rng.uniform(0.6, 1.6)   # clip that starts late: mostly settling / resting
    for _ in range(int(pre / PHYS_DT)):
        mujoco.mj_step(model, data)
    steps = int((dur + 0.1) / PHYS_DT)
    pos, quat = np.zeros((steps, n, 3)), np.zeros((steps, n, 4))
    for s in range(steps):
        qp = data.qpos.reshape(n, 7)
        pos[s], quat[s] = qp[:, :3], qp[:, 3:]
        mujoco.mj_step(model, data)
    if mode == "tumble":
        pos, quat = _tumble(scene, rng, pos, quat)
    if not np.isfinite(pos).all() or np.abs(pos).max() > 3.0 or np.abs(pos[-1, :, :2]).max() > max(T["half"]) + 0.3 or (pos[-1, :, 2].max() > 0.2 and mode != "tumble") \
            or (mode == "rest" and np.linalg.norm(pos[-1, :, :2] - focus[:2], axis=1).max() > 0.35):
        raise RuntimeError("unstable throw")
    return pos, quat


def view_score(scene, renderer, K, cam_R, cam_t, quat, pos):
    """Fraction of in-frame dice that are reasonably visible (>= 40% of their silhouette) from this camera."""
    from scipy.spatial import ConvexHull
    N = len(scene["dice"])
    poses = [(quat_to_R(quat[i]), pos[i]) for i in range(N)]
    ids = renderer.render_ids(cam_R, cam_t, K, poses)
    W, H = scene["W"], scene["H"]
    n_in = n_ok = 0
    for i, d in enumerate(scene["dice"]):
        vc = (DICE[d["kind"]].verts * d["scale"] @ poses[i][0].T + pos[i]) @ cam_R.T + cam_t
        if (vc[:, 2] < 0.02).any():
            continue
        uv = vc @ K.T; uv = uv[:, :2] / uv[:, 2:]
        c = uv.mean(0)
        if not (0 <= c[0] < W and 0 <= c[1] < H):
            continue
        n_in += 1
        n_ok += (ids == i + 1).sum() >= 0.4 * ConvexHull(uv).volume
    return (n_ok / n_in if n_in else 0.0), n_in


def _quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _tumble(scene, rng, pos, quat):
    """Replace some of the (settled) dice by kinematic ones held above the table at arbitrary orientations,
    static or spinning.  Resting dice only ever show 6 x yaw orientations; a die being picked up, rolling over an edge
    or caught mid-tumble can be anywhere in SO(3), and those poses must be seen sharp, not only motion-blurred."""
    n, steps = pos.shape[1], pos.shape[0]
    k = n if rng.random() < 0.35 else int(rng.integers(1, n + 1))
    t = np.arange(steps) * PHYS_DT
    focus = scene["focus"]
    for i in rng.choice(n, size=k, replace=False):
        r = scene["dice"][i]["radius"]
        for _ in range(20):   # keep clear of the dice that stay on the table
            p0 = focus + np.array([rng.normal(0, 0.05), rng.normal(0, 0.05), 0.0]); p0[2] = rng.uniform(1.15 * r, 0.09)
            others = [j for j in range(n) if j != i]
            if not others or np.linalg.norm(pos[-1, others] - p0, axis=1).min() > 2.6 * r:
                break
        vel = rng.normal(0, 0.03, 3) * (rng.random() < 0.6); vel[2] *= 0.3
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        w = 0.0 if rng.random() < 0.4 else float(np.exp(rng.uniform(np.log(0.3), np.log(25.0))))
        q0 = rand_quat(rng)
        pos[:, i] = p0 + t[:, None] * vel
        pos[:, i, 2] = np.maximum(pos[:, i, 2], 1.1 * r)
        ang = w * t
        dq = np.concatenate([np.cos(ang / 2)[:, None], np.sin(ang / 2)[:, None] * axis], 1)
        quat[:, i] = np.array([_quat_mul(dq[s_], q0) for s_ in range(steps)])
    return pos, quat


def sample_camera(scene, rng, pos_final, n_frames, pos_frames=None):
    """Camera intrinsics + per-frame extrinsics looking at where the dice end up."""
    W, H = scene["W"], scene["H"]
    on_table = pos_final[:, 2] > -0.05
    pts = pos_final[on_table] if on_table.any() else scene["focus"][None]
    c = pts.mean(0); c[2] = 0.0
    spread = max(0.03, float(np.linalg.norm(pts[:, :2] - c[:2], axis=1).max()) + 0.02)
    hfov = np.radians(rng.uniform(38, 85))
    f = W / 2 / np.tan(hfov / 2)
    K = np.array([[f, 0, W / 2 + rng.normal(0, 4)], [0, f * rng.uniform(0.99, 1.01), H / 2 + rng.normal(0, 4)], [0, 0, 1]])
    half = min(hfov, 2 * np.arctan(H / 2 / f)) / 2
    dist_fit = spread / np.tan(half) * 1.15
    die_px = np.exp(rng.uniform(np.log(62), np.log(250)))        # target on-screen die size (640 px wide frame)
    dist = float(np.clip(f * 0.026 / die_px, 0.09, 1.5))
    if rng.random() < (0.9 if scene.get('many') else 0.45):   # frame the whole roll, but keep every die readable
        dist = float(min(max(dist, dist_fit * rng.uniform(0.9, 1.2)), f * 0.026 / (48.0 if scene.get('many') else 60.0)))
    el, az = np.radians(rng.uniform(8 if scene.get('clip_mode') == 'tumble' else 20, 89)), rng.uniform(0, 2 * np.pi)
    if dist >= dist_fit * 0.85:
        tgt = c + np.array([rng.normal(0, 0.25), rng.normal(0, 0.25), 0]) * spread
    follow = None
    if dist < dist_fit * 0.85:   # close-up: aim at (and follow) one die, others may be cut by the frame
        follow = int(rng.integers(len(pos_final)))
        tgt = pts[int(rng.integers(len(pts)))] * [1, 1, 0] + np.array([rng.normal(0, 0.2), rng.normal(0, 0.2), 0]) * dist * np.tan(half)
    roll = rng.normal(0, 0.08)
    mode = rng.choice(["static", "handheld", "move"], p=[0.35, 0.4, 0.25])
    t = np.linspace(0, 1, n_frames)
    d_az = rng.uniform(-0.5, 0.5) if mode == "move" else 0.0
    d_dist = rng.uniform(-0.25, 0.25) if mode == "move" else 0.0
    d_el = rng.uniform(-0.2, 0.2) if mode == "move" else 0.0
    amp = rng.uniform(0.001, 0.012) if mode == "handheld" else (0.002 if mode == "move" else 0.0)
    ph, fq = rng.uniform(0, 6.28, (3, 3)), rng.uniform(0.5, 4.0, (3, 3))
    Rs, ts = [], []
    track = None
    if follow is not None and pos_frames is not None and rng.random() < 0.85:
        tr = pos_frames[:, follow] * [1, 1, 0]
        k = int(rng.integers(3, 12))                       # lagging, smoothed operator
        pad = np.concatenate([np.repeat(tr[:1], k, 0), tr])
        track = np.stack([pad[i:i + k + 1].mean(0) for i in range(n_frames)]) - tr[-1]
    for i in range(n_frames):
        if track is not None:
            tgt_i = tgt + track[i]
        else:
            tgt_i = tgt
        e = np.clip(el + d_el * t[i], np.radians(10), np.radians(89.5)); a = az + d_az * t[i]; dd = dist * (1 + d_dist * t[i])
        eye = tgt_i + dd * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        jit = amp * np.sin(ph + fq * 2 * np.pi * t[i] * n_frames / 30).sum(0)
        tj = tgt_i + amp * 0.7 * np.cos(ph + fq * 2 * np.pi * t[i] * n_frames / 30).sum(0)
        R, tt = look_at_cv(eye + jit, tj, roll + (amp * 3 * np.sin(ph[0, 0] + 5 * t[i]) if amp else 0))
        Rs.append(R); ts.append(tt)
    return K, np.array(Rs), np.array(ts), dist


# ----------------------------------------------------------------------------- labels
_ADJ = {}


def _vertex_faces(kind):
    if kind not in _ADJ:
        d = DICE[kind]
        _ADJ[kind] = [[fi for fi, f in enumerate(d.faces) if v in f] for v in range(len(d.verts))]
    return _ADJ[kind]


def project_labels(scene, K, cam_R, cam_t, dice_R, dice_t, ids):
    """Keypoints (px), visibility flags, amodal clipped boxes and validity for one frame."""
    W, H = scene["W"], scene["H"]
    n = len(scene["dice"])
    kp = np.zeros((n, KMAX, 2), np.float32); vis = np.zeros((n, KMAX), np.uint8)
    box = np.zeros((n, 4), np.float32); valid = np.zeros(n, bool); visfrac = np.zeros(n, np.float32)
    campos = -cam_R.T @ cam_t
    for i, d in enumerate(scene["dice"]):
        die = DICE[d["kind"]]
        vw = die.verts * d["scale"] @ dice_R[i].T + dice_t[i]
        vc = vw @ cam_R.T + cam_t
        if (vc[:, 2] < 0.02).any():
            continue
        uv = vc @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        k = len(uv)
        kp[i, :k] = uv
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        nw = die.normals @ dice_R[i].T
        fc = np.array([fr["center"] for fr in die.face_frames]) * d["scale"] @ dice_R[i].T + dice_t[i]
        front = ((campos - fc) * nw).sum(1) > 0
        adj = _vertex_faces(d["kind"])
        mask = ids == i + 1
        npx = int(mask.sum())
        r_px = max(2, int(0.22 * (uv.max(0) - uv.min(0)).max() / 2))
        for j in range(k):
            if not inside[j]:
                continue
            v = 1
            if any(front[f] for f in adj[j]):
                x, y = int(uv[j, 0]), int(uv[j, 1])
                if mask[max(0, y - r_px):y + r_px + 1, max(0, x - r_px):x + r_px + 1].any():
                    v = 2
            vis[i, j] = v
        x0, y0 = np.clip(uv.min(0), 0, [W, H]); x1, y1 = np.clip(uv.max(0), 0, [W, H])
        box[i] = [x0, y0, x1, y1]
        # unoccluded area estimate: convex hull of projected corners
        from scipy.spatial import ConvexHull
        try:
            area = ConvexHull(uv).volume
        except Exception:
            area = 0.0
        visfrac[i] = npx / max(area, 1.0)
        valid[i] = (x1 - x0) >= 5 and (y1 - y0) >= 5 and npx >= max(16, MIN_VISIBLE * area)
    return kp, vis, box, valid, visfrac
