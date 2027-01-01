"""Сборка тел всех рангов и комплекций: мышцы Curio подгоняются под эталоны MakeHuman.

    git clone --filter=blob:none --no-checkout --depth 1 https://github.com/makehumancommunity/makehuman mh
    cd mh && git checkout HEAD -- makehuman/data/3dobjs makehuman/data/rigs makehuman/data/targets
    python -m curio.tools.fit_bodies mh/makehuman/data          # все 18 тел, около 15 минут на двух ядрах

Пишет figure/data/bodies.npz. Берутся только сетка, морфы и веса костей — они под CC0
(LICENSE.ASSETS.md); код MakeHuman (AGPL) не используется. Морфы — только взрослые (young — 25 лет).

Ход: морфы смешиваются так, чтобы обхваты сошлись с BODIES → эталон переносится на скелет Curio по
весам костей → решатель Гаусса — Ньютона двигает узлы, толщины и радиусы слияния anatomy.MUSCLES,
пока нулевой уровень поля не ляжет на поверхность эталона. Подгонка идёт сразу в двух позах: стойка
эталона и поднятые руки с согнутыми ногами, иначе мышцы верны стоя и разъезжаются в движении.
"""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from .. import _native
from ..figure import anatomy as AN
from ..figure import rig as RG
from ..figure.geom import rot, unit, v3

OUT = Path(__file__).resolve().parent.parent / "figure" / "data" / "bodies.npz"
SRC = Path(".")

# ------------------------------------------------------------------ какие тела нужны
T, S, L = "torso/torso-", "stomach/stomach-tone", "armslegs/"
SEAT, DELT, UPPER = "buttocks/buttocks-volume", L + "upperarm-shoulder-muscle", L + "upperarm-muscle"


def _body(height, macro, local, muscle, fat, heads, **goal):
    return dict(height=height, macro=macro, local=local, muscle=muscle, fat=fat, heads=heads, goal=goal)


def _g(bmi, bust, waist, hip, thigh, calf, upper, ankle, knee, wrist, sh):
    return dict(BMI=bmi, bust=bust, waist=waist, hip=hip, thigh=thigh, calf=calf, upper=upper, ankle=ankle, knee=knee, wrist=wrist, sh=sh)


BODIES = {
    ("m", "medium", 4): _body(176, dict(muscle=0.44, weight=0.62, prop=0.35), {T + "vshape": -0.25, S: -0.5, SEAT: -0.3}, 0.95, 0.34, 7.45, **_g(24.6, 98.5, 88, 99.5, 56.5, 37, 31, 22.8, 37.5, 17.2, 0.212)),
    ("m", "medium", 7): _body(179, dict(muscle=0.6, weight=0.55, prop=0.7), {T + "vshape": 0.1, S: 0.2}, 1.1, 0.18, 7.6, **_g(24.2, 102.5, 82.5, 97.5, 57, 38, 33, 22.6, 37.5, 17.2, 0.222)),
    ("m", "medium", 10): _body(183, dict(muscle=0.8, weight=0.5, prop=0.72), {T + "vshape": 0.3, T + "muscle-pectoral": 0.35, T + "muscle-dorsi": 0.1, S: 0.8, SEAT: 0.55, DELT: 0.3}, 1.35, 0.07, 7.75, **_g(24.8, 109, 80, 97, 58.5, 38.8, 36.5, 22.8, 37.8, 17.4, 0.232)),
    ("m", "slim", 4): _body(177, dict(muscle=0.3, weight=0.3, prop=0.3), {T + "vshape": -0.2, SEAT: -0.4}, 0.75, 0.12, 7.45, **_g(19.3, 87.5, 74.5, 89, 49, 33.5, 25.8, 21.5, 35.3, 16.2, 0.21)),
    ("m", "slim", 10): _body(183, dict(muscle=0.62, weight=0.38, prop=0.7), {T + "vshape": 0.2, T + "muscle-pectoral": 0.15, S: 0.7, DELT: 0.2, SEAT: 0.35}, 1.05, 0.05, 7.75, **_g(21.6, 98, 74.5, 91.5, 53, 36, 31, 22, 36.5, 16.8, 0.225)),
    ("m", "strong", 4): _body(176, dict(muscle=0.72, weight=0.75, prop=0.35), {T + "vshape": -0.1, S: -0.3, UPPER: 0.3}, 1.3, 0.38, 7.45, **_g(28.2, 110, 95, 104, 62, 40, 36.5, 23.8, 39.5, 18, 0.22)),
    ("m", "strong", 10): _body(183, dict(muscle=0.95, weight=0.58, prop=0.8), {T + "vshape": 0.45, T + "muscle-pectoral": 0.6, T + "muscle-dorsi": 0.5, S: 1.0, DELT: 0.6, UPPER: 0.3, SEAT: 0.6}, 1.6, 0.06, 7.75, **_g(27.4, 116, 83.5, 100, 62, 40.5, 39.5, 23.2, 38.8, 17.8, 0.236)),
    ("m", "full", 4): _body(175, dict(muscle=0.38, weight=0.92, prop=0.3), {T + "vshape": -0.35, S: -0.9}, 0.95, 0.85, 7.45, **_g(31.5, 111, 108, 110, 63, 40, 35.5, 24, 41, 18, 0.212)),
    ("m", "full", 10): _body(181, dict(muscle=0.66, weight=0.8, prop=0.65), {T + "vshape": 0.2, T + "muscle-pectoral": 0.2, S: 0.0}, 1.2, 0.42, 7.75, **_g(28.4, 113, 95, 104.5, 62.5, 40.5, 37, 23.6, 39.8, 17.8, 0.228)),
    ("f", "medium", 4): _body(164, dict(muscle=0.4, weight=0.6, prop=0.35, cup=0.5, firm=0.35), {S: -0.2, SEAT: -0.3}, 0.7, 0.45, 7.25, **_g(23.6, 94, 78.5, 100, 58.5, 36.5, 28.5, 21.6, 37, 15.4, 0.188)),
    ("f", "medium", 7): _body(166, dict(muscle=0.5, weight=0.5, prop=0.7, cup=0.53, firm=0.6), {S: 0.1, SEAT: 0.1}, 0.78, 0.3, 7.4, **_g(21.7, 91.5, 69.5, 96, 56, 35.5, 26.8, 20.8, 35.6, 14.8, 0.184)),
    ("f", "medium", 10): _body(170, dict(muscle=0.55, weight=0.45, prop=0.9, cup=0.58, firm=0.85), {S: 0.4, SEAT: 0.6}, 0.85, 0.2, 7.6, **_g(20.2, 92, 64, 94.5, 55.5, 35.4, 25.2, 20.4, 34.6, 14.6, 0.181)),
    ("f", "slim", 4): _body(165, dict(muscle=0.3, weight=0.32, prop=0.3, cup=0.36, firm=0.45), {SEAT: -0.45}, 0.6, 0.2, 7.25, **_g(19, 84, 68, 90, 50.5, 33.4, 24, 20.2, 33.6, 14.6, 0.184)),
    ("f", "slim", 10): _body(170, dict(muscle=0.55, weight=0.38, prop=1.0, cup=0.46, firm=0.85), {S: 0.4, SEAT: 0.2}, 0.78, 0.15, 7.6, **_g(19.3, 88.5, 64, 91.3, 53.5, 34.6, 24.2, 20.2, 34, 14.4, 0.18)),
    ("f", "strong", 4): _body(164, dict(muscle=0.65, weight=0.65, prop=0.35, cup=0.45, firm=0.5), {S: 0.0}, 0.95, 0.4, 7.25, **_g(25.2, 96.5, 80, 101.5, 60.5, 38, 30.5, 22, 37.8, 15.8, 0.196)),
    ("f", "strong", 10): _body(169, dict(muscle=0.72, weight=0.5, prop=0.9, cup=0.5, firm=0.9), {S: 0.6, SEAT: 0.5}, 1.05, 0.14, 7.6, **_g(21.9, 92.5, 66, 95, 57, 36.4, 27.4, 20.8, 35.6, 15, 0.198)),
    ("f", "full", 4): _body(163, dict(muscle=0.35, weight=0.9, prop=0.3, cup=0.68, firm=0.3), {S: -0.1}, 0.7, 0.85, 7.25, **_g(29.0, 107, 91, 112, 65, 39.5, 33.5, 23, 40.5, 16.2, 0.19)),
    ("f", "full", 10): _body(168, dict(muscle=0.5, weight=0.72, prop=0.9, cup=0.7, firm=0.7), {S: 0.1, SEAT: 0.45}, 0.78, 0.5, 7.6, **_g(25.0, 101.5, 73.5, 105, 61.5, 37.4, 29.5, 21.4, 37.5, 15.2, 0.186)),
}  # fmt: skip


def lumbar(key):
    """Поясничный прогиб сверх эталона, см: растёт с рангом (у женщин сильнее — Lewis и др., 2015)."""
    return {"m": 0.35, "f": 1.1}[key[0]] * (key[2] - 4) / 6


# ------------------------------------------------------------------ эталон
@lru_cache(1)
def _mesh():
    v, groups, g = [], {}, None
    for line in open(SRC / "3dobjs/base.obj"):
        p = line.split()
        if p and p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p and p[0] == "g":
            g = p[1]
        elif p and p[0] == "f":
            groups.setdefault(g, []).append([int(x.split("/")[0]) - 1 for x in p[1:]])
    tri = [t for q in groups["body"] for t in ([q[:3], [q[0], q[2], q[3]]] if len(q) == 4 and q[3] != q[0] else [q[:3]])]
    joints = {k[6:]: np.unique(sum(f, [])) for k, f in groups.items() if k and k.startswith("joint-")}
    return np.array(v), np.array(tri), joints


@lru_cache(None)
def _target(name):
    path = SRC / "targets" / f"{name}.target"
    if not path.exists():
        return None
    rows = [r for r in (ln.split() for ln in open(path)) if len(r) == 4 and r[0][0] != "#"]
    return np.array([int(r[0]) for r in rows], int), np.array([[float(x) for x in r[1:]] for r in rows]).reshape(-1, 3)


def _three(x, lo, mid, hi):
    return {lo: max(0, 1 - 2 * x), mid: 1 - abs(2 * x - 1), hi: max(0, 2 * x - 1)}


def _macro(sex, muscle=0.5, weight=0.5, prop=0.5, cup=0.5, firm=0.5):
    s, out = {"m": "male", "f": "female"}[sex], {}

    def add(n, w):
        if abs(w) > 1e-6:
            out[n] = out.get(n, 0) + w

    add(f"macrodetails/caucasian-{s}-young", 1)
    for (m, a), (w, b) in itertools.product(_three(muscle, "minmuscle", "averagemuscle", "maxmuscle").items(), _three(weight, "minweight", "averageweight", "maxweight").items()):
        k, tail = a * b, f"{s}-young-{m}-{w}"
        add(f"macrodetails/universal-{tail}", k)
        for p, q in _three(prop, "uncommonproportions", "", "idealproportions").items():
            if p:
                add(f"macrodetails/proportions/{tail}-{p}", k * q)
        if sex == "f":
            for (c, x), (f, y) in itertools.product(_three(cup, "mincup", "averagecup", "maxcup").items(), _three(firm, "minfirmness", "averagefirmness", "maxfirmness").items()):
                add(f"breast/{tail}-{c}-{f}", k * x * y)
    return out


def _local(name, x):
    """Местный морф от −1 до 1; руки и ноги — обе стороны сразу."""
    s = "incr" if x > 0 else "decr"
    sides = [f"{L}{q}-{name[len(L):]}-{s}" for q in "rl"] if name.startswith(L) else [f"{name}-{s}"]
    return {n: abs(x) for n in sides}


def make(sex, macro, local, height):
    """Эталон в осях Curio (x вправо, y вперёд, z вверх), см: (вершины, треугольники, суставы)."""
    v, tri, J = _mesh()
    ws = _macro(sex, **macro)
    for n, x in local.items():
        for k, w in _local(n, x).items() if abs(x) > 1e-4 else ():
            ws[k] = ws.get(k, 0) + w
    v = v.copy()
    for n, w in ws.items():
        t = _target(n)
        if t is not None:
            v[t[0]] += w * t[1]
    q = np.stack([-v[:, 0], v[:, 2], v[:, 1]], 1)
    body = np.unique(tri)
    q[:, 2] -= q[body, 2].min()
    k = height / q[body, 2].max()
    return q * k, tri, {n: q[i].mean(0) * k for n, i in J.items()}


# ------------------------------------------------------------------ мерки эталона
def loops(v, tri, z):
    """Срез сетки на высоте z: список контуров."""
    d = v[:, 2] - z
    pos = d > 0
    t = tri[pos[tri].any(1) & ~pos[tri].all(1)]
    if len(t) < 3:
        return []
    edges = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = t[:, a], t[:, b]
        edges.append(np.where(pos[i] != pos[j], np.minimum(i, j).astype(np.int64) * len(v) + np.maximum(i, j), -1))
    edges = np.sort(np.stack(edges, 1), 1)[:, 1:]
    key, inv = np.unique(edges, return_inverse=True)
    inv = inv.reshape(edges.shape)
    n, lab = connected_components(coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(key),) * 2), directed=False)
    i, j = key // len(v), key % len(v)
    P = (v[i] + (v[j] - v[i]) * (d[i] / (d[i] - d[j]))[:, None])[:, :2]
    return [P[lab == k] for k in range(n) if (lab == k).sum() > 4]


def _girth(P):
    q = P[ConvexHull(P).vertices]
    return float(np.linalg.norm(q - np.roll(q, 1, 0), axis=1).sum())


def tape(v, tri, J):
    """Обхваты эталона, см, и ИМТ по объёму сетки."""
    H, hz, sz = v[np.unique(tri), 2].max(), J["l-upper-leg"][2], J["l-shoulder"][2]
    zs = np.linspace(hz - 0.05 * H, sz - 0.03 * H, 46)
    t, g, clear = (zs - hz) / (sz - hz), [], []
    for z in zs:
        Q = loops(v, tri, z)
        mid = [q for q in Q if abs(q[:, 0].mean()) < 3]
        P = max(mid or [np.concatenate([q for q in Q if abs(q[:, 0].mean()) < 14])], key=len)
        clear.append(np.abs(P[:, 0]).max() < 0.127 * H)  # выше подмышек рука слита с торсом
        g.append(_girth(P))
    g, clear = np.array(g), np.array(clear)
    hi = np.nonzero(clear & (t > 0.5))[0]
    chest = (np.arange(len(t)) <= (hi.max() if len(hi) else len(t) - 1)) & (t > 0.55)

    def limb(a, b, f0, f1, pick):
        d = unit(J[b] - J[a])
        e1 = unit(np.cross(d, (0, 1, 0)))
        out = []
        for f in np.linspace(f0, f1, 7):
            q = (v - (J[a] + (J[b] - J[a]) * f)) @ np.stack([e1, np.cross(d, e1), d], 1)
            Q = [p for p in loops(q, tri[(np.abs(q[:, 2]) < 8)[tri].all(1)], 0.0) if np.linalg.norm(p.mean(0)) < 7]
            if Q:
                out.append(_girth(min(Q, key=lambda p: np.linalg.norm(p.mean(0)))))
        return pick(out)

    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    kg = abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6) / 1000 * 1.02
    return dict(BMI=kg / (H / 100) ** 2, bust=g[chest].max(), waist=g[(t > 0.2) & (t < 0.62)].min(), hip=g[t < 0.22].max(), thigh=limb("r-upper-leg", "r-knee", 0.24, 0.45, max),
                knee=limb("r-knee", "r-ankle", -0.02, 0.03, min), calf=limb("r-knee", "r-ankle", 0.15, 0.45, max), ankle=limb("r-knee", "r-ankle", 0.8, 0.97, min),
                upper=limb("r-shoulder", "r-elbow", 0.4, 0.75, max), wrist=limb("r-elbow", "r-hand", 0.85, 0.99, min), sh=(J["r-shoulder"][0] - J["l-shoulder"][0]) / H)  # fmt: skip


M = "measure/measure-"
# Чем решатель догоняет мерки: морф, предел, обычный разброс. Больше предела морф уродует сетку.
KNOBS = ((L + "upperleg-fat", 0.5, 0.3), (M + "waist-circ", 1.5, 0.8), (M + "hips-circ", 1.4, 0.8), (M + "bust-circ", 1.3, 0.8), (M + "underbust-circ", 1.0, 0.6),
         (M + "shoulder-dist", 1.0, 0.8), (M + "thigh-circ", 0.7, 0.45), (M + "calf-circ", 0.7, 0.45), (M + "upperarm-circ", 0.6, 0.35), (M + "ankle-circ", 1.1, 0.7),
         (M + "knee-circ", 0.5, 0.3), (M + "wrist-circ", 1.1, 0.7))  # fmt: skip
TOL = dict(BMI=0.6, bust=0.8, waist=0.6, hip=0.7, thigh=0.8, calf=0.6, upper=0.6, ankle=0.4, knee=0.6, wrist=0.3, sh=0.003)


@lru_cache(None)
def reference(key):
    """Эталон, у которого обхваты сошлись с целями BODIES."""
    b = BODIES[key]
    cap, sd = np.r_[1, [k[1] for k in KNOBS]], np.r_[0.3, [k[2] for k in KNOBS]]
    x0 = np.r_[b["macro"]["weight"], np.zeros(len(KNOBS))]

    def shape(x):
        local = dict(b["local"])
        for (n, _, _), q in zip(KNOBS, x[1:]):
            local[n] = local.get(n, 0) + float(q)
        return make(key[0], dict(b["macro"], weight=float(x[0])), local, b["height"])

    def miss(x):
        r = tape(*shape(x))
        return np.r_[[(r[k] - g) / TOL[k] for k, g in b["goal"].items()], 0.45 * (x - x0) / sd]

    lo, hi = np.r_[0, -cap[1:]], cap
    x, e, mu = x0.copy(), miss(x0), 1e-2
    for _ in range(9):
        J = np.empty((len(e), len(x)))
        for i in range(len(x)):
            h = 0.12 if i else 0.05
            h = -h if x[i] + h > hi[i] else h
            y = x.copy()
            y[i] += h
            J[:, i] = (miss(y) - e) / h
        A = J.T @ J
        for _ in range(5):
            y = np.clip(x - np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-6), J.T @ e), lo, hi)
            e2 = miss(y)
            if e2 @ e2 < e @ e:
                break
            mu *= 6
        else:
            break
        done = e @ e - e2 @ e2 < 1e-3 * (e @ e)
        x, e, mu = y, e2, max(mu / 4, 1e-4)
        if done:
            break
    return shape(x)


# ------------------------------------------------------------------ перенос на скелет Curio
BONES = {"U": ("upperarm",), "F": ("lowerarm",), "H": ("wrist", "finger", "metacarpal"), "T": ("upperleg",), "S": ("lowerleg",), "O": ("foot", "toe"), "G": ("shoulder01", "clavicle"),
         "C": ("head", "jaw", "eye", "levator", "oculi", "orbic", "oris", "risor", "special", "tongue")}  # fmt: skip
ZONE = {"trunk": 0, "arm": 1, "leg": 3, "foot": 5}  # номера правых зон в anatomy.ZONES


@lru_cache(1)
def _weights():
    """Доли костей по вершинам: буква части и сторона; B — туловище, C — голова."""
    n = len(_mesh()[0])
    out = {a + s: np.zeros(n) for a in "UFHTSOG" for s in "RL"} | {"C": np.zeros(n), "B": np.zeros(n)}
    for bone, rows in json.load(open(SRC / "rigs/default_weights.mhw"))["weights"].items():
        k = next((a for a, p in BONES.items() if bone.startswith(p)), "B")
        k += bone[-1] if k not in "BC" else ""
        out[k][[int(r[0]) for r in rows]] += [float(r[1]) for r in rows]
    total = np.maximum(sum(out.values()), 1e-9)
    return {k: w / total for k, w in out.items()}


SOCKET = 0.797  # высота плечевого сустава: акромион у взрослых — около 0,82 роста (Drillis, Contini, 1966)
ACROMION = {"m": 0.024, "f": 0.021}  # верх плеча над центром сустава, доля роста


def _tip(b):
    """Насколько верх плеча выше центра сустава, см: кость, дельта и жир."""
    return (ACROMION[b.sex] + 0.004 * (b.muscle - 1) + 0.004 * b.fat) * b.height


def build_of(key, J):
    b, H = BODIES[key], BODIES[key]["height"]
    m = key[0] == "m"
    return RG.Build(height=H, heads=b["heads"], legs=float(J["r-upper-leg"][2] / H), shoulders=float((J["r-shoulder"][0] - J["l-shoulder"][0]) / 2 / H),
                    hips=float((J["r-upper-leg"][0] - J["l-upper-leg"][0]) / 2 / H), hand=0.108 if m else 0.106, foot=0.150 if m else 0.144, arms=0.97, slope=1 - 1.47 / b["heads"] - SOCKET, sex=key[0],
                    name="man" if m else "woman", muscle=b["muscle"], fat=b["fat"], form=key)  # fmt: skip


def _second(rig):
    """Вторая поза: руки в стороны, бёдра, колени и локти согнуты — не больше, чем честно
    переносит линейный скиннинг эталона."""
    p = RG.Pose(root=(0, 0, rig.rest["pelvis"][2]))
    for n in RG.SIDES:
        p.set(f"shoulder.{n}", out=78, forward=14).set(f"elbow.{n}", bend=45)
        p.set(f"hip.{n}", flex=46, out=6).set(f"knee.{n}", bend=52)
    return rig.solve(p)


def _carry(q, n, a, b):
    """Точки и нормали из позы a в позу b по весам костей."""
    Fa, Fb = AN.Frames(a), AN.Frames(b)
    lead = {"U": "arm:.5", "F": "fore:.5", "H": "fore:1", "T": "thigh:.5", "S": "shin", "O": "foot", "G": "scap"}
    out, m = np.zeros_like(q), np.zeros_like(n)
    for k, w in _weights().items():
        name, side = lead.get(k[0], "chest") if len(k) == 2 else "chest", "r" if k[-1] == "R" else "l"
        (pa, Ra), (pb, Rb) = Fa(name, side), Fb(name, side)
        R = (Rb @ Ra.T).T
        out += w[:, None] * (pb + (q - pa) @ R)
        m += w[:, None] * (n @ R)
    return out, m


def _seat(key):
    """Эталон на скелете Curio в своей же стойке: (build, rig, поза, вершины, нормали, площади, суставы)."""
    v, tri, J = reference(key)
    b = build_of(key, J)
    rig, H, hh = RG.Rig(b), b.height, b.head_h
    y0 = (J["r-upper-leg"][1] + J["l-upper-leg"][1]) / 2
    # Осанка: эталон чуть завален вперёд. Плечи — над тазом, череп — туда, где он у Curio.
    u = np.unique(tri)
    skull = u[np.abs(v[u, 2] - 0.955 * H) < 0.008 * H]
    d1 = J["r-shoulder"][1] - y0 + 0.06 * hh
    d2 = (v[skull, 1].max() + v[skull, 1].min()) / 2 - y0 + 0.09 * hh

    def fix(q):
        z = q[..., 2]
        lean = np.interp(z, (0, J["r-upper-leg"][2], J["r-shoulder"][2], 0.9 * H, H), (0, 0, d1, d2, d2))
        curve = lumbar(key) * (np.exp(-(((z - 0.605 * H) / (0.045 * H)) ** 2)) - 0.55 * np.exp(-(((z - 0.515 * H) / (0.035 * H)) ** 2)))
        return q - np.stack([0 * z, y0 + lean - curve, 0 * z], -1)

    v, J = fix(v), {k: fix(q) for k, q in J.items()}
    pose = RG.Pose(root=(0, 0, rig.rest["pelvis"][2]))
    deg = lambda a, c: float(np.degrees(np.arctan2(a, c)))  # noqa: E731
    for n, s in RG.SIDES.items():
        q = {k: J[f"{n}-{k}"] for k in ("shoulder", "elbow", "hand", "finger-2-1", "finger-5-1", "ankle", "foot-1")}
        d, f = unit(q["elbow"] - q["shoulder"]), unit(q["hand"] - q["elbow"])
        a = dict(forward=deg(d[1], -d[2]), out=deg(s * d[0], np.hypot(d[1], d[2])))
        R = RG.local_matrix(f"shoulder.{n}", a)
        g = R.T @ f
        tw = deg(-g[0], g[1])
        R = R @ rot(v3(0, 0, 1), np.radians(tw))
        g = R.T @ f
        bend = deg(g[1], -g[2])
        pose.set(f"shoulder.{n}", **a, twist=s * tw)
        g = (R @ RG.local_matrix(f"elbow.{n}", dict(bend=bend))).T @ unit(q["finger-2-1"] - q["finger-5-1"])
        pose.set(f"elbow.{n}", bend=bend, twist=s * deg(-g[0], g[1]))
        t = q["foot-1"] - q["ankle"]
        pose.plant[n] = RG.Plant((float(q["ankle"][0]), float(q["ankle"][1]), 0.0), deg(-t[0], t[1]))
    sk = rig.solve(pose)

    def frame(d, up):
        z = unit(-d)
        x = unit(np.cross(up, z))
        return np.stack([x, np.cross(z, x), z], 1)

    def seg(a0, b0, a1, b1, up=(0, 1, 0)):
        k = np.linalg.norm(b1 - a1) / np.linalg.norm(b0 - a0)
        R = frame(b1 - a1, up) @ np.diag([1, 1, k]) @ frame(b0 - a0, up).T
        return R, a1 - R @ a0

    move = {k: (np.eye(3), np.zeros(3)) for k in ("B", "C")}
    # Эталон стоит с разведёнными руками, и ключицы у него подняты. У опущенной руки плечо ниже:
    # пояс поворачивается вокруг грудинного конца ключицы, пока верх плеча не сядет над суставом.
    # Трапеция над ключицей идёт с ним же, иначе скат от шеи к плечу ломается.
    W, rise = dict(_weights()), lambda t, lo, hi: (lambda c: c * c * (3 - 2 * c))(np.clip((t - lo * H) / ((hi - lo) * H), 0, 1))
    with_girdle = W["B"] * rise(v[:, 2], 0.775, 0.825) * rise(np.abs(v[:, 0]), 0.015, 0.07)
    W["B"] = W["B"] - with_girdle
    for S_, s in (("R", 1), ("L", -1)):
        W["G" + S_] = W["G" + S_] + with_girdle * (s * v[:, 0] > 0)
    body = u[(W["C"] + W["HR"] + W["FR"])[u] < 0.05]
    top = v[body[np.abs(v[body, 0] - J["r-shoulder"][0]) < 0.007 * H], 2].max()
    drop = max(0.0, top - J["r-shoulder"][2] - _tip(b))
    for n, S_ in (("r", "R"), ("l", "L")):
        j, p = lambda k, n=n: J[f"{n}-{k}"], lambda k, n=n: sk.p[f"{k}.{n}"]
        socket = j("shoulder") + v3(0, 0, drop)
        move["G" + S_] = seg(j("clavicle"), socket, j("clavicle"), p("shoulder"))
        move["U" + S_] = seg(socket, j("elbow"), p("shoulder"), p("elbow"))
        move["F" + S_] = seg(j("elbow"), j("hand"), p("elbow"), p("wrist"), (0, 0, 1))
        move["H" + S_] = np.eye(3), p("wrist") - j("hand")
        move["T" + S_] = seg(j("upper-leg"), j("knee"), p("hip"), p("knee"))
        move["S" + S_] = seg(j("knee"), j("ankle"), p("knee"), p("ankle"))
        move["O" + S_] = np.eye(3), p("ankle") - j("ankle")
    q = sum(w[:, None] * (v @ move[k][0].T + move[k][1]) for k, w in W.items())
    fn = np.cross(q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]])
    n, area = np.zeros_like(q), np.zeros(len(q))
    for i in range(3):
        np.add.at(n, tri[:, i], fn)
        np.add.at(area, tri[:, i], np.linalg.norm(fn, axis=1) / 6)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return b, rig, sk, q, n, area, tri


def _neck(b, q, tri):
    """Самое узкое место шеи: (полуширина, середина по глубине, полуглубина). Выше её закрывает голова."""
    H, hh = b.height, b.head_h
    Q = [max((l for l in loops(q, tri, z) if abs(l[:, 0].mean()) < 3), key=len) for z in np.linspace(H - 1.15 * hh, H - 0.85 * hh, 9)]
    back, front = max(l[:, 1].min() for l in Q), min(l[:, 1].max() for l in Q)
    return min(l[:, 0].max() for l in Q), (back + front) / 2, (front - back) / 2


EQUAL, OUTSIDE = 0, 1  # поле равно цели; поле не меньше цели (мышца не торчит наружу)
ALONE, NEXT = 10, 100  # к номеру зоны: поле без стыков; вторая поза


def samples(key):
    """Что обязано выполняться: (точки, зона, цель, σ, вид, вес) в обеих позах и сама поверхность."""
    b, rig, sk, q, n, area, tri = _seat(key)
    W, H, hh = _weights(), b.height, b.head_h
    body = W["B"] + W["GR"] + W["GL"]
    chin = np.where(q[:, 1] > -2, H - 1.02 * hh, H - 0.82 * hh)
    names = ("UR", "FR", "TR", "SR", "OR", "B", "UL", "FL", "TL", "SL", "OL")
    lead = np.argmax(np.stack([body if k == "B" else W[k] for k in names], 1), 1)
    ok = (area > 0) & (W["HR"] < 0.35) & (W["HL"] < 0.35) & (W["C"] < 0.3) & (q[:, 2] < chin) & (q[:, 0] > -0.4) & (lead < 6)
    i = np.nonzero(ok)[0]
    p, m, a = q[i], n[i], area[i]
    zone = np.array([1, 3, 5, 0])[np.argmax(np.stack([W["UR"] + W["FR"], W["TR"] + W["SR"], W["OR"], body], 1), 1)[i]]
    out = []

    def add(pts, z, goal, sd, kind, w):
        k = len(pts)
        out.append((pts, np.broadcast_to(z, k).astype(int), np.broadcast_to(goal, k).astype(float), np.full(k, float(sd)), np.full(k, kind), w))

    add(p, zone, 0, 0.12, EQUAL, a)
    add(p + 0.7 * m, zone, 0.7, 0.24, EQUAL, a)
    add(p - 0.7 * m, zone, -0.7, 0.28, EQUAL, a)
    for off in (1.6, 3.5):
        add(p + off * m, zone, off * 0.72, 0.3, OUTSIDE, a)
    near = ((0, (1, 3)), (1, (0,)), (3, (0, 5)), (5, (3,)))
    for z, others in near:
        for x in others:
            w = zone == x
            add(p[w] + 0.05 * m[w], z, 0, 0.2, OUTSIDE, a[w])
            add(p[w] + 1.5 * m[w], z, 1.0, 0.3, OUTSIDE, a[w])
    thick = AN.Anatomy(replace(b, form=())).thick
    for joint, pair, off, r1, reach in (("hip", (0, 3), (0, 0, -2.0), 16.5, 21), ("shoulder", (0, 1), (-1.0, 0, 0), 11.0, 13), ("ankle", (3, 5), (0, 0, 1.5), 6.5, 8)):
        d = np.linalg.norm(p - sk.p[f"{joint}.r"], axis=1)
        for z in pair:  # у стыка обе зоны обязаны дать одну поверхность
            w = (d < reach * H / 176) & (zone != z) & np.isin(zone, pair)
            add(p[w], z, 0, 0.25, EQUAL, a[w])
        # Граница зон — только внутри стыка: дальше него чужая зона лежит под кожей.
        d = np.linalg.norm(p - sk.p[f"{joint}.r"] - np.array(off) * thick, axis=1) - 0.80 * r1 * thick
        for z, o in (pair, pair[::-1]):
            w = (d > 0) & (zone == o) & (d < 22)
            add(p[w], z + ALONE, np.clip(d[w] * 0.5, 0, 1.6), 0.2, OUTSIDE, a[w] * 1.5)
    h = np.nonzero((area > 0) & (W["C"] >= 0.3) & (q[:, 0] > -0.4) & (q[:, 2] < H - 0.25 * hh) & (W["C"] + body > 0.9))[0]
    add(q[h] - 0.4 * n[h], 0, 0, 0.3, OUTSIDE, area[h])
    add(q[h] + n[h], 0, 0.9, 0.3, OUTSIDE, area[h])
    # Под челюстью данных нет: шея продолжается внутрь головы ровным столбом.
    w0, c, d = _neck(b, q, tri)
    th = np.linspace(0, np.pi, 15)
    side = np.stack([np.sin(th), np.cos(th), 0 * th], 1)
    ring = np.concatenate([np.stack([0.97 * w0 * np.sin(th), c + 0.02 * u + 0.94 * d * np.cos(th), np.full(15, H - 1.06 * hh + u)], 1) for u in np.arange(0, 0.46 * hh, 1.3)])
    side, w = np.tile(side, (len(ring) // 15, 1)), np.full(len(ring), 1.56)
    add(ring, 0, 0, 0.25, EQUAL, w)
    add(ring - 1.5 * side, 0, -1.2, 0.5, EQUAL, w)
    add(ring + 1.2 * side, 0, 1.0, 0.4, OUTSIDE, w)
    # Вторая поза. Внутри сгибов и в паху линейный скиннинг врёт — там точек не берём.
    two = _second(rig)
    P, N = (x[i] for x in _carry(q, n, sk, two))
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
    far = lambda j, off=(0, 0, 0): np.linalg.norm(P - two.p[f"{j}.r"] - np.array(off), axis=1)  # noqa: E731
    bad = (far("hip", (0, 7, 1)) < 11) & (P[:, 1] > two.p["hip.r"][1] - 2)
    bad |= (far("knee") < 8.5) & (N[:, 2] < 0.3) & (P[:, 1] < two.p["knee.r"][1])
    bad |= (far("elbow") < 6) & (P[:, 1] > two.p["elbow.r"][1])
    P, N, A, Z = P[~bad], N[~bad], a[~bad], zone[~bad]
    add(P, Z + NEXT, 0, 0.33, EQUAL, A)
    add(P + 0.9 * N, Z + NEXT, 0.9, 0.6, EQUAL, A)
    add(P + 1.8 * N, Z + NEXT, 1.1, 0.5, OUTSIDE, A)
    add(P + 3.5 * N, Z + NEXT, 2.2, 0.6, OUTSIDE, A)
    for z, others in near[:3]:
        for x in others:
            w = Z == x
            if x != 5:
                add(P[w] + 0.2 * N[w], z + NEXT, 0, 0.4, OUTSIDE, A[w])
    return b, (sk, two), [np.concatenate(c) for c in zip(*out)], (p, m, a, zone)


# ------------------------------------------------------------------ решатель
class _Flesh:
    """Объёмы одного тела в нескольких позах: узлы меняются по одному, поле пересчитывается целиком."""

    def __init__(self, b, sks, prior):
        self.A = AN.Anatomy(replace(b, form=()))
        self.A.build = b
        self.frames = [AN.Frames(s) for s in sks]
        self.muscles = AN.muscles(b)
        self.where = {}
        for z in AN.ZONES:
            for i, t in enumerate(self.A.tubes[z]):
                self.where.setdefault(t.name, {})[t.side] = (z, i)
        self.start = prior or self.now()
        self.links = [[(self.A._links(z, s), self.A._cuts(z)) for z in AN.ZONES] for s in sks]
        self.rows = [{z: [None] * len(self.A.tubes[z]) for z in AN.ZONES} for _ in sks]
        self.set(self.start)

    def now(self):
        t = {m.name: self.A.tubes[self.where[m.name]["r"][0]][self.where[m.name]["r"][1]] for m in self.muscles}
        return {n: (q.at.copy(), q.r.copy(), abs(q.k)) for n, q in t.items()}

    def put(self, name, at, r, k):
        for n, (z, i) in self.where[name].items():
            t = self.A.tubes[z][i]
            self.A.tubes[z][i] = replace(t, at=at * v3(RG.SIDES[n], 1, 1), r=r, k=float(np.sign(t.k) * k))

    def set(self, x):
        for n, q in x.items():
            self.put(n, *q)
        self.A._lengths(self.A.rig.solve(AN._neutral()))
        for n in self.where:
            self.refresh(n)

    def refresh(self, name):
        for z, i in self.where[name].values():
            for F, rows in zip(self.frames, self.rows):
                rows[z][i] = self.A.row(self.A.tubes[z][i], F)

    def native(self):
        return [_native.Flesh([(np.vstack([r for r, _ in rows[z]]), np.array([len(r) for r, _ in rows[z]]), np.array([k for _, k in rows[z]]), *ln)
                               for z, ln in zip(AN.ZONES, links)]) for rows, links in zip(self.rows, self.links)]  # fmt: skip

    @staticmethod
    def field(fl, q, zone):
        out = np.empty(len(q))
        for z in np.unique(zone):
            w = zone == z
            out[w] = fl[z // NEXT].field(int(z % 10), q[w], bool(z % NEXT < ALONE))
        return out


STEP, SIGMA = {"at": 0.12, "r": 0.05, "k": 0.12}, {"at": 1.3, "r": 0.28, "k": 0.4}
HOLD = ("под лопаткой и грудной", "подмышечная клетчатка", "клетчатка лопатки")  # держат подмышку поднятой руки


def fit(key, prior=None, steps=14):
    """Подогнать мышцы под эталон key. → (узлы мышц, build, отклонение поверхности rms, см)."""
    b, sks, (q, zone, goal, sd, kind, area), (p0, n0, a0, z0) = samples(key)
    f = _Flesh(b, sks, prior)
    wd = np.sqrt(area / a0.mean()) / sd * 0.5

    def miss(fl):
        e = f.field(fl, q, zone) - goal
        return e, np.where((kind == OUTSIDE) & (e > 0), 0, e)

    par = []
    for m in f.muscles:
        for i in range(len(m.nodes)):
            par += [(m, "at", i, c) for c in range(3) if m.pair or c] + [(m, "r", i, 0), (m, "r", i, 1)]
        par.append((m, "k", 0, 0))
    s = np.array([SIGMA[w] * (0.6 if m.kind == AN.BONE else 1) * (b.height / 176 if w == "at" else 1) * (0.22 if m.name in HOLD else 1) for m, w, _, _ in par])

    def apply(x):
        y = {n: [a.copy(), np.log(r), np.log(k)] for n, (a, r, k) in f.start.items()}
        for (m, w, i, c), d in zip(par, x):
            if w == "k":
                y[m.name][2] += d
            else:
                y[m.name][0 if w == "at" else 1][i, c] += d
        return {n: (a, np.clip(np.exp(r), 0.3, 40), float(np.clip(np.exp(k), 0.5, 8))) for n, (a, r, k) in y.items()}

    cost = lambda e, x: np.sum(wd**2 * 1.62 * (np.sqrt(1 + (e / 0.9) ** 2) - 1)) + np.sum((x / s) ** 2)  # noqa: E731
    x, mu = np.zeros(len(par)), 0.3
    raw, e = miss(f.native())
    C = cost(e, x)
    for _ in range(steps):
        now, near, rows, cols, vals = apply(x), {}, [], [], []
        for col, (m, w, i, c) in enumerate(par):
            at, r, k = now[m.name]
            if m.name not in near:
                got = []
                for pose, block in enumerate(f.rows):
                    R = np.vstack([block[z][j][0] for z, j in f.where[m.name].values()])[::2]
                    reach = R[:, 6:].max() + 2.5 + 1.2 * k
                    I = np.nonzero((zone // NEXT == pose) & ((q > R[:, :3].min(0) - reach) & (q < R[:, :3].max(0) + reach)).all(1) & ((kind == EQUAL) | (e != 0)))[0]
                    got.append(I[((q[I][:, None] - R[None, :, :3]) ** 2).sum(2).min(1) < reach**2])
                near[m.name] = np.concatenate(got)
            I = near[m.name]
            if not len(I):
                continue
            h, a2, r2, k2 = STEP[w], at.copy(), r.copy(), k
            if w == "at":
                a2[i, c] += h
            elif w == "r":
                r2[i, c] *= np.exp(h)
            else:
                k2 = k * np.exp(h)
            keep = [(block, z, j, block[z][j]) for block in f.rows for z, j in f.where[m.name].values()]
            f.put(m.name, a2, r2, k2)
            f.refresh(m.name)
            g = (f.field(f.native(), q[I], zone[I]) - goal[I] - raw[I]) / h
            for block, z, j, old in keep:
                block[z][j] = old
            f.put(m.name, at, r, k)
            on = np.abs(g) > 1e-4
            rows.append(I[on])
            cols.append(np.full(on.sum(), col))
            vals.append(g[on])
        J = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(q), len(par)))
        wt = wd * (1 + (e / 0.9) ** 2) ** -0.25
        J = J.multiply(wt[:, None]).tocsr()
        A, g = (J.T @ J).toarray(), J.T @ (wt * e) + x / s**2
        for _ in range(6):
            y = x + np.clip(-np.linalg.solve(A + np.diag(1 / s**2 + mu * (np.diag(A) + 0.05 / s**2)), g), -1.2 * s, 1.2 * s)
            f.set(apply(y))
            raw2, e2 = miss(f.native())
            C2 = cost(e2, y)
            if C2 < C:
                break
            mu *= 4
        else:
            f.set(apply(x))
            break
        done = C - C2 < 0.004 * C
        x, raw, e, C, mu = y, raw2, e2, C2, max(mu / 3, 0.01)
        if done:
            break
    fl = f.native()
    d, dx = f.field(fl, p0, z0), np.eye(3) * 0.05
    gn = np.linalg.norm([(f.field(fl, p0 + u, z0) - f.field(fl, p0 - u, z0)) / 0.1 for u in dx], axis=0)
    return apply(x), b, float(np.sqrt(np.average((d / np.maximum(gn, 0.35)) ** 2, weights=a0)))


def finish(key, x, b):
    """Что решателю не видно: верх шеи внутри головы — ровный столб, хвост широчайшей — под фасцией."""
    _, _, _, q, _, _, tri = _seat(key)
    w, c, d = _neck(b, q, tri)
    at, r, k = (u.copy() if isinstance(u, np.ndarray) else u for u in x["шея"])
    for i, z in ((3, -0.02), (4, 0.14)):
        at[i], r[i] = (0, c - RG.Rig(b).rest["head"][1], z * b.head_h), (0.9 * w, 0.9 * d)
    at2, r2, k2 = (u.copy() if isinstance(u, np.ndarray) else u for u in x["широчайшая"])
    at2[0, 1] += 0.7
    r2[0] *= 0.75
    return {**x, "шея": (at, r, k), "широчайшая": (at2, r2, 1.15 * k2)}


def settle(x, b, slack=0.004):
    """Рука опустилась — верх плеча садится на свою высоту. Эталон снят с разведёнными руками, и в
    стойке дельта и акромион местами стоят выше; лишнее (больше slack роста) уходит сдвигом узлов."""
    rig = RG.Rig(b)
    f = _Flesh(b, [rig.solve(RG.stand(rig))], x)
    joint = f.frames[0].sk.p["shoulder.r"]
    Y_, Z_ = np.meshgrid(np.arange(-9, 5, 1.0), np.arange(1, 14, 0.1))
    q = np.stack([np.full(Y_.size, joint[0]), joint[1] + Y_.ravel(), joint[2] + Z_.ravel()], 1)
    for _ in range(4):
        fl = f.native()
        inside = np.minimum(*(f.field(fl, q, np.full(len(q), z)) for z in (ZONE["trunk"], ZONE["arm"]))) < 0
        over = q[inside, 2].max() - joint[2] - _tip(b) - slack * b.height
        if over < 0.05:
            break
        x = {n: (at.copy(), r, k) for n, (at, r, k) in x.items()}
        for m in f.muscles:
            for i, (_, p, *_) in enumerate(m.nodes):
                if p[2] > 136 and (m.zone == "arm" or p[0] > 11):  # место узла в таблице MUSCLES
                    x[m.name][0][i, 2] -= over * (1.0 if p[0] > 14 else 0.5)
        f.set(x)
    return x


def pack(fits, path=OUT):
    """{ключ: (узлы, build)} → bodies.npz: узлы, толщины и радиусы в долях роста, кости — как есть."""
    out = {}
    for sex in "mf":
        ms = AN.muscles(fits[sex, "medium", 7][1])
        out[f"{sex}.names"] = np.array([m.name for m in ms])
        out[f"{sex}.counts"] = np.array([len(m.nodes) for m in ms], np.int16)
        for key, (x, b) in fits.items():
            if key[0] != sex:
                continue
            k = ".".join(map(str, key))
            for i, q in enumerate(("at", "r", "k")):
                out[f"{k}.{q}"] = (np.vstack([np.atleast_1d(x[m.name][i]) for m in ms]) / b.height).astype(np.float32)
            out[f"{k}.k"] = out[f"{k}.k"].ravel()
            out[f"{k}.build"] = np.array([b.height, b.heads, b.legs, b.shoulders, b.hips, b.hand, b.foot, b.arms, b.slope, b.muscle, b.fat])
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)


def _run(job):
    global SRC
    SRC, key, prior = job
    x, b, rms = fit(key, prior)
    return key, settle(finish(key, x, b), b), x, b, rms


def main(argv):
    src = Path(argv[0]).resolve()
    first = [(s, "medium", 7) for s in "mf"]
    fits, raw = {}, {}
    with ProcessPoolExecutor(2) as pool:
        for wave in (first, [k for k in BODIES if k not in first]):
            # Остальные тела начинают с подогнанного среднего: узлы остаются соразмерны и смешиваются.
            for key, x, plain, b, rms in pool.map(_run, [(src, k, raw.get((k[0], "medium", 7))) for k in wave]):
                fits[key], raw[key] = (x, b), plain
                print(f"{'.'.join(map(str, key)):14s} расхождение с эталоном {10 * rms:.1f} мм", flush=True)
    pack(fits)
    print(OUT, f"{OUT.stat().st_size / 1e3:.0f} КБ")


if __name__ == "__main__":
    main(sys.argv[1:])
