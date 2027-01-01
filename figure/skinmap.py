"""Кожа как вещество: у каждой её точки есть своё место, и она едет, тянется и собирается.

Сетка кожи строится заново в каждом кадре, поэтому сама по себе «родинку» помнить не может. Здесь
для точки кожи в позе находится её место на теле в покое (rest) — в эталонных сантиметрах этого
человека. Переход между костями растянут на треть звена: у сустава кожа не вращается на шарнире, а
скользит поверх кости — на бедре и колене на 1–2 см, как меряют на живых (Lahkar и др., 2021).
Отсюда всё остальное:

- родинки, веснушки, вены, капли пота и мурашки сидят на коже и ездят вместе с ней;
- растяжение (во сколько раз кожа длиннее, чем в покое) белит костяшки и колени и разглаживает
  рельеф, сжатие даёт поперечные складки на сгибе;
- кровь, загар и пот берутся по участкам тела: из погоды (climate.Skin) и усилия (life.Life).
"""

from functools import lru_cache

import numpy as np

from .geom import unit, v3
from .rig import SIDES

# Номера величин, которые едут по сетке.
REST, HOLLOW, BLOOD, OXY, SWEAT, BUMPS, STRETCH, MEL, OIL, VEIN = slice(0, 3), 3, 4, 5, 6, 7, 8, 9, 10, 11
WIDTH = 12

# Где вдоль цепи какая кость ведёт кожу: (место, система anatomy.Frames).
STATIONS = {
    "arm": ((-0.35, "clav"), (0.02, "scap"), (0.18, "arm:0"), (0.5, "arm:.5"), (0.80, "arm:1"), (1.0, "elb:.5"), (1.20, "fore:0"), (1.5, "fore:.5"), (1.92, "fore:1")),
    "leg": ((-0.16, "pelvis"), (0.0, "hip:.5"), (0.20, "thigh:0"), (0.5, "thigh:.5"), (0.80, "thigh:1"), (1.0, "kne:.5"), (1.20, "shin")),
    "trunk": ((0.30, "pelvis"), (1.35, "spine"), (2.25, "chest"), (2.85, "chest"), (3.45, "neck"), (4.0, "head")),
}  # fmt: skip
CHAIN = {"arm": ("shoulder", "elbow", "wrist"), "leg": ("hip", "knee", "ankle"), "trunk": ("pelvis", "spine", "chest", "neck", "head")}

# Кровь и меланин по частям тела в комнате: щёки, уши, пальцы, колени и локти розовее, спина бледнее.
HUE = {"head": (1.10, 1.08), "neck": (1.10, 1.12), "chest": (0.98, 0.92), "back": (0.90, 0.98), "pelvis": (0.86, 0.88), "arm": (0.95, 1.05), "fore": (1.0, 1.22),
       "hand": (1.25, 1.28), "thigh": (0.88, 0.92), "shin": (0.92, 1.02), "foot": (1.15, 1.0), "nose": (1.65, 1.15), "cheeks": (1.75, 1.08), "ears": (1.9, 1.08),
       "lips": (1.5, 1.0), "fingers": (1.55, 1.18), "toes": (1.6, 1.0), "knees": (1.45, 1.22), "elbows": (1.5, 1.32)}  # fmt: skip
OILY = {"nose": 1.7, "head": 1.15, "cheeks": 0.9, "chest": 0.9, "back": 0.95, "ears": 0.7}

# Поверхностные вены (эталон, правая сторона): лучевая, срединная, локтевая; на голени — большая подкожная.
VEINS = {
    "arm": (((20.0, 1.0, 84), (20.4, 1.8, 95), (19.6, 2.4, 105), (20.3, 2.6, 116), (20.6, 1.6, 126)), ((17.6, 1.6, 86), (17.4, 2.0, 96), (18.4, 2.8, 106)),
            ((16.4, -1.5, 87), (15.8, 0.0, 98), (16.0, 1.4, 108), (16.0, 0.6, 117)), ((19.0, 2.2, 90), (18.2, 2.2, 96))),
    "leg": (((7.4, 2.2, 12), (6.6, 1.0, 26), (6.0, 0.4, 40)),),
}  # fmt: skip


def _s(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ место на теле
@lru_cache(64)
def _still(build):
    """Тело в покое: системы всех костей и сама плоть."""
    from .anatomy import Frames, _neutral, of

    A = of(build)
    sk = A.rig.solve(_neutral())
    return A, sk, Frames(sk)


def along(sk, v, joints):
    """Место вдоль цепи суставов: k + доля звена; границы звеньев — по биссектрисам суставов.
    Снаружи сгиба между звеньями раскрывается клин: место в нём растёт с углом, поэтому кожа там
    тянется, а не вращается одним куском."""
    P = [sk.p[j] for j in joints]
    d = [unit(b - a) for a, b in zip(P, P[1:])]
    L = [float(np.linalg.norm(b - a)) for a, b in zip(P, P[1:])]
    t = (v - P[0]) @ d[0] / L[0]
    if len(P) > 2:
        t = np.minimum(t, 1.0)
    for k in range(1, len(d)):
        q = v - P[k]
        a, b = q @ d[k - 1] / L[k - 1], q @ d[k] / L[k]
        far = (q @ (d[k - 1] + d[k]) > 0) & (t >= k - 1e-9 - 0.35)
        t2 = np.where(far, k + (b if k == len(d) - 1 else np.minimum(b, 1.0)), t)
        turn = d[k - 1] - d[k]
        w = 0.0
        if np.linalg.norm(turn) > 0.05:
            out = np.clip(q @ unit(turn) / np.maximum(np.linalg.norm(q, axis=1), 1e-6), 0, 1)
            w = 0.13 * min(float(np.linalg.norm(turn)), 1.6) / 1.6 * out * (np.abs(t2 - k) < 0.9)
        wedge = (a > 0) & (b < 0)
        f = a / np.maximum(a - b, 1e-9)
        soft = np.where(far, w * _s(k + 0.55, k, t2), -w * _s(k - 0.55, k, t2))
        t = np.where(wedge, k - w + 2 * w * f, np.where(far, np.maximum(t2, k), t2) + soft)
    return t


def rest(sk, zone, v):
    """Место точек кожи v (позы sk) на теле в покое, см."""
    from .anatomy import Frames

    A, sk0, F0 = _still(sk.build)
    F = Frames(sk)
    kind, _, n = zone.partition(".")
    n = n or "r"
    if kind == "head":
        return sk0.p["head"] + (v - sk.p["head"]) @ sk.R["head"]

    def back(name, side):
        (p, R), (p0, R0) = F(name, side), F0(name, side)
        return p0 + (v - p) @ (R @ R0.T)

    if kind == "foot":
        out = back("foot", n)
        q = out - sk0.p[f"ankle.{n}"]
        toe = _s(-1.0, 1.0, q[:, 1] - (sk0.p[f"toe.{n}"] - sk0.p[f"ankle.{n}"])[1])[:, None]
        up = _s(-1.0, 4.0, q[:, 2])[:, None]
        return out * (1 - toe) * (1 - up) + back("toe", n) * toe * (1 - up) + back("shin", n) * up
    joints = CHAIN[kind] if kind == "trunk" else [f"{j}.{n}" for j in CHAIN[kind]]
    t = along(sk, v, joints)
    st = STATIONS[kind]
    at = np.array([q[0] for q in st])
    i = np.clip(np.searchsorted(at, t) - 1, 0, len(at) - 2)
    w = _s(at[i], at[i + 1], t)
    out = np.zeros_like(v)
    for k, (_, name) in enumerate(st):
        c = np.where(i == k, 1 - w, 0) + np.where(i + 1 == k, w, 0)
        on = c > 0
        if on.any():
            out[on] += c[on, None] * back(name, n)[on]
    if kind == "trunk":  # плечи едут за лопаткой, низ живота — за бедром
        c = out - sk0.p["chest"]
        h = A.thick
        for m, s in SIDES.items():
            a = (_s(9 * h, 16 * h, s * c[:, 0]) * _s(-10 * h, 2 * h, c[:, 2]))[:, None]
            q = out - sk0.p[f"hip.{m}"]
            b = (_s(-5 * h, 3 * h, s * q[:, 0]) * _s(4 * h, -6 * h, q[:, 2]))[:, None]
            if a.max() > 0:
                out = out * (1 - a) + (0.5 * back("clav", m) + 0.5 * back("scap", m)) * a
            if b.max() > 0:
                out = out * (1 - b) + back("hip:.5", m) * b
    return out


def stretch(v, x, tri, axis):
    """Во сколько раз кожа растянута вдоль axis (V, 3; направление кости в позе): → по вершинам."""
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    e1, e2 = b - a, c - a
    r1, r2 = x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]
    n = np.cross(e1, e2)
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-12)[:, None]
    u = axis[tri[:, 0]]
    u = u - n * (u * n).sum(1, keepdims=True)
    slip = np.linalg.norm(u, axis=1)
    u = u / np.maximum(slip, 1e-9)[:, None]
    A, B, C = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    p, q = (u * e1).sum(1), (u * e2).sum(1)
    det = np.maximum(A * C - B * B, 1e-12)
    k1, k2 = (C * p - B * q) / det, (A * q - B * p) / det
    back = np.linalg.norm(k1[:, None] * r1 + k2[:, None] * r2, axis=1)
    s = np.log(np.clip(1 / np.maximum(back, 1e-3), 0.35, 2.6))
    w = area * np.minimum(slip * 2, 1) * ((r1**2).sum(1) < 40)
    top, bot = np.zeros(len(v)), np.full(len(v), 1e-9)
    for i in range(3):
        top += np.bincount(tri[:, i], s * w, len(v))
        bot += np.bincount(tri[:, i], w, len(v))
    s = top / bot
    # Кожа не рвётся по треугольникам: растяжение расходится на пару сантиметров вокруг.
    a, b = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]]), np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    deg = np.bincount(a, minlength=len(v)) + 1.0
    for _ in range(4):
        s = (s + np.bincount(a, s[b], len(v))) / deg
    return s


# ------------------------------------------------------------------ участки
def parts(sk, zone, x):
    """Доли участков тела (climate.PARTS) в точках покоя x: {часть: вес}."""
    A, s0, _ = _still(sk.build)
    kind, _, n = zone.partition(".")
    h, p = A.thick, s0.p
    near = lambda c, r: np.exp(-(((x - np.asarray(c)) ** 2).sum(1)) / (2 * (r * h) ** 2))  # noqa: E731
    if kind == "head":
        q = (x - p["head"]) / sk.build.head_h
        blob = lambda c, r: np.exp(-(((q - np.array(c)) / np.array(r)) ** 2).sum(1) / 2)  # noqa: E731
        side = np.abs(q[:, 0])
        m = np.stack([side, q[:, 1], q[:, 2]], 1)
        two = lambda c, r: np.exp(-(((m - np.array(c)) / np.array(r)) ** 2).sum(1) / 2)  # noqa: E731
        out = {"nose": blob((0, 0.44, 0.04), (0.055, 0.05, 0.05)), "cheeks": 0.95 * two((0.20, 0.32, 0.03), (0.075, 0.09, 0.055)),
               "ears": np.minimum(1.6 * two((0.39, -0.05, 0.14), (0.05, 0.08, 0.10)), 1), "neck": _s(-0.20, -0.34, q[:, 2])}  # fmt: skip
        out["head"] = np.clip(1 - sum(out.values()), 0, 1)
        return out
    if kind == "arm":
        t = along(s0, x, [f"{j}.{n}" for j in CHAIN["arm"]])
        el = near(p[f"elbow.{n}"] + v3(0, -4.2, 0) * h, 2.6)
        f = _s(0.85, 1.15, t)
        hand = _s(1.9, 2.02, t)
        return {"elbows": el, "arm": (1 - f) * (1 - el), "fore": f * (1 - hand) * (1 - el), "hand": hand}
    if kind == "leg":
        t = along(s0, x, [f"{j}.{n}" for j in CHAIN["leg"]])
        kn = near(p[f"knee.{n}"] + v3(0, 5.0, 0) * h, 3.2)
        f = _s(0.85, 1.12, t)
        foot = _s(1.9, 2.05, t)
        return {"knees": kn, "thigh": (1 - f) * (1 - kn), "shin": f * (1 - foot) * (1 - kn), "foot": foot}
    if kind == "foot":
        toe = _s(-1.5, 2.0, (x - p[f"toe.{n}"])[:, 1])
        heel = 0.6 * near(p[f"ankle.{n}"] + v3(0, -4, -5) * h, 2.2)
        return {"toes": np.maximum(toe, heel), "foot": 1 - np.maximum(toe, heel)}
    # Плечо — уже рука: у стыка с зоной руки тон обязан быть один.
    sx = p["shoulder.r"][0]
    arm = _s(sx - 5.0 * h, sx - 1.0 * h, np.abs(x[:, 0])) * _s(-22 * h, -14 * h, x[:, 2] - p["shoulder.r"][2])
    neck = _s(-3.5 * h, 2.0 * h, x[:, 2] - p["neck"][2])
    low = _s(0.5 * h, -8.0 * h, x[:, 2] - p["spine"][2])
    front = _s(-4.0 * h, 2.0 * h, x[:, 1])
    mid = (1 - neck) * (1 - low)
    q = 1 - arm
    return {"arm": arm, "neck": neck * q, "pelvis": (1 - neck) * low * q, "chest": mid * front * q, "back": mid * (1 - front) * q}


# ------------------------------------------------------------------ состояние кожи в вершинах
def _axis_of(sk, zone, v):
    kind, _, n = zone.partition(".")
    if kind in ("head", "foot"):
        return np.broadcast_to(sk.R["head"] @ v3(0, 0, 1) if kind == "head" else sk.R[f"foot.{n}" if f"foot.{n}" in sk.R else f"ankle.{n}"] @ v3(0, 1, 0), v.shape)
    J = CHAIN[kind] if kind == "trunk" else [f"{j}.{n}" for j in CHAIN[kind]]
    t = along(sk, v, J)
    d = np.array([unit(sk.p[b] - sk.p[a]) for a, b in zip(J, J[1:])])
    x = np.clip(t - 0.5, 0, len(d) - 1.001) if len(d) > 1 else np.zeros(len(t))
    i = x.astype(int)
    w = (x - i)[:, None]
    u = d[i] * (1 - w) + d[np.minimum(i + 1, len(d) - 1)] * w
    return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)


def state(sk, zone, derm, W):
    """Кровь, насыщение, пот, мурашки, меланин, жирность в точках с долями участков W."""
    life = sk.life
    cl = life.climate if life is not None else None
    n = len(next(iter(W.values())))
    tot = np.maximum(sum(W.values()), 1e-6)
    out = np.zeros((n, 6))
    work = life.exertion if life is not None else 0.0
    for k, w in W.items():
        w = w / tot
        b, m = HUE[k]
        q = cl.blood[k] if cl else 1.0
        # После нагрузки кожа краснеет вся, лицо, шея и грудь — сильнее.
        q = q * (1 + work * {"head": 0.9, "cheeks": 1.6, "nose": 0.7, "ears": 1.3, "neck": 1.0, "chest": 0.7}.get(k, 0.35))
        out[:, 0] += w * np.log(b * q)
        out[:, 1] += w * (cl.oxygen[k] if cl else 0.78)
        out[:, 2] += w * np.clip((cl.sweat[k] if cl else 0.0) + 0.55 * max(work - 0.35, 0) * (1.0 if k in ("head", "neck", "chest", "back", "nose") else 0.5), 0, 1)
        out[:, 3] += w * (cl.bumps[k] if cl else 0.0)
        out[:, 4] += w * (np.log(m) * (0.4 + 2.4 * derm.tan))
        out[:, 5] += w * OILY.get(k, 0.6)
    return out


def _bulge(sk, zone):
    """Насколько вздуты вены: тепло и работа открывают их, холод прячет."""
    kind, _, n = zone.partition(".")
    if kind not in VEINS or sk.build.grown < 1:
        return 0.0
    b, life = sk.build, sk.life
    dry = np.clip(0.35 + 0.8 * (b.muscle - 1) + 1.2 * (0.15 - b.fat), 0.08, 1.0) * (0.6 if b.sex == "f" else 1.0)
    pump, flow = 0.0, 1.0
    if life is not None:
        pump = life.grip.get(n, 0.0) + 0.6 * life.exertion + 0.5 * life.tense
        flow = life.climate.blood["fore" if kind == "arm" else "shin"] if life.climate else 1.0
    return float(dry * np.clip(0.42 * flow + 0.9 * pump, 0.05, 1.4))


def attributes(sk, zone, derm, v, hollow, tri):
    """Величины для растра: (V, WIDTH)."""
    x = rest(sk, zone, v)
    A = np.zeros((len(v), WIDTH))
    A[:, REST], A[:, HOLLOW] = x, np.clip(hollow, -0.8, 0.8)
    q = state(sk, zone, derm, parts(sk, zone, x))
    if zone != "head":
        A[:, STRETCH] = stretch(v, x, tri, _axis_of(sk, zone, v))
    A[:, BLOOD], A[:, OXY], A[:, SWEAT], A[:, BUMPS], A[:, MEL], A[:, OIL] = q.T
    # Натянутая кожа пережимает капилляры, собранная — темнее.
    A[:, BLOOD] -= 0.9 * np.clip(A[:, STRETCH] - 0.12, 0, 0.6)
    A[:, VEIN] = _bulge(sk, zone)
    return A


# ------------------------------------------------------------------ рисунок на коже
@lru_cache(64)
def marks(build, seed, count):
    """Родинки: {зона: (место в покое (N, 3), радиус см, темнота)} — у каждого человека свои."""
    from . import anatomy

    A, s0, _ = _still(build)
    body = A.pose(s0)
    rng = np.random.default_rng(1009 * seed + 7)
    out = {}
    names = ("trunk", "trunk", "trunk", "arm.r", "arm.l", "arm.r", "leg.r", "leg.l", "arm.l", "trunk")
    for i in range(count):
        zone = names[int(rng.integers(len(names)))]
        kind, _, n = zone.partition(".")
        if kind == "trunk":
            c = s0.p["spine"] + (s0.p["neck"] - s0.p["spine"]) * rng.uniform(0.1, 0.95)
        else:
            a, b, c2 = (s0.p[f"{j}.{n}"] for j in CHAIN[kind])
            t = rng.uniform(0.25, 1.9)
            c = a + (b - a) * t if t < 1 else b + (c2 - b) * (t - 1)
        w = rng.uniform(0, 2 * np.pi)
        d = v3(np.cos(w), np.sin(w), rng.uniform(-0.2, 0.2))
        r = body.flesh.exits(anatomy.ZONES.index(zone), c[None], unit(d)[None], 40.0, False)[0]
        if np.isfinite(r):
            out.setdefault(zone, []).append((*(c + unit(d) * r), rng.uniform(0.13, 0.30), rng.uniform(1.0, 1.7)))
    return {k: np.array(q) for k, q in out.items()}


@lru_cache(64)
def veins(build):
    """Вены по коже покоя: {зона: [(M, 3)…]}, точки через ~1,5 см."""
    from . import anatomy

    A, s0, _ = _still(build)
    body = A.pose(s0)
    ref = A.ref
    out = {}
    for kind, lines in VEINS.items():
        for n, s in SIDES.items():
            zone = f"{kind}.{n}"
            J = CHAIN[kind]
            for ln in lines:
                P = []
                for x, y, z in ln:
                    j = J[0] if z > ref[f"{J[1]}.r"][2] else J[1]
                    base = "arm" if j == "shoulder" else "fore" if j == "elbow" else "thigh" if j == "hip" else "shin"
                    P.append(s0.p[f"{j}.{n}"] + (v3(x, y, z) - ref[f"{j}.r"]) * A.scale[base] * v3(s, 1, 1))
                P = np.array(P)
                t = np.linspace(0, len(P) - 1, max(int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / 1.5), 4))
                k = np.arange(len(P))
                Q = np.stack([np.interp(t, k, P[:, i]) for i in range(3)], 1)
                Q[1:-1] += 0.16 * np.stack([np.sin(2.3 * t[1:-1] * 3 + 5 * i + (s > 0)) for i in range(3)], 1)
                a, b, c = (s0.p[f"{j}.{n}"] for j in J)
                tt = along(s0, Q, [f"{j}.{n}" for j in J])[:, None]
                ax = np.where(tt < 1, a + (b - a) * tt, b + (c - b) * (tt - 1))
                d = Q - ax
                d /= np.linalg.norm(d, axis=1, keepdims=True)
                r = body.flesh.exits(anatomy.ZONES.index(zone), ax, d, 25.0, False)
                ok = np.isfinite(r)
                out.setdefault(zone, []).append((ax + d * np.where(ok, r, 0)[:, None])[ok])
    return out


_TILT = np.linalg.qr(np.array([[0.61, 0.37, -0.70], [-0.52, 0.85, 0.07], [0.60, 0.33, 0.73]]))[0]


def _cells(x, size, seed):
    """Случайная точка в кубической ячейке: → (вектор до неё в см, случайное 0…1, ещё одно).
    Решётка повёрнута к осям тела: ряды в глаза не бросаются."""
    x = x @ _TILT + 0.31 * size * seed
    c = np.floor(x / size)
    q = c.astype(np.int64)
    h = (q[..., 0] * 73856093) ^ (q[..., 1] * 19349663) ^ (q[..., 2] * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    f = lambda k: ((h >> k) & 0xFF) / 255.0  # noqa: E731
    p = np.stack([0.22 + 0.56 * f(0), 0.22 + 0.56 * f(5), 0.22 + 0.56 * f(11)], -1)
    return x - (c + p) * size, ((h >> 8) & 0xFFFF) / 65535.0, f(17)


def _to_line(x, P):
    """Расстояние от точек x (N, 3) до ломаной P."""
    best = np.full(len(x), 1e9)
    for a, b in zip(P, P[1:]):
        d = b - a
        t = np.clip((x - a) @ d / max(d @ d, 1e-9), 0, 1)
        best = np.minimum(best, np.linalg.norm(x - a - t[:, None] * d, axis=1))
    return best


def paint(sk, zone, derm, A, k):
    """Что видно в пикселях с величинами A (N, WIDTH) при масштабе k (пикс/см):
    меланин и кровь множителями к покою, насыщение, высота рельефа (см), капли."""
    x = A[:, REST]
    mel, blood, oxy = np.exp(A[:, MEL]), np.exp(A[:, BLOOD]), np.clip(A[:, OXY], 0.3, 0.97)
    height = np.zeros(len(x))
    drops = np.zeros(len(x))
    if k * 0.2 > 0.5:
        for q in marks(sk.build, derm.seed, derm.moles).get(zone, ()):
            d = np.linalg.norm(x - q[:3], axis=1)
            mel = mel * (1 + 5.0 * q[4] * _s(1.25 * q[3], 0.7 * q[3], d))
    if derm.freckles > 0 and k > 2.5:
        d, r, r2 = _cells(x, 0.62, derm.seed)
        if zone == "head":
            c = (x - _still(sk.build)[1].p["head"]) / sk.build.head_h
            where = np.exp(-(((np.abs(c[:, 0]) - 0.10) / 0.16) ** 2 + ((c[:, 2] - 0.06) / 0.10) ** 2)) * (c[:, 1] > 0.15)
        else:
            where = 0.55 if zone.startswith("arm") else 0.4 * _s(-4, 6, x[:, 2] - _still(sk.build)[1].p["chest"][2]) if zone == "trunk" else 0.12
        size = 0.05 + 0.09 * r2
        mel = mel * (1 + 2.2 * derm.freckles * where * (r < 0.75) * _s(1.5 * size, 0.6 * size, np.linalg.norm(d, axis=1)))
    v = A[:, VEIN] * derm.veins * 2
    if v.max() > 0.05 and k > 2.0 and zone in veins(sk.build):
        near = np.min([_to_line(x, P) for P in veins(sk.build)[zone]], 0)
        ink = v * np.exp(-((near / 0.20) ** 2))
        oxy = oxy - 0.38 * np.clip(ink, 0, 1)
        blood = blood * (1 + 0.55 * np.clip(ink, 0, 1.2))
        height = height + 0.10 * np.clip(v - 0.25, 0, 1) * np.exp(-((near / 0.26) ** 2))
    if A[:, BUMPS].max() > 0.05 and k > 7:
        fade = _s(7, 16, k)
        for q in (5, 12):  # два вложенных рисунка: пупырышки лежат неровно, как волосяные луковицы
            d, r, r2 = _cells(x, 0.36, derm.seed + q)
            height = height + (0.012 + 0.014 * r2) * (r < 0.8) * fade * A[:, BUMPS] * np.exp(-((np.linalg.norm(d, axis=1) / 0.075) ** 2))
    if A[:, SWEAT].max() > 0.25 and k > 3:
        d, r, r2 = _cells(x, 1.15, derm.seed + 9)
        size = 0.10 + 0.13 * r2
        on = r < 0.85 * np.clip(A[:, SWEAT] - 0.25, 0, 1)
        q = np.linalg.norm(d, axis=1) / size
        drops = np.where(on & (q < 1), np.sqrt(np.maximum(1 - q * q, 0)), 0.0)
        height = height + 0.06 * drops * size / 0.15
    # Складки: кожа собралась — поперечные борозды, и чем сильнее, тем глубже.
    s = A[:, STRETCH]
    crease = np.zeros(len(x))
    gather = _s(-0.16, -0.62, s)
    if gather.max() > 0.02 and zone != "head":
        kind, _, n = zone.partition(".")
        s0 = _still(sk.build)[1]
        t = along(s0, x, CHAIN[kind] if kind == "trunk" else [f"{j}.{n}" for j in CHAIN[kind]]) if kind in CHAIN else x[:, 1] / 10
        if kind in ("arm", "leg"):  # складка — на той стороне, куда сустав гнётся
            a, b = s0.p[f"{CHAIN[kind][1]}.{n}"], 1 if kind == "arm" else -1
            gather = gather * _s(0.42, 0.20, np.abs(t - 1)) * _s(-1.0, 2.0, b * (x - a)[:, 1])
        elif kind == "trunk":
            gather = gather * (_s(0.3, 0.7, t) * _s(2.3, 1.7, t) + _s(2.7, 2.95, t))
        L = float(np.linalg.norm(s0.p[f"{CHAIN[kind][0]}.{n}"] - s0.p[f"{CHAIN[kind][1]}.{n}"])) if kind in ("arm", "leg") else 11.0
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * (t * L / (1.9 if kind == "arm" else 2.6)) + 0.5 * np.sin(x[:, 0] * 0.9))
        crease = gather * wave**5
    from .relief import draw

    T = draw(sk.build, zone, derm, x, k)
    return {"mel": mel * T.mel, "blood": np.clip(blood * T.blood, 0.08, 9), "oxy": np.clip(oxy, 0.3, 0.97), "height": height + T.height, "drops": drops,
            "crease": np.maximum(crease, T.crease), "hair": T.hair}
