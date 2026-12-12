"""Голова: череп и челюсть кольцами в системе головы, нос и уши — свои объёмы, черты лица —
детали на поверхности (рисуются, только если смотрят в камеру), волосы — шапка по черепу с прядями.

Единицы — высота головы hh, начало — сустав головы (rig: рост − 0,7 hh, на уровне мочки уха).
Макушка на +0,7, подбородок на −0,3, глаза на +0,2 — середина головы, как в академическом рисунке.
y — вперёд (лицо), x — вправо персонажа.

Черты лица — функции угла головы к камере: в профиль дальний глаз исчезает за переносицей, рот
сжимается к ближнему углу, нос выходит за силуэт — всё само, из 3D-точек.
"""

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

from .geom import X, Y, Z, unit, v3
from .volume import Section, Surface, densify

# (z, y центра, полуширина, полуглубина) в hh
SKULL = [
    (-0.30, 0.25, 0.05, 0.07),
    (-0.27, 0.16, 0.15, 0.2),
    (-0.14, 0.07, 0.28, 0.38),
    (0.02, 0.01, 0.335, 0.46),
    (0.20, -0.02, 0.365, 0.5),
    (0.38, -0.04, 0.365, 0.5),
    (0.54, -0.06, 0.32, 0.44),
    (0.65, -0.07, 0.21, 0.3),
    (0.70, -0.07, 0.07, 0.1),
]
EYE_Z, EYE_X = 0.2, 0.135
BROW_Z = 0.29
MOUTH_Z = -0.135
NOSE = [(0.21, 0.47, 0.045, 0.03), (0.12, 0.53, 0.05, 0.035), (0.04, 0.575, 0.065, 0.045), (0.0, 0.575, 0.06, 0.04), (-0.03, 0.54, 0.035, 0.03)]


@dataclass
class HeadStyle:
    """Внешность. hair: 'short' | 'bun' | 'none'; age: 0 — юный, 1 — старый (морщины, брови);
    look — точка взгляда в мире (None — прямо); smile −1…1; blink 0…1."""

    skin: object
    hair_mat: object = None
    hair: str = "short"
    iris: str = "4a3a5c"
    brow: str = "4a2e2a"
    lips: str = "b8615e"
    blush: str = "e2806e"
    age: float = 0.0
    nose: float = 0.82
    look: tuple = None
    smile: float = 0.0
    blink: float = 0.0
    width: float = 1.0

    def surfaces(self, sk, fig):
        return head_surfaces(sk, fig, self)


def _ring_point(z, x_frac, front=True, push=1.0):
    """Точка на кольце черепа на высоте z: x_frac — доля полуширины (−1…1), спереди/сзади."""
    zs = np.array([r[0] for r in SKULL])
    i = int(np.clip(np.searchsorted(zs, z) - 1, 0, len(SKULL) - 2))
    a, b = SKULL[i], SKULL[i + 1]
    t = (z - a[0]) / (b[0] - a[0])
    yc = a[1] + (b[1] - a[1]) * t
    w = a[2] + (b[2] - a[2]) * t
    d = a[3] + (b[3] - a[3]) * t
    x = x_frac * w
    y = yc + (1 if front else -1) * d * np.sqrt(max(0.0, 1 - x_frac * x_frac)) * push
    return v3(x, y, z)


def head_surfaces(sk, fig, st: HeadStyle):
    b = sk.build
    hh = b.head_h
    p0, R = sk.p["head"], sk.R["head"]
    nm = fig.name
    W = st.width

    def to(q):
        return p0 + R @ (np.asarray(q, float) * hh)

    rings = []
    for z, y, w, d in SKULL:
        rings.append(Section(to((0, y, z)), R @ X * w * W * hh, R @ Y * d * hh))
    head = Surface(f"{nm}.head", [densify(rings, 3)], st.skin, f"{nm}.head", streak=False,
                   joins=((f"{nm}.neck", sk.p["head"] + R @ v3(0, -0.03, -0.22) * hh, 0.3 * hh),),
                   tags={"style": st, "sk": sk})
    # Нос — короткая цепочка вдоль спинки.
    ns = []
    pts = [v3(0, y, z) for z, y, _, _ in NOSE]
    for i, (z, y, w, d) in enumerate(NOSE):
        a = pts[max(0, i - 1)]
        c = pts[min(len(pts) - 1, i + 1)]
        ax = unit(R @ (c - a))
        u = R @ X
        v = np.cross(ax, u)
        ns.append(Section(to((0, y - 0.02 * st.nose, z)), u * w * st.nose * hh, v * d * st.nose * hh))
    nose = Surface(f"{nm}.nose", [densify(ns, 2)], st.skin, f"{nm}.head", streak=False, line_w=0.7, over={f"{nm}.head": 0.6},
                   joins=((f"{nm}.head", to((0, 0.47, 0.21)), 0.09 * hh),), tags={"style": st})
    head.joins = head.joins + ((f"{nm}.nose", to((0, 0.47, 0.21)), 0.09 * hh),)
    ears = []
    for s in (1, -1):
        e = []
        for z, k in ((0.27, 0.35), (0.22, 0.95), (0.13, 1.0), (0.05, 0.75), (0.0, 0.35)):
            c = to((s * 0.355 * W, -0.06, z))
            e.append(Section(c, R @ Y * 0.075 * k * hh, R @ X * 0.025 * hh))
        n = "r" if s > 0 else "l"
        ears.append(Surface(f"{nm}.ear.{n}", [densify(e, 2)], st.skin, f"{nm}.head", streak=False, line_w=0.6,
                            over={f"{nm}.head": 1.0, **({f"{nm}.hair": 2.0} if st.hair == "short" else {})},
                            joins=((f"{nm}.head", to((s * 0.34 * W, -0.06, 0.13)), 0.08 * hh),)))
    head.decor.append(_face)
    out = [head, nose] + ears
    if st.hair != "none" and st.hair_mat is not None:
        out += _hair(sk, fig, st, to, R, hh)
    return out


def _faces(cam, point, normal):
    view = cam.view_dir(np.asarray(point, float)[None])[0]
    return float(-np.dot(unit(normal), view))


def _face(leaf, p, cam, light):
    """Черты лица поверх заливки головы (внутри её видимой области)."""
    from .look import brush_line, fill

    st, sk = p.surf.tags["style"], p.surf.tags["sk"]
    b = sk.build
    hh = b.head_h
    p0, R = sk.p["head"], sk.R["head"]
    W = st.width

    def to(q):
        return p0 + R @ (np.asarray(q, float) * hh)

    k = cam.scale_at(p0)
    px = hh * k  # пикселей на высоту головы
    lw = float(np.clip(0.012 * px, 0.6, 4.0))
    m = st.skin
    # Румянец и тёплый полутон щёк.
    for s in (1, -1):
        c = to(_ring_point(0.04, s * 0.55 / W * W, True, 0.98))
        f = _faces(cam, c, R @ unit(v3(s * 0.55, 0.8, 0)))
        if f > 0.05:
            uv = cam.xy(c[None])[0]
            leaf.glow(uv[0], uv[1], 0.12 * px, 0.08 * px, st.blush, 0.32 * min(1, f * 2))
    # Глаза.
    look = st.look
    for s in (1, -1):
        c3 = to(_ring_point(EYE_Z, s * EYE_X / 0.365, True, 0.955))
        nrm = R @ unit(v3(s * 0.32, 1.0, 0.05))
        f = _faces(cam, c3, nrm)
        if f < 0.08:
            continue
        a = min(1.0, (f - 0.08) * 4)
        ex, ey = R @ X, R @ Z
        wdt, hgt = 0.072 * hh, 0.034 * hh * (1 - st.blink)
        # Миндалина: верхнее веко выше и круче, нижнее — пологое.
        ang = np.linspace(0, np.pi, 9)
        top = [c3 + ex * (np.cos(t) * wdt) + ey * (np.sin(t) * hgt * 1.05) + nrm * 0.01 * hh for t in ang]
        bot = [c3 + ex * (np.cos(t) * wdt) - ey * (np.sin(t) * hgt * 0.7) + nrm * 0.01 * hh for t in ang[::-1]]
        uv = cam.xy(np.array(top + bot))
        if st.blink < 0.85:
            poly = Polygon(uv).buffer(0)
            fill(leaf, poly, "f6ece6", 0.92 * a)
            # Радужка: смещается к точке взгляда.
            g = np.zeros(2)
            if look is not None:
                d = unit(v3(look) - c3)
                g = np.array([np.dot(d, ex), np.dot(d, ey)]) * np.array([0.55, 0.5])
            ic = c3 + ex * (g[0] * wdt) + ey * (g[1] * hgt) + nrm * 0.012 * hh
            iu = cam.xy(ic[None])[0]
            r = 0.03 * hh * k
            from shapely.geometry import Point

            iris = Point(*iu).buffer(r).intersection(poly)
            fill(leaf, iris, st.iris, 0.95 * a)
            fill(leaf, Point(*iu).buffer(r * 0.5).intersection(poly), "1a1424", 0.95 * a)
            hl = iu + np.array([-0.35, -0.4]) * r
            leaf.dot(hl[0], hl[1], max(0.6, r * 0.28), max(0.6, r * 0.28), "ffffff", 0.9 * a)
            # тень века на белке
            lid = Polygon(np.vstack([uv[:9], (uv[:9] + np.array([0, 0.35 * r]))[::-1]])).buffer(0).intersection(poly)
            fill(leaf, lid, m.shade, 0.35 * a)
        brush_line(leaf, uv[:9], "2a1a26", lw * 1.6, 0.9 * a, tin=0.2, tout=0.35)  # линия ресниц
        if st.blink < 0.85:
            brush_line(leaf, uv[9:], m.deep, lw * 0.6, 0.35 * a, tin=0.4, tout=0.4)
        crease = [c3 + ex * (np.cos(t) * wdt * 0.95) + ey * (np.sin(t) * hgt * 1.9 + 0.006 * hh) + nrm * 0.01 * hh for t in ang[1:-1]]
        brush_line(leaf, cam.xy(np.array(crease)), m.shade, lw * 0.7, 0.45 * a, tin=0.4, tout=0.4)
        # Бровь.
        bz = BROW_Z + 0.01 * st.smile
        brow = [to(_ring_point(bz + 0.012 * np.sin(np.pi * t) - 0.01 * t, s * (0.06 + 0.17 * t) / 0.365, True, 0.99)) for t in np.linspace(0, 1, 6)]
        bw = lw * (2.2 - 0.8 * st.age)
        brush_line(leaf, cam.xy(np.array(brow)), st.brow, bw, 0.85 * a, tin=0.15, tout=0.55)
        if st.age > 0.3:
            for j in range(3):
                crow = [c3 + ex * (s * (wdt * 1.25 + 0.012 * hh * i)) + ey * ((j - 1) * 0.018 * hh + 0.004 * hh * i) for i in range(3)]
                brush_line(leaf, cam.xy(np.array(crow)), m.shade, lw * 0.6, 0.35 * st.age * a, tin=0.5, tout=0.5)
    # Рот.
    mc = to(_ring_point(MOUTH_Z, 0.0, True, 0.99))
    f = _faces(cam, mc, R @ Y)
    if f > 0.05:
        a = min(1.0, f * 3)
        pts = []
        for t in np.linspace(-1, 1, 9):
            z = MOUTH_Z + st.smile * 0.02 * (t * t) - 0.004 * (1 - t * t)
            pts.append(to(_ring_point(z, t * 0.085 / 0.28, True, 0.995)))
        uv = cam.xy(np.array(pts))
        vis = [_faces(cam, q, R @ unit(v3(t * 0.6, 1, 0))) > 0.02 for q, t in zip(pts, np.linspace(-1, 1, 9))]
        uv = uv[np.array(vis)]
        if len(uv) >= 2:
            brush_line(leaf, uv, "5a2a34", lw * 1.3, 0.85 * a, tin=0.25, tout=0.25)
            lower = [to(_ring_point(MOUTH_Z - 0.03, t * 0.05 / 0.28, True, 0.99)) for t in np.linspace(-1, 1, 5)]
            lu = cam.xy(np.array(lower))
            brush_line(leaf, lu, st.lips, lw * 2.4, 0.35 * a, tin=0.4, tout=0.4)
            up = [to(_ring_point(MOUTH_Z + 0.025, t * 0.06 / 0.28, True, 0.995)) for t in np.linspace(-1, 1, 5)]
            brush_line(leaf, cam.xy(np.array(up)), st.lips, lw * 1.3, 0.3 * a, tin=0.4, tout=0.4)
        if st.age > 0.3:
            for s in (1, -1):
                fold = [to(_ring_point(z, s * (0.16 + 0.05 * (0.02 - z) / 0.2) / 0.3, True, 0.99)) for z in np.linspace(0.02, -0.16, 4)]
                brush_line(leaf, cam.xy(np.array(fold)), m.shade, lw * 0.9, 0.4 * st.age * a, tin=0.3, tout=0.5)
    # Ноздри и тень под носом.
    for s in (1, -1):
        nq = to((s * 0.035 * st.nose, 0.53, -0.015))
        if _faces(cam, nq, R @ unit(v3(s * 0.3, 0.6, -0.7))) > 0.0:
            uv = cam.xy(nq[None])[0]
            leaf.dot(uv[0], uv[1], 0.012 * px, 0.008 * px, m.deep, 0.6)


def _hair(sk, fig, st, to, R, hh):
    """Волосы: шапка по черепу с запасом; спереди линия роста волос, у висков — ниже,
    сзади — до затылка. Пряди — линиями от макушки по поверхности."""
    nm = fig.name
    rings = []
    W = st.width
    ease = 0.035
    for z, y, w, d in SKULL[3:]:
        # Спереди волосы начинаются от линии роста: центр кольца уходит назад, глубина меньше.
        if z < 0.45:
            back = (0.45 - z) / 0.45
            yc = y - d * back * 0.62
            dd = d * (1 - back * 0.45) + ease
        else:
            yc, dd = y, d + ease
        rings.append(Section(to((0, yc, z)), R @ X * (w * W + ease) * hh, R @ Y * dd * hh))
    rings.insert(0, Section(to((0, -0.22, -0.08)), R @ X * 0.25 * W * hh, R @ Y * 0.2 * hh))
    rings.append(Section(to((0, -0.07, 0.735)), R @ X * 0.05 * hh, R @ Y * 0.07 * hh))
    chains = [densify(rings, 3)]
    chains += _locks(st, to, R, hh, ease)
    if st.hair == "bun":
        c = to((0, -0.42, 0.42))
        ax = R @ unit(v3(0, -1, 0.3))
        bun = [Section(c + ax * t * 0.16 * hh, R @ X * k * 0.17 * hh, np.cross(ax, R @ X) * k * 0.15 * hh) for t, k in ((-0.6, 0.6), (-0.2, 1.0), (0.3, 0.95), (0.7, 0.5))]
        chains.append(densify(bun, 2))
    over = {f"{nm}.head": 2.5}
    if st.hair != "short":
        over[f"{nm}.ear"] = 2.0  # длинные волосы закрывают уши; короткая стрижка — уши поверх
    hair = Surface(f"{nm}.hair", chains, st.hair_mat, f"{nm}.hair", streak=False, line_w=0.9, over=over,
                   joins=((f"{nm}.head", to((0, 0.1, 0.4)), 0.4 * hh),), tags={"style": st, "sk": sk})
    hair.decor.append(_strands)
    return [hair]


def _cap_point(z, phi, ease):
    """Точка на шапке волос (система головы, hh): phi — азимут от лица (0) к затылку (π), z — высота."""
    zs = np.array([r[0] for r in SKULL])
    i = int(np.clip(np.searchsorted(zs, z) - 1, 0, len(SKULL) - 2))
    a, b = SKULL[i], SKULL[i + 1]
    t = (z - a[0]) / (b[0] - a[0])
    yc, w, d = (a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t)
    p = v3(np.sin(phi) * (w + ease), yc + np.cos(phi) * (d + ease), z)
    n = unit(v3(np.sin(phi) / (w + ease), np.cos(phi) / (d + ease), 0.25 * (z - 0.3)))
    return p, n


def _locks(st, to, R, hh, ease):
    """Пряди — короткие сужающиеся цепочки от шапки: чёлка над лбом, пряди у висков и на затылке.
    Они часть той же поверхности (одна заливка), но дают силуэту зубцы, а лбу — край чёлки."""
    if st.hair != "short":
        return []
    rng = np.random.default_rng(int(st.seed) if hasattr(st, "seed") else 5)
    spec = []
    for k in range(9):  # чёлка
        phi = -0.95 + 1.9 * k / 8 + rng.uniform(-0.06, 0.06)
        spec.append((0.5, phi, 0.2 + rng.uniform(-0.03, 0.04), v3(0, 0.35, -1), 0.06))
    for s in (1, -1):  # виски
        for k in range(3):
            spec.append((0.38 + 0.06 * k, s * (1.25 + 0.2 * k), 0.15, v3(0, 0.1, -1), 0.06))
    for k in range(9):  # затылок
        phi = np.pi - 1.4 + 2.8 * k / 8
        spec.append((0.18 + rng.uniform(-0.02, 0.03), phi, 0.15 + rng.uniform(0, 0.05), v3(0, -0.15, -1), 0.07))
    for k in range(4):  # вихор на макушке
        spec.append((0.66, np.pi * 0.85 + k * 0.5, 0.12, v3(0, -0.6, 0.6), 0.05))
    out = []
    for z, phi, L, down, w in spec:
        p, n = _cap_point(z, phi, ease)
        d = unit(n * 0.25 + unit(down))
        secs = []
        for t, k in ((0.0, 1.0), (0.35, 0.85), (0.7, 0.5), (1.0, 0.12)):
            c = p + n * (0.012 * (1 - t)) + d * L * t
            u = unit(np.cross(d, n))
            secs.append(Section(to(c), R @ u * w * k * hh, R @ n * w * 0.45 * k * hh))
        out.append(secs)
    return out


def _strands(leaf, p, cam, light):
    from .look import brush_line

    st, sk = p.surf.tags["style"], p.surf.tags["sk"]
    hh = sk.build.head_h
    p0, R = sk.p["head"], sk.R["head"]

    def to(q):
        return p0 + R @ (np.asarray(q, float) * hh)

    k = cam.scale_at(p0)
    lw = float(np.clip(0.008 * hh * k, 0.5, 2.5))
    m = p.surf.mat
    rng = np.random.default_rng(7)
    crown = v3(0, -0.12, 0.72)
    for i in range(22):
        ang = -np.pi + 2 * np.pi * (i + rng.uniform(-0.3, 0.3)) / 22
        end_z = 0.42 if abs(ang) < 0.6 else (0.2 if abs(ang) < 1.9 else -0.02)
        pts = []
        for t in np.linspace(0.05, 1, 7):
            z = 0.72 + (end_z - 0.72) * t
            r = np.sin(np.pi / 2 * t)
            x = np.sin(ang) * r * 0.4
            y = -0.07 + np.cos(ang) * r * 0.52
            q = v3(x, y, z)
            pts.append(to(q))
        n = R @ unit(v3(np.sin(ang), np.cos(ang), 0.8))
        f = _faces(cam, pts[3], n)
        if f < 0.05:
            continue
        brush_line(leaf, cam.xy(np.array(pts)), m.deep if i % 3 else (m.sheen or m.lit), lw, 0.35 * min(1, f * 3), tin=0.3, tout=0.6)
