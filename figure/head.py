"""Голова: череп, скулы, челюсть, глазницы, нос, губы и уши одним полем плоти; черты лица —
линии и пятна по 3D-точкам этой поверхности; волосы — пряди, растущие от макушки по коже головы.

Единицы — высота головы hh, начало — сустав головы (rig: рост − 0,7 hh, на уровне мочки уха).
Макушка на +0,7, подбородок на −0,3, глаза на +0,2 — середина головы, как в академическом рисунке.
y — вперёд (лицо), x — вправо персонажа. Голова твёрдая, поэтому сетка считается один раз
на внешность и дальше только поворачивается.

Возраст, пол и телосложение меняют форму, а не только морщины: у мужчины тяжелее брови и угол
челюсти, у ребёнка лицо ниже и мягче, у старика западают щёки и отвисает овал.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from shapely.geometry import Polygon

from .. import _native
from .geom import X, Y, Z, unit, v3
from .skin import Sheet, smoothstep
from .volume import Section, Surface, densify

# Свод черепа кольцами — для шапок и платков: (z, y центра, полуширина, полуглубина) в hh.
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
EYE = (0.146, 0.330, 0.198)  # центр глазного яблока
EYE_R = 0.077
SCALP = v3(0, -0.05, 0.34)  # центр свода: отсюда меряется кожа головы под волосами
CELL = {"head": 0.30, "hair": 0.42}  # шаг сетки, см


@dataclass
class HeadStyle:
    """Внешность. hair: 'short' — короткая стрижка, 'bob' — до челюсти, 'bun' — собраны в пучок, 'none';
    age: 0 — юный, 1 — старый; look — точка взгляда в мире (None — прямо); smile −1…1; blink 0…1;
    nose, jaw — множители размера носа и челюсти; seed — свои пряди у каждого персонажа."""

    skin: object
    hair_mat: object = None
    hair: str = "short"
    iris: str = "5a4034"
    brow: str = "4a2e2a"
    lips: str = "b8615e"
    blush: str = "e2806e"
    age: float = 0.0
    nose: float = 0.82
    look: tuple = None
    smile: float = 0.0
    blink: float = 0.0
    width: float = 1.0
    jaw: float = 1.0
    seed: int = 5

    def surfaces(self, sk, fig):
        return head_surfaces(sk, fig, self)


# ------------------------------------------------------------------ форма
def _features(fem, young, age, nose, jaw):
    """Объёмы головы: (узлы (x, y, z, полуширина, полутолщина), ось ширины, k, пара?, вычесть?) в hh."""
    m = 1 - fem  # мужские черты
    j = jaw * (0.96 - 0.12 * fem - 0.14 * young)
    n = nose / 0.82 * (1 - 0.16 * fem - 0.28 * young)
    brow = (0.40 + 0.50 * m) * (1 - 0.6 * young)
    full = 1 + 0.10 * young + 0.04 * fem - 0.16 * age  # полнота щёк
    lip = 1 + 0.18 * fem - 0.35 * age
    low = 0.02 * young  # у ребёнка лицо ниже
    return [
        ([(0, -0.22, 0.36, 0.345, 0.325), (0, 0.0, 0.385, 0.365, 0.318), (0, 0.15, 0.375, 0.335, 0.285)], X, 0.05, False, False),
        ([(0, -0.23, 0.20, 0.27, 0.24), (0, -0.14, 0.02, 0.21, 0.20)], X, 0.08, False, False),
        ([(0, 0.16, 0.27, 0.300, 0.250), (0, 0.19, 0.11, 0.262, 0.226), (0, 0.205, -0.04, 0.215 * full, 0.206),
          (0, 0.225, -0.16, 0.150 * j, 0.165)], X, 0.05, False, False),
        ([(0.045, 0.392, 0.276, 0.034 * brow, 0.034 * brow), (0.13, 0.388, 0.294, 0.040 * brow, 0.036 * brow),
          (0.225, 0.310, 0.286, 0.042 * brow, 0.036 * brow)], Z, 0.04, True, False),
        ([(0.150, 0.325, 0.095, 0.062, 0.050 * full), (0.240, 0.240, 0.120, 0.060, 0.052), (0.315, 0.09, 0.150, 0.045, 0.040)], Z, 0.06, True, False),
        # нижняя челюсть: ветвь от уха, угол, тело к подбородку
        ([(0.298, -0.03, 0.10, 0.045, 0.07), (0.286 * j, -0.01, -0.03, 0.046, 0.066 * j), (0.246 * j, 0.06, -0.128, 0.052 * j, 0.058),
          (0.150 * j, 0.215, -0.205, 0.056 * j, 0.056), (0.0, 0.320, -0.230, 0.062, 0.060)], X, 0.07, True, False),
        ([(0.235, 0.09, 0.06, 0.085 * full, 0.12), (0.195, 0.14, -0.07, 0.080 * full, 0.11)], X, 0.07, True, False),
        ([(-0.045 * j, 0.350, -0.236, 0.050 * j, 0.044 + 0.008 * m), (0.045 * j, 0.350, -0.236, 0.050 * j, 0.044 + 0.008 * m)], Z, 0.045, False, False),
        ([(0, 0.24, -0.185, 0.145 * j, 0.07), (0, 0.04, -0.125, 0.20, 0.10)], X, 0.06, False, False),
        # височная ямка и впадина под скулой у взрослого заполнены, у старика видны
        ([(0.270, 0.14, 0.235, 0.050, 0.085), (0.290, 0.00, 0.215, 0.045, 0.080)], X, 0.07, True, False),
        ([(0.195, 0.215, 0.005, 0.060 * full, 0.090 * full), (0.160, 0.235, -0.100, 0.055 * full, 0.085 * full)], X, 0.08, True, False),
        # наружный край глазницы — от брови к скуле; мягкие ткани у угла рта
        ([(0.232, 0.284, 0.264, 0.040, 0.034), (0.250, 0.252, 0.200, 0.036, 0.034), (0.246, 0.240, 0.135, 0.044, 0.040)], X, 0.07, True, False),
        ([(0.120, 0.325, -0.035, 0.050 * full, 0.050), (0.118, 0.318, -0.110, 0.052 * full, 0.050), (0.105, 0.310, -0.180, 0.050 * full, 0.050)],
         X, 0.06, True, False),
        # брыли: овал опускается с возрастом
        ([(0.205, 0.165, -0.165, 0.050 * max(age, 0.05), 0.055 * max(age, 0.05)), (0.150, 0.250, -0.205, 0.040 * max(age, 0.05), 0.040 * max(age, 0.05))],
         X, 0.05, True, False),
        ([(0.092, 0.450, 0.200, 0.036, 0.032), (0.165, 0.432, 0.198, 0.034, 0.028)], Z, 0.08, True, True),
        # веки и мягкое вокруг глаза: яблоко лежит в подушке, а не в яме
        ([(0.098, 0.352, 0.244, 0.022, 0.020), (0.150, 0.362, 0.252, 0.026, 0.022), (0.205, 0.322, 0.240, 0.030, 0.026)], Z, 0.045, True, False),
        ([(0.098, 0.356, 0.158, 0.022, 0.020), (0.150, 0.360, 0.146, 0.026, 0.024), (0.208, 0.312, 0.158, 0.030, 0.028)], Z, 0.045, True, False),
        ([(*EYE, EYE_R, EYE_R)], X, 0.035, True, False),
        ([(0, 0.402, 0.240, 0.032, 0.034), (0, 0.418 + 0.012 * n, 0.165, 0.030 * n, 0.046 * n), (0, 0.436 + 0.030 * n, 0.090 - low, 0.036 * n, 0.050 * n),
          (0, 0.440 + 0.036 * n, 0.048 - low, 0.045 * n, 0.042 * n)], X, 0.028, False, False),
        ([(0.034 * n, 0.420 + 0.022 * n, 0.030 - low, 0.032 * n, 0.028 * n), (0.052 * n, 0.404, 0.032 - low, 0.026 * n, 0.032 * n)], X, 0.02, True, False),
        ([(0, 0.436, 0.022 - low, 0.022 * n, 0.026 * n), (0, 0.400, -0.010 - low, 0.040, 0.030), (0, 0.392, -0.050 - low, 0.040, 0.026)], X, 0.026, False, False),
        ([(-0.068, 0.355, -0.108 - low, 0.070, 0.050), (0, 0.374, -0.108 - low, 0.075, 0.054), (0.068, 0.355, -0.108 - low, 0.070, 0.050)], Z, 0.045, False, False),
        ([(-0.080, 0.390, -0.120, 0.013 * lip, 0.014), (-0.028, 0.421, -0.104, 0.022 * lip, 0.019 * lip), (0, 0.424, -0.108, 0.020 * lip, 0.019 * lip),
          (0.028, 0.421, -0.104, 0.022 * lip, 0.019 * lip), (0.080, 0.390, -0.120, 0.013 * lip, 0.014)], Z, 0.014, False, False),
        ([(-0.066, 0.390, -0.136, 0.013 * lip, 0.014), (0, 0.418, -0.149, 0.027 * lip, 0.021 * lip), (0.066, 0.390, -0.136, 0.013 * lip, 0.014)], Z, 0.014, False, False),
        ([(-0.045, 0.424, -0.192, 0.016, 0.018), (0.045, 0.424, -0.192, 0.016, 0.018)], Z, 0.03, False, True),
        # ухо: раковина, завиток, полость
        ([(0.350, -0.055, 0.215, 0.062, 0.022), (0.364, -0.070, 0.140, 0.060, 0.022), (0.346, -0.045, 0.052, 0.034, 0.021)], Y, 0.018, True, False),
        ([(0.352, 0.002, 0.165, 0.014, 0.014), (0.368, 0.004, 0.232, 0.016, 0.016), (0.386, -0.055, 0.264, 0.017, 0.017),
          (0.392, -0.120, 0.222, 0.017, 0.017), (0.380, -0.112, 0.130, 0.015, 0.015), (0.358, -0.060, 0.045, 0.018, 0.016)], Y, 0.008, True, False),
        ([(0.392, -0.035, 0.170, 0.026, 0.022), (0.390, -0.045, 0.125, 0.030, 0.022)], Y, 0.012, True, True),
    ]


def _flesh(spec, hh, width):
    """Одна зона плоти из объёмов в hh → поле в сантиметрах системы головы."""
    from .anatomy import _curve

    rows, counts, ks = [], [], []
    for nodes, u, k, pair, carve in spec:
        q = np.array(nodes, float)
        for s in (1, -1) if pair else (1,):
            P = q[:, :3] * v3(s * width, 1, 1) * hh
            r = np.maximum(q[:, 3:5] * hh, 0.05)
            row = _curve(P, np.tile(v3(u) * v3(s, 1, 1), (len(q), 1)), r)
            row[:, 6:] = np.maximum(row[:, 6:], 0.05)
            rows.append(row)
            counts.append(len(row))
            ks.append((-1 if carve else 1) * k * hh * 1.35)
    return _native.Flesh([(np.vstack(rows), np.array(counts), np.array(ks), [], [])])


@dataclass(frozen=True)
class _Look:
    """Всё, от чего зависит форма головы, — ключ кэша сеток."""

    hh: float
    fem: float
    young: float
    age: float
    nose: float
    jaw: float
    width: float
    hair: str
    seed: int


def _look_of(sk, st):
    b = sk.build
    return _Look(round(b.head_h, 3), float(b.sex == "f"), round(1 - b.grown, 3), round(st.age, 2), round(st.nose, 3),
                 round(st.jaw, 3), round(st.width, 3), st.hair if st.hair_mat is not None else "none", int(st.seed))


@lru_cache(32)
def _solid(q: _Look):
    return _flesh(_features(q.fem, q.young, q.age, q.nose, q.jaw), q.hh, q.width)


@lru_cache(32)
def _head_mesh(q: _Look):
    """Сетка головы в её системе, см. Ямки лица — мягкие тени, а не складки: на общем плане глазницы
    иначе читаются как очки."""
    v, n, hollow, tri = _solid(q).skin(0, CELL["head"] * q.hh / 23.5, 0.5)
    return Sheet(v, n, hollow * (0.30 + 0.35 * q.age), tri)


@lru_cache(4096)
def _on_face(q: _Look, x, z, lift=0.0):
    """Точка кожи лица против (x, z), hh: луч вперёд из глубины головы."""
    o = v3(x * q.width * 0.55, 0.05, z)
    d = unit(v3(x * q.width, 0.42, z) - o)
    t = _solid(q).exits(0, (o * q.hh)[None], d[None], 25.0)[0]
    p = o + d * ((t if np.isfinite(t) else 0.4 * q.hh) / q.hh + lift)
    return p


# ------------------------------------------------------------------ волосы
@lru_cache(32)
def _scalp(q: _Look):
    """Радиус кожи головы от SCALP по направлениям: сетка (азимут от лица, высота)."""
    az, el = np.linspace(-np.pi, np.pi, 73), np.linspace(-1.3, np.pi / 2, 37)
    A, E = np.meshgrid(az, el)
    D = np.stack([np.sin(A) * np.cos(E), np.cos(A) * np.cos(E), np.sin(E)], -1)
    # Уши и нос волосам не опора: берётся только свод и лицо без них.
    base = [f for i, f in enumerate(_features(q.fem, q.young, 0.0, q.nose, q.jaw)) if i in (0, 1, 2, 5, 6)]
    t = _flesh(base, q.hh, q.width).exits(0, np.tile(SCALP * q.hh, (D.size // 3, 1)), D.reshape(-1, 3), 30.0)
    return az, el, np.nan_to_num(t, nan=0.4 * q.hh).reshape(A.shape) / q.hh


def _radius(q, d):
    az, el, r = _scalp(q)
    a, e = np.arctan2(d[0], d[1]), np.arcsin(np.clip(d[2], -1, 1))
    x = np.clip((a - az[0]) / (az[1] - az[0]), 0, len(az) - 1.001)
    y = np.clip((e - el[0]) / (el[1] - el[0]), 0, len(el) - 1.001)
    i, j = int(x), int(y)
    u, v = x - i, y - j
    return (r[j, i] * (1 - u) + r[j, i + 1] * u) * (1 - v) + (r[j + 1, i] * (1 - u) + r[j + 1, i + 1] * u) * v


def _dir(az, el):
    a, e = np.radians(az), np.radians(el)
    return v3(np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e))


def _lock(q, az, el, flow, length, w, lift=(0.012, 0.03, 0.01), steps=5, thick=0.5, fall=None, root=0.72):
    """Прядь: растёт из (az, el) по коже головы вдоль flow(точка, доля) и сужается к кончику.
    fall — ниже этой высоты прядь отпускает кожу и висит, root — её толщина у корня."""
    d = _dir(az, el)
    P, n = [], []
    p = SCALP + d * (_radius(q, d) + lift[0])
    for i in range(steps):
        t = i / (steps - 1)
        P.append(p)
        n.append(d)
        f = v3(flow(p, t))
        hang = fall is not None and p[2] < fall
        if not hang:
            f = f - d * (f @ d)
        p = p + unit(f, v3(0, 0, -1)) * length / (steps - 1)
        e = unit(p - SCALP)
        rad = _radius(q, e) + np.interp((i + 1) / (steps - 1), (0, 0.5, 1), lift)
        if not hang or np.linalg.norm(p - SCALP) < rad:
            p = SCALP + e * rad
        d = e
    P, n = np.array(P), np.array(n)
    t = np.linspace(0, 1, steps)
    size = w * np.interp(t, (0, 0.25, 0.65, 1.0), (root, 1.0, 0.86, 0.16))
    ax = np.gradient(P, axis=0)
    u = np.cross(ax, n)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    return P, u, np.stack([size, size * thick], 1)


def _hair_spec(q):
    """Пряди причёски. Каждая — веретено со своей осью ширины."""
    rng = np.random.default_rng(q.seed)
    jit = lambda a: rng.uniform(-a, a)  # noqa: E731
    out = []
    crown = v3(0.03, -0.26, 0.70)

    def add(*a, k=0.012, **kw):
        out.append((*_lock(q, *a, **kw), k))

    def cap(nodes, k=0.03):
        a = np.array(nodes, float)
        out.append((a[:, :3], np.tile(X, (len(a), 1)), a[:, 3:], k))

    if q.hair == "bun":
        cap([(0, -0.24, 0.37, 0.368, 0.350), (0, -0.03, 0.405, 0.390, 0.345), (0, 0.12, 0.425, 0.340, 0.300)])
        # Линия роста волос — дуга от виска к виску, а не срез по лбу.
        face = np.array([(0, 0.24, 0.170), (0, 0.66, 0.170)])
        out.append((face, np.tile(X, (2, 1)), np.array([[0.262, 0.375], [0.262, 0.375]]), -0.02))
        knot = v3(0, -0.60, 0.46)

        def back(p, t):
            return knot - p

        # Линия роста: мысок посередине, залысины над висками, спуск перед ухом. У корня прядь тонкая —
        # край причёски выходит из кожи, а не надет на неё.
        for az in np.linspace(-104, 104, 37):
            el = np.interp(abs(az), (0, 9, 26, 46, 62, 84, 104), (35, 38, 39, 30, 9, -4, -16)) + jit(1.6)
            add(az + jit(1.2), el, back, np.interp(abs(az), (0, 104), (0.88, 0.54)), 0.046, lift=(-0.012, 0.046, 0.035), steps=8, root=0.34)
        for az in np.linspace(118, 242, 13):
            add(az + jit(2), -26 + jit(3), back, 0.42, 0.045, lift=(0.0, 0.02, 0.02), steps=6)
        for s in (1, -1):  # пушок перед ухом: волосы сходят на нет, а не обрываются
            for az, el, L in ((66, 10, 0.20), (74, 6, 0.24), (82, 2, 0.22)):
                add(s * az, el, lambda p, t: (0, -0.15, -1), L, 0.026, lift=(0.0, 0.010, 0.0), steps=5)
        c = v3(0, -0.545, 0.44)
        out.append((np.array([c + v3(0, 0.05, 0), c + v3(0, -0.07, 0.01)]), np.tile(X, (2, 1)), np.array([[0.135, 0.125], [0.12, 0.11]]), 0.02))
        a = np.linspace(0, 2 * np.pi * 1.35, 12)
        r = np.linspace(0.145, 0.06, 12)
        coil = np.stack([c[0] + r * np.cos(a), c[1] - 0.05 - 0.09 * (a / a[-1]), c[2] + r * np.sin(a)], 1)
        out.append((coil, np.tile(-Y, (12, 1)), np.tile([0.046, 0.05], (12, 1)), 0.006))
        return out[:1] + out[2:] + out[1:2]  # вычитание — последним, поверх всех прядей

    if q.hair == "bob":
        cap([(0, -0.23, 0.36, 0.362, 0.345), (0, -0.02, 0.395, 0.384, 0.336), (0, 0.10, 0.425, 0.335, 0.300)])
        part = 0.10

        def side(p, t):
            s = 1 if p[0] > part - 0.02 else -1
            wide = np.interp(p[1], (-0.25, 0.05), (0.1, 0.9))  # на затылке волосы падают прямо
            return s * wide * max(0.0, 1 - 1.5 * t), 0.35 * max(0.0, 0.5 - t), -1.0

        for el, n in ((74, 9), (52, 19), (32, 23), (10, 23)):
            lo = np.interp(el, (8, 30, 52, 74), (66, 50, 28, 10))
            # Кончики всех рядов — на одной высоте: длина от корня, у макушки ещё и путь вбок.
            up = np.sin(np.radians(el))
            L = 0.34 + 0.38 * up + 0.20 + 0.40 * up * up
            for az in np.linspace(lo, 360 - lo, n) + jit(3):
                a = (az + 180) % 360 - 180
                add(a + jit(2.5), el + jit(3), side, L + jit(0.025), 0.064, lift=(0.012, 0.055, 0.075), steps=9, fall=0.02, thick=0.6)
        for i, az in enumerate((26, 14, 2, -10, -22, -34)):  # чёлка на две стороны от пробора
            s = 1 if az > 8 else -1
            add(az, 44, lambda p, t, s=s: (s * (1.0 - 0.6 * t), 0.35 * (1 - t), -0.45 - 0.9 * t), 0.66, 0.052, lift=(0.012, 0.05, 0.02), steps=7)
        return out

    # короткая стрижка: виски и затылок короткие, верх длиннее и зачёсан набок
    cap([(0, -0.22, 0.36, 0.350, 0.332), (0, -0.02, 0.39, 0.371, 0.325), (0, 0.115, 0.425, 0.325, 0.290)])
    thin = 1 - 0.25 * q.age

    def down(p, t):
        away = p - crown
        return 0.5 * away[0], -0.25 + 0.2 * away[1], -1.0

    for el, n, L, w in ((-20, 13, 0.15, 0.040), (-2, 15, 0.20, 0.046), (18, 17, 0.24, 0.052), (38, 17, 0.27, 0.058)):
        lo = np.interp(el, (-20, -2, 18, 38), (112, 96, 74, 66))
        for az in np.linspace(lo, 360 - lo, n):
            add((az + jit(3) + 180) % 360 - 180, el + jit(3), down, L + jit(0.02), w * thin, lift=(0.0, 0.016, 0.004), steps=5)
    for s in (1, -1):  # бакенбарды
        for i, y in enumerate((68, 78)):
            add(s * y, 4 - 4 * i, lambda p, t: (0, 0.06, -1), 0.19 - 0.03 * i, 0.026 * thin, lift=(0.0, 0.008, 0.0), steps=4)

    def sweep(p, t):
        return 0.75 + 0.25 * t, 0.62 - 0.9 * t, 0.10 - 0.55 * t

    for y0, n, L in ((-0.20, 7, 0.34), (-0.05, 8, 0.34), (0.10, 8, 0.32)):
        for x0 in np.linspace(-0.27, 0.27, n):
            d = unit(v3(x0 + jit(0.02), y0 + jit(0.02), 0.69) - SCALP)
            az, el = np.degrees(np.arctan2(d[0], d[1])), np.degrees(np.arcsin(d[2]))
            add(az, el, sweep, L + jit(0.03), 0.060 * thin, lift=(0.014, 0.05, 0.012), steps=6, thick=0.6)
    for az in np.linspace(-52, 46, 10):  # чёлка: поднимается от линии роста и ложится набок
        add(az + jit(2), np.interp(abs(az), (0, 50), (27, 20)) + jit(1.5),
            lambda p, t: (0.85, 0.15 - 0.5 * t, 0.75 - 1.5 * t), 0.27 + jit(0.03), 0.050 * thin,
            lift=(0.0, 0.062, 0.020), steps=6, thick=0.62)
    return out


def _flesh_hair_rows(spec, hh, width):
    from .anatomy import _curve

    rows, counts, ks = [], [], []
    for P, u, r, k in spec:
        row = _curve(P * v3(width, 1, 1) * hh, u, r * hh, per=2)
        row[:, 6:] = np.maximum(row[:, 6:], 0.08)
        rows.append(row)
        counts.append(len(row))
        ks.append(k * hh)  # отрицательный — вычитание
    return _native.Flesh([(np.vstack(rows), np.array(counts), np.array(ks), [], [])])


@lru_cache(32)
def _hair_mesh(q: _Look):
    return Sheet(*_flesh_hair_rows(_hair_spec(q), q.hh, q.width).skin(0, CELL["hair"] * q.hh / 23.5, 0.5))


# ------------------------------------------------------------------ сборка
def _place(sheet, p0, R):
    return Sheet(p0 + sheet.v @ R.T, sheet.n @ R.T, sheet.hollow, sheet.tri)


def head_surfaces(sk, fig, st: HeadStyle):
    hh = sk.build.head_h
    p0, R = sk.p["head"], sk.R["head"]
    nm = fig.name
    q = _look_of(sk, st)
    rings = [Section(p0 + R @ (v3(0, y, z) * hh), R @ X * w * st.width * hh, R @ Y * d * hh) for z, y, w, d in SKULL]
    head = Surface(f"{nm}.head", [densify(rings, 3)], st.skin, f"{nm}.head", streak=False, mesh=_place(_head_mesh(q), p0, R),
                   over={f"{nm}.torso": 0.2, f"{nm}.neck": 0.2}, tags={"style": st, "sk": sk, "look": q})
    head.decor.append(_face)
    out = [head]
    if q.hair != "none":
        top = [Section(s.c, s.u * 1.1, s.v * 1.1) for s in rings[3:]]
        out.append(Surface(f"{nm}.hair", [densify(top, 3)], st.hair_mat, f"{nm}.hair", streak=False, line_w=0.85,
                           mesh=_place(_hair_mesh(q), p0, R), over={f"{nm}.head": 0.12}, tags={"style": st, "sk": sk, "look": q}, decor=[_strands]))
    return out


@lru_cache(32)
def _grooves(q):
    """Борозды между прядями, в hh системы головы: по краю каждой пряди от корня к кончику."""
    out = []
    for i, (P, u, r, k) in enumerate(_hair_spec(q)):
        if k < 0 or len(P) < 5 or r[:, 0].max() > 0.2:  # вычитания, шапка-основа, узел
            continue
        s = 1 if i % 2 else -1
        n = np.cross(np.gradient(P, axis=0), u)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        n *= np.sign(np.sum(n * (P - SCALP), 1, keepdims=True))
        E = P + s * u * r[:, :1] * 0.8 + n * r[:, 1:] * 0.55
        t = np.linspace(0, 1, 4 * len(P))
        at = np.linspace(0, 1, len(P))
        out.append(np.stack([np.interp(t, at, E[:, j]) for j in range(3)], 1) * v3(q.width, 1, 1))
    return out


def _strands(leaf, p, cam, light):
    """Рисунок прядей: тонкие борозды по ходу волос. На общем плане их меньше — иначе каша."""
    from .look import surface_line

    if getattr(p, "gbuf", None) is None:
        return
    sk, q, m = p.surf.tags["sk"], p.surf.tags["look"], p.surf.mat
    p0, R, hh = sk.p["head"], sk.R["head"], sk.build.head_h
    px = hh * float(cam.scale_at(p0))
    if px < 40:
        return
    every = 1 if px > 220 else 2 if px > 90 else 3
    w = float(np.clip(0.0075 * px, 0.7, 3.2))
    for i, E in enumerate(_grooves(q)[::every]):
        a = 0.42 if i % 3 else 0.62
        surface_line(leaf, p, cam, p0 + (E * hh) @ R.T, m.line, w * (0.8 if i % 2 else 1.1), a, tin=0.3, tout=0.5, tol=(0.11 if q.hair == "bun" else 0.05) * hh)


# ------------------------------------------------------------------ лицо
class _Canvas:
    """Рисование по коже лица: точки в hh системы головы, с проверкой, что их не закрывает нос или щека."""

    def __init__(self, leaf, p, cam):
        tags = p.surf.tags
        self.leaf, self.p, self.cam = leaf, p, cam
        self.st, self.sk, self.q = tags["style"], tags["sk"], tags["look"]
        self.hh = self.sk.build.head_h
        self.p0, self.R = self.sk.p["head"], self.sk.R["head"]
        self.px = self.hh * float(cam.scale_at(self.p0))
        # На общем плане линии лица тоньше пропорции: иначе глаза сливаются в очки.
        self.lw = float(np.clip(0.0115 * self.px * np.interp(self.px, (60, 260), (0.62, 1.0)), 0.5, 4.5))

    def world(self, Q):
        return self.p0 + (np.asarray(Q, float) * self.hh) @ self.R.T

    def xy(self, Q):
        return self.cam.xy(self.world(Q))

    def facing(self, q, n):
        P = self.world(np.asarray(q)[None])
        return float(-(self.R @ unit(n)) @ self.cam.view_dir(P)[0])

    def face(self, x, z, lift=0.0):
        return _on_face(self.q, round(float(x), 4), round(float(z), 4), lift)

    def line(self, Q, col, w, a=1.0, tin=0.25, tout=0.25, prof=None, tol=0.45):
        from .look import surface_line

        surface_line(self.leaf, self.p, self.cam, self.world(Q), col, w, a, tin=tin, tout=tout, tol=tol, prof=prof)

    def open(self, Q, tol=0.5):
        """Многоугольник по точкам Q без той части, которую закрывает лицо (нос перед дальним глазом)."""
        from .visible import _level_polys

        uv, d, _ = self.cam.project(self.world(Q))
        poly = Polygon(uv).buffer(0)
        (x0, y0, s, nx, ny), depth = self.p.gbuf
        b = poly.bounds
        i0, i1 = int(max((b[0] - x0) / s - 3, 0)), int(min((b[2] - x0) / s + 4, nx))
        j0, j1 = int(max((b[1] - y0) / s - 3, 0)), int(min((b[3] - y0) / s + 4, ny))
        if poly.is_empty or i1 - i0 < 2 or j1 - j0 < 2:
            return Polygon()
        w = depth[j0:j1, i0:i1]
        f = np.where(np.isfinite(w), w - (d.mean() - tol), -1.0)
        if (f > 0).all():
            return poly
        if (f <= 0).all():
            return Polygon()
        return poly.intersection(_level_polys(np.clip(f, -1, 1), x0 + i0 * s, y0 + j0 * s, s).buffer(0))

    def fill(self, geom, col, a):
        from .look import fill

        if geom is not None and not geom.is_empty and a > 0:
            fill(self.leaf, geom, col, a)


def _face(leaf, p, cam, light):
    if getattr(p, "gbuf", None) is None:
        return
    c = _Canvas(leaf, p, cam)
    if c.px < 8:
        return
    _cheeks(c)
    for s in (1, -1):
        _eye(c, s)
    _mouth(c)
    _nose(c)
    _ears(c)
    if c.st.age > 0.25:
        _wrinkles(c)


def _cheeks(c):
    if c.st.skin.derm is not None:  # румянец — это кровь: он уже в коже (skinmap)
        return
    for s in (1, -1):
        q = c.face(s * 0.185, 0.055)
        f = c.facing(q, (s * 0.55, 0.8, 0))
        if f > 0.05:
            u = c.xy(q[None])[0]
            c.leaf.glow(u[0], u[1], 0.13 * c.px, 0.085 * c.px, c.st.blush, 0.26 * min(1, f * 1.6))
    q = c.face(0, 0.05)
    f = c.facing(q, (0, 1, 0))
    if f > 0:
        u = c.xy(q[None])[0]
        c.leaf.glow(u[0], u[1], 0.06 * c.px, 0.06 * c.px, c.st.blush, 0.18 * f)


def _eye(c, s):
    st, m, q = c.st, c.st.skin, c.q
    big = 1.18 + 0.13 * q.fem + 0.20 * q.young
    E = v3(EYE) * v3(s * q.width, 1, 1)
    r = EYE_R * 1.03
    turn = np.radians(9.0 * s)  # глазница смотрит чуть наружу

    def on(az, el, lift=0.0):
        """Точка на глазном яблоке: az — к виску, el — вверх, градусы."""
        a, e = np.radians(az) * s + turn, np.radians(el)
        return E + (r + lift) * np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])

    f = c.facing(E + v3(0, r, 0), (np.sin(turn), np.cos(turn), 0.02))
    if f < 0.10:
        return
    a = float(smoothstep(0.10, 0.26, f))
    t = np.linspace(0, 1, 13)
    arch = np.sin(np.pi * t)
    droop = 3.0 * st.age * t
    squint = 0.22 * max(st.smile, 0) + 0.12 * st.age
    open_ = (1 - st.blink) * (1 - 0.35 * squint)
    az = -39 + 80 * t
    tilt = 2.5 * (t - 0.4) * (1 + q.fem) - droop
    up = np.stack([on(x, y) for x, y in zip(az, (21 * big * arch**0.72) * open_ - 9 * (1 - open_) * arch + tilt)])
    lo = np.stack([on(x, y) for x, y in zip(az, -(13.5 * big * arch**0.85) * (0.35 + 0.65 * open_) * (1 - 0.35 * squint) + tilt)])
    shut = st.blink > 0.82
    lash = "24161f"
    if not shut:
        eye = c.open(np.vstack([up, lo[::-1]]))
        c.fill(eye, "f1e6df", 0.96 * a)
        # Взгляд: зрачок идёт за точкой в пределах 26° по горизонтали и 18° по вертикали.
        g = np.zeros(2)
        if st.look is not None:
            d = c.R.T @ unit(v3(st.look) - c.world(E))
            g = np.degrees([np.arctan2(d[0], d[1]) * s - 0.0, np.arcsin(np.clip(d[2], -1, 1))])
            g = np.clip(g, (-26, -18), (26, 18))
        gz = v3(np.sin(np.radians(g[0]) * s) * np.cos(np.radians(g[1])), np.cos(np.radians(g[0])) * np.cos(np.radians(g[1])), np.sin(np.radians(g[1])))
        e1 = unit(np.cross(gz, Z))
        e2 = np.cross(e1, gz)

        def disc(deg, dx=0.0, dy=0.0):
            w = np.linspace(0, 2 * np.pi, 25)[:-1]
            k = np.tan(np.radians(deg))
            P = gz + np.outer(np.cos(w) * k + dx, e1) + np.outer(np.sin(w) * k + dy, e2)
            return E + r * P / np.linalg.norm(P, axis=1, keepdims=True)

        iris = Polygon(c.xy(disc(20.5 * big))).buffer(0).intersection(eye)
        c.fill(iris, st.iris, 0.96 * a)
        c.fill(Polygon(c.xy(disc(14.5 * big, 0, -0.10))).buffer(0).intersection(iris), _mix(st.iris, "f0c890", 0.35), 0.55 * a)
        c.fill(Polygon(c.xy(disc(9.0 * big))).buffer(0).intersection(eye), "140d16", 0.98 * a)
        # Тень верхнего века на белке и радужке.
        shade = np.vstack([up, (up * 0.72 + lo * 0.28)[::-1]])
        c.fill(Polygon(c.xy(shade)).buffer(0).intersection(eye), "4a2c3c", 0.42 * a)
        hl = c.xy(disc(1.0, -0.17 * big, 0.17 * big))[0]
        size = max(0.55, 0.0125 * big * c.px)
        c.leaf.dot(hl[0], hl[1], size, size, "ffffff", 0.95 * a)
        c.line(lo[1:], m.deep, c.lw * 0.62, 0.55 * a, tin=0.5, tout=0.25)
    # Верхнее веко — самая тяжёлая линия лица: к виску толще.
    heavy = (t, 0.45 + 0.75 * t**0.8)
    w = c.lw * (1.75 + 0.45 * q.fem)
    c.line(up if not shut else (up * 0.4 + lo * 0.6), lash, w, 0.96 * a, tin=0.25, tout=0.16, prof=heavy)
    if q.fem and not shut:
        tip = on(az[-1] + 7, tilt[-1] + 6, 0.006)
        c.line(np.stack([up[-3], up[-1], tip]), lash, c.lw * 1.3, 0.9 * a, tin=0.1, tout=0.7)
    fold = np.stack([on(x * 1.03, y) for x, y in zip(az[1:], (28 * big * arch**0.7 - 6 * st.blink)[1:] + tilt[1:] + 2)])
    c.line(fold, m.deep, c.lw * 0.7, 0.55 * a, tin=0.45, tout=0.35, tol=0.8)
    # Бровь: клином от переносицы, внутренний край мягче.
    n = np.linspace(0, 1, 9)
    lift = 0.012 * st.smile + 0.016 * q.fem
    bx = 0.050 + 0.185 * n
    bz = 0.283 + lift + 0.030 * np.sin(np.pi * np.clip(n * 0.86, 0, 1)) ** 1.2 - 0.018 * n**3 - 0.02 * q.young
    B = np.stack([c.face(s * x, z, 0.004) for x, z in zip(bx, bz)])
    fb = c.facing(B[4], (s * 0.45, 0.88, 0.1))
    if fb > 0.02:
        thick = c.lw * (3.3 - 1.25 * q.fem - 0.6 * q.young) * (1 + 0.15 * st.age)
        c.line(B, st.brow, thick, 0.88 * min(1, fb * 4), tin=0.12, tout=0.62, prof=(n, 0.75 + 0.45 * np.sin(np.pi * n**0.7)), tol=0.9)


def _mix(a, b, t):
    pa, pb = (np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) for h in (a, b))
    return "".join(f"{int(round(v)):02x}" for v in pa * (1 - t) + pb * t)


def _mouth(c):
    st, q, m = c.st, c.q, c.st.skin
    life = c.sk.life
    lips = st.lips
    if m.derm is not None and life is not None and life.climate is not None:
        from .skinlight import tinted

        lips = tinted(lips, m.derm, life.climate.blood["lips"] ** 0.8, life.climate.oxygen["lips"])
    mid = c.face(0, -0.128)
    f = c.facing(mid, (0, 1, -0.05))
    if f < 0.03:
        return
    a = float(smoothstep(0.03, 0.25, f))
    n = np.linspace(-1, 1, 15)
    half = (0.080 + 0.012 * max(st.smile, 0)) * (1 - 0.10 * q.fem - 0.18 * q.young)
    corner = 0.020 * st.smile - 0.006 * st.age
    seam_z = -0.128 + corner * n**2 - 0.0045 * np.cos(np.pi * n * 1.5) * (1 - np.abs(n))
    seam = np.stack([c.face(half * x, z, 0.001) for x, z in zip(n, seam_z)])
    lip = 1 + 0.25 * q.fem - 0.4 * st.age
    top_z = seam_z + (0.026 * lip) * (1 - np.abs(n) ** 1.7) - 0.006 * np.exp(-((n / 0.13) ** 2))
    low_z = seam_z - (0.034 * lip) * (1 - np.abs(n) ** 2.2)
    top = np.stack([c.face(half * x, z, 0.001) for x, z in zip(n, top_z)])
    low = np.stack([c.face(half * x * 0.94, z, 0.001) for x, z in zip(n, low_z)])
    rich = 0.34 + 0.30 * q.fem
    c.fill(c.open(np.vstack([seam, top[::-1]])), _mix(lips, "6a2a34", 0.25), (rich + 0.12) * a)
    c.fill(c.open(np.vstack([seam, low[::-1]])), lips, rich * a)
    u = c.xy(c.face(0.012, float(low_z[7]) * 0.5 - 0.064, 0.0)[None])[0]
    c.leaf.glow(u[0], u[1], 0.030 * c.px, 0.010 * c.px, m.sheen or m.lit, 0.4 * a * f)
    c.line(seam, "4a1f2b", c.lw * 1.35, 0.9 * a, tin=0.2, tout=0.2, prof=((n + 1) / 2, 0.75 + 0.35 * np.cos(np.pi * n) ** 2), tol=0.6)
    for s in (1, -1):  # уголок рта
        e = seam[-1 if s > 0 else 0]
        tip = c.face(s * (half + 0.012), float(seam_z[-1]) + 0.010 * st.smile - 0.004, 0.001)
        c.line(np.stack([e, (e + tip) / 2, tip]), m.deep, c.lw * 0.9, 0.55 * a, tin=0.1, tout=0.7)
    under = np.stack([c.face(x, -0.190 - 0.004 * (1 - (x / 0.04) ** 2)) for x in np.linspace(-0.04, 0.04, 7)])
    c.line(under, m.shade, c.lw * 1.6, 0.4 * a, tin=0.45, tout=0.45)


def _nose(c):
    m, k = c.st.skin, c.st.nose / 0.82 * (1 - 0.16 * c.q.fem - 0.28 * c.q.young)
    low = 0.02 * c.q.young
    for s in (1, -1):
        q = v3(s * 0.024 * k, 0.424 + 0.026 * k, 0.012 - low)
        f = c.facing(q, (s * 0.35, 0.55, -0.75))
        if f > 0.02:
            pts = np.stack([v3(s * (0.012 + 0.030 * t) * k, 0.424 + (0.034 - 0.028 * t) * k, 0.008 - low + 0.008 * np.sin(np.pi * t)) for t in np.linspace(0, 1, 7)])
            c.line(pts, "4a1f28", c.lw * 1.5, 0.75 * min(1, f * 4), tin=0.35, tout=0.45, tol=2.5)
        # Крыло носа — короткая дуга от щеки.
        wing = np.stack([c.face(s * (0.066 + 0.006 * np.sin(np.pi * t)) * k, 0.052 - 0.058 * t - low, 0.001) for t in np.linspace(0, 1, 7)])
        fw = c.facing(wing[3], (s * 0.6, 0.75, 0))
        if fw > 0.05:
            c.line(wing, m.deep, c.lw * 0.95, 0.55 * min(1, fw * 2), tin=0.55, tout=0.3, tol=0.7)


def _ears(c):
    m = c.st.skin
    for s in (1, -1):
        f = c.facing((s * 0.38, -0.06, 0.15), (s, 0.25, 0))
        if f < 0.12:
            continue
        a = min(1.0, (f - 0.12) * 3)
        W = c.q.width
        inner = np.array([(0.386, -0.012, 0.222), (0.394, -0.060, 0.238), (0.398, -0.098, 0.205), (0.392, -0.092, 0.140), (0.380, -0.055, 0.082)])
        concha = np.array([(0.380, -0.022, 0.178), (0.386, -0.060, 0.172), (0.386, -0.072, 0.128), (0.378, -0.040, 0.098)])
        c.line(inner * v3(s * W, 1, 1), m.deep, c.lw * 0.9, 0.6 * a, tin=0.3, tout=0.4, tol=1.0)
        c.line(concha * v3(s * W, 1, 1), m.deep, c.lw * 1.1, 0.65 * a, tin=0.3, tout=0.45, tol=1.0)


def _wrinkles(c):
    m, age = c.st.skin, c.st.age
    k = smoothstep(0.25, 0.9, age)
    for s in (1, -1):
        fold = np.stack([c.face(s * (0.072 + 0.038 * t + 0.010 * c.st.smile * t), 0.030 - 0.155 * t) for t in np.linspace(0, 1, 9)])
        c.line(fold, m.deep, c.lw * 1.2, 0.62 * k, tin=0.35, tout=0.5, tol=0.7)
        bag = np.stack([c.face(s * (0.085 + 0.115 * t), 0.142 - 0.022 * np.sin(np.pi * t) + 0.008 * t) for t in np.linspace(0, 1, 7)])
        c.line(bag, m.shade, c.lw * 1.1, 0.7 * k, tin=0.4, tout=0.5, tol=0.7)
        for j in range(3):
            crow = np.stack([c.face(s * (0.232 + 0.045 * t), 0.200 + (j - 1) * (0.012 + 0.030 * t)) for t in np.linspace(0, 1, 4)])
            c.line(crow, m.deep, c.lw * 0.75, 0.45 * k, tin=0.2, tout=0.7, tol=0.7)
        jowl = np.stack([c.face(s * (0.105 + 0.012 * t), -0.145 - 0.050 * t) for t in np.linspace(0, 1, 5)])
        c.line(jowl, m.deep, c.lw * 0.9, 0.4 * k, tin=0.4, tout=0.6, tol=0.7)
    for j, z in enumerate((0.355, 0.400, 0.445)):
        n = np.linspace(-1, 1, 11)
        brow = np.stack([c.face((0.13 - 0.02 * j) * x, z + 0.008 * np.sin(3 * x + j)) for x in n])
        c.line(brow, m.deep, c.lw * 0.75, 0.38 * k, tin=0.4, tout=0.4, tol=0.7)
