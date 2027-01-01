"""Мелкий рельеф и следы на коже: то, что тоньше сетки и делает тело живым, а не резиновым.

Плоть (anatomy.py) даёт форму с точностью до сантиметра. Здесь — миллиметры: белая линия и перемычки
пресса, край рёбер, пупок, паховая складка, борозда спины и ямки на крестце, контур надколенника,
складки под коленом и на запястье, сухожилия; ещё мельче — поры, волоски, неровность тона, прыщики,
растяжки и бугристость жира. Всё задано в местах кожи покоя (skinmap.rest), поэтому едет вместе с ней.

Насколько что видно, решает тело: рельеф мышц — сухость и сила (Build.fat, Build.muscle), следы и
ровность — кожа (skinlight.Derm: even, blemish, hair, cellulite, striae).

    draw(build, zone, derm, x, k) → Trace: высота (см), складка 0…1, множители меланина и крови, волос 0…1
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .geom import X, Y, v3
from .rig import SIDES


@dataclass
class Trace:
    height: np.ndarray
    crease: np.ndarray
    mel: np.ndarray
    blood: np.ndarray
    hair: np.ndarray


def _s(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def _g(d, w):
    return np.exp(-((d / w) ** 2))


def _win(x, a, b, soft):
    """Окно от a до b с мягкими краями."""
    return _s(a - soft, a + soft, x) * _s(b + soft, b - soft, x)


# ------------------------------------------------------------------ шум
def _hash(c, seed):
    h = (c[..., 0] * 73856093) ^ (c[..., 1] * 19349663) ^ (c[..., 2] * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def noise(x, size, seed):
    """Гладкий шум −1…1 с зерном size см."""
    q = x / size + 17.3 * seed
    c = np.floor(q).astype(np.int64)
    f = q - c
    f = f * f * (3 - 2 * f)
    out = 0.0
    for i in range(8):
        o = np.array([i & 1, (i >> 1) & 1, i >> 2])
        w = np.prod(np.where(o, f, 1 - f), axis=-1)
        out = out + w * _hash(c + o, seed)
    return 2.2 * (out - 0.5)


# ------------------------------------------------------------------ ориентиры тела
@dataclass(frozen=True)
class Marks:
    s: float  # во сколько раз человек выше эталона 176 см
    z: np.ndarray
    w: np.ndarray  # полуширина торса по высотам z, см
    mid: np.ndarray  # y середины торса
    fold: float  # высота ягодичной складки
    knee: np.ndarray
    wrist: np.ndarray
    elbow: np.ndarray
    lean: float  # насколько кожа тонкая, 0…1
    tone: float  # насколько развиты мышцы, 0…1


@lru_cache(64)
def marks(b):
    """Ориентиры: снимаются с поверхности в покое один раз на телосложение."""
    from .anatomy import ZONES
    from .skinmap import _still

    A, sk, _ = _still(b)
    body, H = A.pose(sk), b.height
    z = np.linspace(0.44 * H, 0.84 * H, 48)
    o = np.stack([0 * z, 0 * z - 0.008 * H, z], 1)

    def out(d, zones=("trunk",), at=o):
        t = [body.flesh.exits(ZONES.index(q), at, np.tile(np.asarray(d, float), (len(at), 1)), 45.0, False) for q in zones]
        return np.nanmax(np.where(np.isfinite(t), t, 0.0), axis=0)

    legs = ("trunk", "leg.r")
    w = np.maximum(out(X, legs), 0.03 * H)
    front, back = out(Y), out(-Y)
    fem = b.sex == "f"
    lean = float(np.clip(((0.40 if fem else 0.32) - b.fat) / 0.25, 0, 1)) * b.grown
    tone = float(np.clip((b.muscle - 0.6) / 0.75, 0, 1)) * b.grown
    return Marks(H / 176, z, w, (front - back) / 2 - 0.008 * H, (b.legs - 0.0485) * H, sk.p["knee.r"], sk.p["wrist.r"], sk.p["elbow.r"], lean, tone)


# ------------------------------------------------------------------ торс
def _torso(b, derm, M, x, h, crease, mel, blood):
    """Передняя и задняя поверхность торса и верх бёдер. Высоты — в сантиметрах эталона 176 см."""
    s, fem = M.s, b.sex == "f"
    rank = b.form[2] if b.form else 5.0
    fine = float(np.clip((rank - 1) / 9, 0, 1))
    X_, z = x[:, 0] / s, x[:, 2] / s
    a = np.abs(X_)
    w = np.interp(x[:, 2], M.z, M.w) / s
    u = a / np.maximum(w, 1)
    y = x[:, 1] - np.interp(x[:, 2], M.z, M.mid)
    front, back = _s(-0.5 * s, 1.5 * s, y), _s(0.5 * s, -1.5 * s, y)
    d = M.lean * (0.25 + 0.75 * M.tone)
    nav = 108.1
    if d > 0.02:
        # Пресс: белая линия, наружный край прямой мышцы, перемычки.
        side = np.interp(z, (88, 94, 100, 108, 116, 123), (0.16, 0.30, 0.46, 0.56, 0.58, 0.52))
        h -= front * d * (0.24 * _win(z, nav + 1, 122.5, 3.0) + 0.05 * _win(z, 92, nav, 3)) * _g(a, 1.05)
        h -= front * d * (0.13 if fem else 0.26) * _win(z, 93, 120, 5) * _g((u - side) * w, 1.5)
        cut = (0.07 if fem else 0.30) * d**1.3 * M.tone
        for zi, lift in ((119.3, 0.9), (114.2, 0.4), (109.0, 0.1)):
            line = zi + lift * (a / 6) ** 2 * 2.2 + 0.25 * np.sign(X_)
            h -= front * cut * _win(a, 1.4, side * w - 1.0, 1.2) * _g(z - line, 1.05)
        # Зубчатая мышца и косая: пальцы навстречу друг другу по боку клетки.
        zig = 0.5 + 0.5 * np.cos(2 * np.pi * (z - 0.55 * (a - 12)) / 3.6)
        h += 0.13 * d * M.tone * (0.0 if fem else 1) * _win(u, 0.72, 0.96, 0.10) * _win(z, 114, 125, 3.0) * _s(-4, 1, y / s) * (zig - 0.5)
        # Борозда над грудиной между грудными мышцами.
        h -= front * (0.05 if fem else 0.16) * M.tone * M.lean * _win(z, 124, 139, 3) * _g(a, 0.9)
    if M.lean > 0.02:
        rib = 122.5 - 13.5 * np.clip(u / 0.78, 0, 1.3) ** 1.35
        h += front * 0.20 * M.lean * (1 - 0.45 * M.tone) * _win(u, 0.10, 0.80, 0.12) * _s(-1.6, 1.6, z - rib) * _s(9, 2, z - rib)
        # Рёбра по бокам у худых и не накачанных.
        slim = M.lean * np.clip(1 - 1.6 * M.tone, 0, 1) * 0.075 * np.clip(1.3 - 6 * b.fat, 0, 1)
        h += slim * _win(z, 113, 127, 4) * _win(u, 0.60, 0.95, 0.16) * np.cos(2 * np.pi * (z + 0.45 * a) / 2.9)
        # Паховая линия: от гребня таза к лобку.
        v = 87.0 + 13.5 * np.clip((u - 0.24) / 0.58, 0, 1.2) ** 1.12
        h -= front * (0.14 if fem else 0.24) * M.lean * (0.4 + 0.6 * M.tone) * _win(u, 0.30, 0.82, 0.12) * _g(z - v, 1.5)
        # Спина: борозда, остистые отростки, ямки на крестце.
        h -= back * 0.22 * M.lean * (0.45 + 0.55 * M.tone) * _win(z, 97, 140, 5) * _g(a, 1.0)
        h += back * 0.07 * M.lean * (1 - 0.6 * M.tone) * _win(z, 100, 138, 4) * _g(a, 0.55) * np.cos(2 * np.pi * z / 3.1)
        pit = _g(np.hypot(a - (4.5 if fem else 4.1), (z - 97.6) * 0.85), 1.15)
        h -= back * (0.34 if fem else 0.20) * M.lean * pit
        crease = np.maximum(crease, back * 0.05 * M.lean * pit)
    # Седьмой шейный позвонок.
    h += back * 0.22 * (0.4 + 0.6 * M.lean) * _g(np.hypot(a, z - 148.5), 1.1)
    # Пупок: у подтянутого живота — вертикальный овал с «козырьком», у полного — шире и глубже.
    vert = 0.30 + 0.70 * fine
    ra, rb = 0.95 - 0.42 * vert, 0.62 + 0.42 * vert
    q = np.hypot(a / ra, (z - nav) / rb)
    h -= front * 0.55 * _g(q, 1.0)
    crease = np.maximum(crease, front * 0.95 * _s(1.15, 0.35, q))
    h += front * 0.10 * _g(np.hypot(a / 1.2, (z - nav - 1.35 * rb) / 0.5), 1.0)
    if b.fat > 0.3:  # складки на животе и боку у полных
        f = np.clip((b.fat - 0.3) / 0.55, 0, 1)
        for zi, deep in ((112.5, 0.5), (101.0, 0.35)):
            crease = np.maximum(crease, deep * f * 0.20 * front * _win(u, 0.05, 0.95, 0.20) * _g(z - zi - 0.5 * np.sin(a * 0.3), 0.60))
    if not fem:  # ареолы
        q = np.hypot(a - 10.0, (z - 128.6) * 1.12)
        spot = front * _s(1.35, 0.95, q + 0.12 * noise(x, 0.5, 5))
        mel *= 1 + 0.75 * spot
        blood *= 1 + 0.75 * spot
        h += front * (0.10 * _g(q, 0.32) + 0.03 * spot)
    # Межъягодичная и подъягодичная складки.
    crease = np.maximum(crease, back * 0.9 * _win(z, M.fold / s + 1.5, 94.5, 1.6) * _g(a, 0.38))
    line = M.fold / s + 0.022 * (a - 6.0) ** 2 + 0.25
    long = 12.5 - 3.5 * fine
    crease = np.maximum(crease, back * (0.62 - 0.22 * fine) * _win(a, 2.2, long, 1.4) * _g(z - line, 0.34))
    if fine < 0.5 and b.fat > 0.25:
        crease = np.maximum(crease, back * 0.25 * (1 - 2 * fine) * _win(a, 3.5, 10.5, 1.5) * _g(z - line + 2.6, 0.30))
    inside = np.where(z < 118, 1.0, _s(1.02, 0.90, u))
    h, crease = h * inside, crease * inside
    # «Кольца» на шее.
    for zi, deep in ((149.6, 0.16), (152.4, 0.12)):
        crease = np.maximum(crease, deep * front * _g(z - zi + 0.10 * a + 0.3 * np.sin(a), 0.16))
    return h, crease, mel, blood


# ------------------------------------------------------------------ ноги и руки
def _leg(b, M, n, x, h, crease):
    s = M.s
    q = (x - M.knee * v3(SIDES[n], 1, 1)) * v3(SIDES[n], 1, 1) / s  # от колена: x наружу, y вперёд, z вверх
    a, y, z = q.T
    front, back = _s(-0.5, 2.0, y), _s(0.5, -1.5, y)
    d = M.lean * (0.25 + 0.75 * M.tone)
    c = 0.0 + 0.10 * b.fat
    cap = np.hypot((a - c) / 2.55, (z - 0.2) / 2.9)
    soft = 0.35 + 0.65 * M.lean
    h -= front * 0.07 * soft * _g((cap - 1.1) * 2.7, 1.0) * _s(2.5, -1.0, z)
    for m in (-1, 1):  # ямки по бокам связки надколенника
        h -= front * 0.12 * soft * _g(np.hypot(a - 2.1 * m, z + 3.7), 1.5)
    crease = np.maximum(crease, front * 0.10 * _win(a, -1.8, 1.8, 0.9) * _g(z - 3.9 + 0.08 * a * a, 0.20))
    if d > 0.02:
        h -= front * 0.15 * d * _win(z, 9, 30, 4) * _g(a - 3.1 - 0.05 * (z - 9), 1.0)  # прямая и латеральная
        h -= front * 0.15 * d * _win(z, 4, 15, 2.5) * _g(a + 2.4 + 0.10 * (z - 4), 0.9)  # «капля» медиальной
        h -= back * 0.16 * d * _win(z, -20, -6, 3) * _g(a - 0.2, 0.9)  # между головками икры
        h -= back * 0.10 * d * _win(z, 6, 26, 4) * _g(a + 0.3, 1.1)  # между двуглавой и полусухожильной
    # Подколенная ямка: складки сгиба и два сухожилия.
    for zi, deep in ((-0.4, 0.20), (1.9, 0.10)):
        crease = np.maximum(crease, back * deep * _win(a, -2.9, 2.9, 1.6) * _g(z - zi - 0.05 * a * a * (1 if zi < 0 else -1), 0.20))
    for m in (-3.6, 3.5):
        h += back * 0.15 * soft * _win(z, 0, 8, 2) * _g(a - m, 0.7)
    for m in (-1, 1):  # впадины у ахиллова сухожилия
        h -= back * 0.24 * (0.45 + 0.55 * M.lean) * _win(z, -41, -32, 2) * _g(a - 1.75 * m, 0.8)
    crease = np.maximum(crease, front * 0.14 * _win(a, -2.4, 2.4, 0.7) * _g(z + 43.2 + 0.05 * a * a, 0.22))
    return h, crease


def _arm(b, M, n, x, h, crease):
    s = M.s
    f = v3(SIDES[n], 1, 1)
    q = (x - M.elbow * f) * f / s
    a, y, z = q.T
    front, back = _s(-0.3, 1.2, y), _s(0.3, -1.2, y)
    d = M.lean * (0.25 + 0.75 * M.tone)
    for zi, deep in ((0.5, 0.10), (-1.1, 0.05)):  # сгиб локтя
        crease = np.maximum(crease, front * deep * _win(a, -2.3, 1.6, 1.2) * _g(z - zi + 0.28 * a - 0.05 * a * a, 0.28))
    wrinkle = 0.5 + 0.5 * np.cos(2 * np.pi * (z + 0.08 * a * a) / 0.85)
    crease = np.maximum(crease, back * 0.14 * wrinkle**2 * _g(np.hypot(a, (z - 1.2) / 1.1), 1.5))
    if d > 0.02:
        for m, top in ((-1, 21), (1, 17)):  # борозды между бицепсом и трицепсом
            e = _s(1.0, 3.0, m * a)
            h -= 0.17 * d * e * _win(z, 5, top, 3) * _g(y + 0.2 - 0.05 * (z - 5), 0.95)
        h -= back * 0.13 * d * M.tone * _win(z, 7, 19, 3) * _g(a - 0.9, 0.8)  # «подкова» трицепса
    # Запястье: ладонь в покое смотрит к бедру (−x), большой палец вперёд.
    r = (x - M.wrist * f) * f / s
    palm = _s(-0.4, -1.2, r[:, 0])
    for zi, deep in ((0.5, 0.34), (1.4, 0.20)):
        crease = np.maximum(crease, palm * deep * _win(r[:, 1], -2.6, 2.6, 0.5) * _g(r[:, 2] - zi - 0.05 * r[:, 1] ** 2, 0.13))
    for m in (-0.2, 0.95):  # сухожилия ладонной стороны
        h += palm * 0.10 * (0.3 + 0.7 * M.lean) * _win(r[:, 2], 1.5, 8, 1.5) * _g(r[:, 1] - m, 0.36)
    return h, crease


# ------------------------------------------------------------------ кожа
def _axis(M, sk0, zone, x):
    """Нормаль кожи покоя приблизительно: от оси части тела наружу."""
    kind, _, n = zone.partition(".")
    if kind == "trunk":
        c = np.stack([0.35 * x[:, 0], np.interp(x[:, 2], M.z, M.mid), x[:, 2]], 1)
    else:
        j = ("shoulder", "elbow") if kind == "arm" else ("hip", "knee")
        c = np.stack([np.full(len(x), sk0.p[f"{j[1]}.{n}"][0]), np.full(len(x), sk0.p[f"{j[1]}.{n}"][1]), x[:, 2]], 1)
    v = x - c
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


def _hairs(b, derm, M, zone, x, k, out):
    """Волоски: короткие тонкие штрихи вниз и наружу. Густота — по мужскому типу."""
    from .skinmap import _TILT, _still

    s, kind = M.s, zone.partition(".")[0]
    z, a = x[:, 2] / s, np.abs(x[:, 0]) / s
    if kind == "trunk":
        y = x[:, 1] - np.interp(x[:, 2], M.z, M.mid)
        f = _s(0, 3 * s, y)
        where = f * np.maximum(0.75 * _win(z, 124, 140, 4) * _s(11, 4, a), 0.85 * _win(z, 88, 122, 3) * _s(2.6, 0.6, a - np.clip((97 - z) * 0.5, 0, 6)))
        down = v3(0.35, 0, -1)
    elif kind == "leg":
        q = z - M.knee[2] / s
        where = 0.9 * _s(3, -6, q) * _s(-42, -34, q) + 0.45 * _s(0, 8, q) * _s(36, 22, q)
        down = v3(0.15, 0, -1)
    elif kind == "arm":
        q = z - M.elbow[2] / s
        where = 0.75 * _s(2, -5, q) * _s(-26, -21, q) * (0.55 + 0.45 * _s(-1.5, 1.5, x[:, 0] / s * (1 if zone.endswith("r") else -1) - M.elbow[0] / s))
        down = v3(0.1, -0.25, -1)
    else:
        return
    where = where * derm.hair
    on = where > 0.03
    if not on.any():
        return
    p, w = x[on], where[on]
    N = _axis(M, _still(b)[1], zone, p)
    wide = max(0.016, 0.40 / k)
    far = _s(4, 22, k)  # издали отдельных волосков не видно, только лёгкая тень
    got = np.zeros(len(p))
    for layer in range(3):
        size = 0.62
        q = p @ _TILT + 3.7 * layer
        c = np.floor(q / size).astype(np.int64)
        r = [_hash(c, 31 + 7 * layer + j) for j in range(6)]
        o = (q - (c + 0.15 + 0.7 * np.stack(r[:3], 1)) * size) @ _TILT.T
        o = o - N * (o * N).sum(1, keepdims=True)
        t = down * np.array([1, 1, 1]) + 0.55 * np.stack([r[3] - 0.5, r[4] - 0.5, 0.4 * (r[5] - 0.5)], 1)
        t = t * np.stack([np.where(p[:, 0] >= 0, 1.0, -1.0), np.ones(len(p)), np.ones(len(p))], 1)
        t = t - N * (t * N).sum(1, keepdims=True)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
        L = (0.55 + 0.75 * r[4]) * 0.5
        e = (o * t).sum(1)
        m = np.linalg.norm(o - t * np.clip(e, -L, L)[:, None], axis=1)
        taper = 1 - 0.6 * np.clip(e / L, -1, 1) ** 2
        got = np.maximum(got, (r[5] < w) * _s(1.25 * wide, 0.30 * wide, m) * taper * min(0.030 / wide, 1))
    out[on] = np.maximum(out[on], (0.45 + 0.35 * far) * got + 0.07 * (1 - far) * w)


def _skin(b, derm, M, zone, x, k, h, crease, mel, blood):
    from .skinmap import _cells

    s, kind = M.s, zone.partition(".")[0]
    rough = 1 - derm.even
    # Ровность: пятна крови и меланина размером с ладонь и с ноготь.
    blood *= np.exp(rough * (0.34 * noise(x, 5.5, derm.seed) + 0.22 * noise(x, 1.5, derm.seed + 1)))
    mel *= np.exp(rough * (0.26 * noise(x, 4.0, derm.seed + 2) + 0.14 * noise(x, 0.9, derm.seed + 3)))
    z = x[:, 2] / s
    if derm.blemish > 0.02 and k > 2.5:
        if kind == "trunk":
            y = x[:, 1] - np.interp(x[:, 2], M.z, M.mid)
            where = np.where(y < 0, 0.9 * _s(118, 132, z), 0.55 * _s(130, 138, z))
        else:
            where = {"arm": 0.55 * _s(-2, 14, z - M.elbow[2] / s), "leg": 0.22}.get(kind, 0.0) * np.ones(len(x))
        v, r, r2 = _cells(x, 3.4, derm.seed + 21)
        q = np.linalg.norm(v, axis=1)
        on = (r < 0.55 * derm.blemish * where) * (0.5 + 0.5 * r2)
        size = 0.14 + 0.16 * r2
        blood *= 1 + on * (1.9 * _g(q, size * 1.3) + 0.7 * _g(q, 3.2 * size))
        h += 0.05 * on * _g(q, size)
    if derm.cellulite > 0.02 and kind in ("leg", "trunk"):
        y = x[:, 1] - (np.interp(x[:, 2], M.z, M.mid) if kind == "trunk" else 0)
        side = np.abs(x[:, 0]) / s
        where = _s(2.5, -2.0, y / s - 0.25 * (side - 9)) * _win(z, M.knee[2] / s + 11, 98, 6)
        h += 0.15 * derm.cellulite * where * (noise(x * (1, 1, 0.8), 2.3, derm.seed + 40) + 0.35 * noise(x, 1.3, derm.seed + 41))
    if derm.striae > 0.02 and kind in ("leg", "trunk") and k > 2:
        side = np.abs(x[:, 0]) / s
        y = x[:, 1] - (np.interp(x[:, 2], M.z, M.mid) if kind == "trunk" else 0)
        where = np.maximum(_win(z, 88, 101, 3) * _s(8, 12, side), 0.8 * _win(z, 92, 103, 3) * _s(2, 5, side) * _s(0, 3, y))
        t = noise(x @ np.array([[1, 0, 0.35], [0, 1, 0], [-0.35, 0, 1]]) * (1, 1, 0.16), 0.62, derm.seed + 50)
        line = where * _s(0.42, 0.72, t) * derm.striae
        mel *= 1 - 0.45 * line
        blood *= 1 + 0.35 * line
        h -= 0.03 * line
    if k > 9:  # сетка кожи и поры — только крупным планом
        f = _s(9, 20, k)
        h += f * (0.0035 * noise(x, 0.16, derm.seed + 60) + 0.0030 * noise(x, 0.085, derm.seed + 61))
    return h, crease, mel, blood


def draw(b, zone, derm, x, k):
    """Рельеф и следы в точках покоя x (N, 3) при масштабе k (пикс/см)."""
    n = len(x)
    h, crease, hair = np.zeros(n), np.zeros(n), np.zeros(n)
    mel, blood = np.ones(n), np.ones(n)
    kind, _, side = zone.partition(".")
    if kind in ("head", "foot", "") or b.grown < 0.5 or k < 1.2:
        return Trace(h, crease, mel, blood, hair)
    M = marks(b)
    if kind == "trunk":
        h, crease, mel, blood = _torso(b, derm, M, x, h, crease, mel, blood)
    elif kind == "leg":
        h, crease = _leg(b, M, side, x, h, crease)
        up = x[:, 2] > M.knee[2] + 20 * M.s  # пах, складка и бок таза рисуются и на коже ноги
        if up.any():
            g = _torso(b, derm, M, x[up], h[up], crease[up], mel[up], blood[up])
            h[up], crease[up], mel[up], blood[up] = g
    elif kind == "arm":
        h, crease = _arm(b, M, side, x, h, crease)
    h, crease, mel, blood = _skin(b, derm, M, zone, x, k, h, crease, mel, blood)
    if derm.hair > 0.02 and k > 3:
        _hairs(b, derm, M, zone, x, k, hair)
    return Trace(h * M.s, crease, mel, blood, hair)
