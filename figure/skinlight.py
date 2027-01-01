"""Свет в коже: из чего складывается её цвет и как он меняется.

Цвет кожи считается, а не подбирается. Свет проходит эпидерму (там меланин), рассеивается в дерме
(там кровь) и выходит обратно; что по дороге съели меланин и гемоглобин — то и определяет цвет.

    albedo(melanin, blood, oxygen)     # линейный sRGB; melanin — доля меланосом, blood — доля крови
    palette(monk=4)                    # look.Mat для тона 1…10 шкалы Monk Skin Tone
    scatter(cos, r)                    # сколько света у границы тени с поправкой на рассеяние внутри

Данные (открытые):
- поглощение меланина и основы кожи, рассеяние — S. Jacques, Skin Optics, omlc.org, 1998;
- гемоглобин HbO₂/Hb — S. Prahl, omlc.org/spectra/hemoglobin;
- выход света из рассеивающей среды — Farrell, Patterson, Wilson, 1992;
- профиль подповерхностного рассеяния — d'Eon, Luebke, GPU Gems 3, гл. 14 (измерения Donner, Jensen);
  таблица «освещённость от угла и кривизны» — приём Penner, 2010;
- шкала тонов — Monk Skin Tone Scale, Ellis Monk и Google, 2022;
- функции сложения цветов CIE 1931 — приближение Wyman, Sloan, Shirley, 2013.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

WL = np.arange(400, 701, 10.0)
# Молярное поглощение, см⁻¹/M, 400…700 нм через 10: HbO₂ и Hb.
HBO2 = np.array([266232, 466840, 480360, 246072, 102580, 62816, 44480, 33209, 26629, 23684, 20933, 20035, 24202, 39957, 53236, 43016, 32613, 44496,
                 50104, 14401, 3200, 1506, 942, 610, 442, 368, 320, 294, 278, 276, 290], float)  # fmt: skip
HB = np.array([223296, 303956, 407560, 528600, 413280, 103292, 23388.8, 16156, 14550, 16684, 20862, 25774, 31590, 39036, 46592, 53412, 53788, 45072,
               37020, 28324, 14677, 9444, 6510, 5149, 4345, 3750, 3227, 2795, 2408, 2052, 1794], float)  # fmt: skip
BASE = 0.244 + 85.3 * np.exp(-(WL - 154) / 66.2)  # кожа без меланина и крови, см⁻¹
MELANIN = 6.6e11 * WL**-3.33  # внутри меланосомы, см⁻¹
SCATTER = 2e12 * WL**-4 + 2e5 * WL**-1.5  # приведённое рассеяние, см⁻¹
EPIDERMIS = 0.006  # см
SURFACE = 0.022  # свет, отражённый от самой поверхности и рассеянный её рельефом: он не окрашен
REST_BLOOD, REST_OXY = 0.007, 0.78  # доля крови в видимом слое и её насыщение в покое

MONK = ("f6ede4", "f3e7db", "f7ead0", "eadaba", "d7bd96", "a07e56", "825c43", "604134", "3a312a", "292420")


def _lobe(mu, a, b):
    return np.exp(-0.5 * ((WL - mu) / np.where(WL < mu, a, b)) ** 2)


CMF = np.stack([1.056 * _lobe(599.8, 37.9, 31.0) + 0.362 * _lobe(442.0, 16.0, 26.7) - 0.065 * _lobe(501.1, 20.4, 26.2),
                0.821 * _lobe(568.8, 46.9, 40.5) + 0.286 * _lobe(530.9, 16.3, 31.1),
                1.217 * _lobe(437.0, 11.8, 36.0) + 0.681 * _lobe(459.0, 26.0, 13.8)])  # fmt: skip
RGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


def planck(T):
    """Спектр нагретого тела, цветовая температура T, К."""
    x = WL * 1e-9
    e = x**-5 / (np.exp(1.4388e-2 / (x * T)) - 1)
    return e / e.mean()


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def _hex(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def reflectance(melanin, blood, oxygen=REST_OXY):
    """Доля света, вышедшая из кожи, по длинам волн WL. Аргументы — числа или массивы одной формы."""
    m, b, o = (np.asarray(q, float)[..., None] for q in (melanin, blood, oxygen))
    skin = 2.303 * 150 / 64500 * (o * HBO2 + (1 - o) * HB)
    epi = m * MELANIN + (1 - m) * BASE
    derm = b * skin + (1 - b) * BASE
    a = SCATTER / (SCATTER + derm)
    k = (1 + 0.529) / (1 - 0.529)  # отражение изнутри от границы с воздухом, n = 1,4
    q = np.sqrt(3 * (1 - a))
    out = a / (1 + 2 * k * (1 - a) + (1 + 2 * k / 3) * q)
    # Через эпидерму свет идёт дважды и вразнобой: путь вдвое длиннее толщины.
    return np.exp(-2 * 2 * epi * EPIDERMIS) * out + SURFACE


def color(R, light=6504.0):
    """Спектр отражения → линейный sRGB под светом light (К), белый лист — (1, 1, 1)."""
    e = planck(light)
    xyz = (R * e) @ CMF.T / (e @ CMF[1])
    white = RGB @ ((e @ CMF.T) / (e @ CMF[1]))
    return xyz @ RGB.T / white


def _axis(lo, hi, n):
    return np.geomspace(lo, hi, n)


_M, _B, _O = _axis(0.004, 0.6, 24), _axis(0.0006, 0.12, 24), np.linspace(0.3, 1.0, 5)


@lru_cache(1)
def _table():
    m, b, o = np.meshgrid(_M, _B, _O, indexing="ij")
    return np.log(np.clip(color(reflectance(m, b, o)), 1e-4, None))


def _at(axis, x, log=True):
    x = np.clip(x, axis[0], axis[-1])
    f = (np.log(x / axis[0]) / np.log(axis[-1] / axis[0]) if log else (x - axis[0]) / (axis[-1] - axis[0])) * (len(axis) - 1)
    i = np.minimum(f.astype(int), len(axis) - 2)
    return i, f - i


def albedo(melanin, blood=REST_BLOOD, oxygen=REST_OXY):
    """Цвет кожи, линейный sRGB. Таблица по спектральной модели, ошибка интерполяции < 1 %."""
    m, b, o = np.broadcast_arrays(np.asarray(melanin, float), np.asarray(blood, float), np.asarray(oxygen, float))
    T = _table()
    (i, u), (j, v), (k, w) = _at(_M, m), _at(_B, b), _at(_O, o, False)
    out = 0.0
    for a, wa in ((0, 1 - u), (1, u)):
        for c, wc in ((0, 1 - v), (1, v)):
            for d, wd in ((0, 1 - w), (1, w)):
                out = out + T[i + a, j + c, k + d] * (wa * wc * wd)[..., None]
    return np.exp(out)


def _lab(rgb):
    xyz = np.linalg.solve(RGB, np.asarray(rgb, float)) / (0.9505, 1.0, 1.089)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


@lru_cache(None)
def monk(i):
    """Меланин кожи с тоном i (1…10) шкалы Monk: дробные тоны — между соседними."""
    lo = int(np.clip(np.floor(i), 1, 10))
    if i != lo and lo < 10:
        a, b = monk(lo), monk(lo + 1)
        return float(a ** (1 - (i - lo)) * b ** (i - lo))
    # Образцы Monk — плашки при ярком свете: бумага в том же свете белее белого, отсюда множитель.
    # Самые светлые образцы светлее живой кожи — для них просто минимум меланина.
    goal = _lab(to_linear(_hex(MONK[lo - 1])))[0]
    m = np.geomspace(0.008 * 1.22**lo, 0.42 if lo == 9 else 0.6, 400)
    return float(m[np.argmin(np.abs([_lab(q * 1.45)[0] - goal for q in albedo(m)]))])


def tinted(col, derm, blood=1.0, oxygen=REST_OXY):
    """Цвет col (hex) той же кожи, когда крови в ней стало в blood раз больше: губы, ногти, веки."""
    c = to_srgb(to_linear(_hex(col)) * shift(derm, derm.melanin, derm.blood * blood, oxygen))
    return "".join(f"{int(round(v * 255)):02x}" for v in np.clip(c, 0, 1))


# ------------------------------------------------------------------ рассеяние под поверхностью
_V = np.array([0.0064, 0.0484, 0.187, 0.567, 1.99, 7.41]) / 100  # дисперсии гауссиан, см²
_W = np.array([[0.233, 0.455, 0.649], [0.100, 0.336, 0.344], [0.118, 0.198, 0.0], [0.113, 0.007, 0.007], [0.358, 0.004, 0.0], [0.078, 0.0, 0.0]])
_R = np.geomspace(0.25, 40.0, 24)
_C = np.linspace(-1, 1, 129)


@lru_cache(1)
def _diffuse():
    """Освещённость D(радиус кривизны, косинус угла) по каналам: свет, вошедший рядом, выходит и там,
    куда прямой уже не достаёт. На пальце это широкая красная кромка, на спине — почти ничего."""
    x = np.linspace(-np.pi, np.pi, 721)
    th = np.arccos(_C)
    out = np.empty((len(_R), len(_C), 3))
    for i, r in enumerate(_R):
        d = 2 * r * np.abs(np.sin(x / 2))
        # Вдоль оси цилиндра свет тоже расходится: интеграл по ней оставляет от гауссианы 1/σ, а не 1/σ².
        R = (np.exp(-(d[:, None] ** 2) / (2 * _V)) / np.sqrt(_V)) @ _W
        lit = np.maximum(np.cos(th[:, None] + x), 0)
        # Узкие гауссианы уже шага сетки: их вклад — прямой свет в самой точке.
        out[i] = lit @ R / R.sum(0)
    return out - np.maximum(_C, 0)[None, :, None]


def scatter(cos, r):
    """Добавка к косинусу освещённости по каналам (…, 3): r — радиус кривизны, см."""
    T = _diffuse()
    c = (np.clip(cos, -1, 1) + 1) / 2 * (len(_C) - 1)
    j = np.minimum(c.astype(int), len(_C) - 2)
    v = (c - j)[..., None]
    i, u = _at(_R, np.asarray(r, float))
    u = u[..., None]
    return ((T[i, j] * (1 - v) + T[i, j + 1] * v) * (1 - u) + (T[i + 1, j] * (1 - v) + T[i + 1, j + 1] * v) * u).astype(np.float32)


# ------------------------------------------------------------------ краска
@dataclass(frozen=True)
class Derm:
    """Кожа человека. melanin — доля меланосом (monk(4) — светлая, monk(8) — тёмная), tan — загар
    открытых мест, freckles — веснушки 0…1, moles — сколько родинок, veins — насколько видны вены,
    oil — жирность (блик), seed — рисунок веснушек и родинок. Следы (relief.py), 0…1: even — ровность
    тона, blemish — прыщики, hair — волосы на теле, cellulite — бугристость бёдер, striae — растяжки."""

    melanin: float = 0.030
    blood: float = REST_BLOOD
    tan: float = 0.25
    freckles: float = 0.0
    moles: int = 9
    veins: float = 0.5
    oil: float = 0.5
    seed: int = 3
    even: float = 0.75
    blemish: float = 0.0
    hair: float = 0.0
    cellulite: float = 0.0
    striae: float = 0.0


def shift(derm, melanin, blood, oxygen, vivid=1.0):
    """Во сколько раз изменится цвет (линейный, по каналам), если в коже другие меланин и кровь."""
    a = albedo(melanin, blood, oxygen) / albedo(derm.melanin, derm.blood, REST_OXY)
    # Там, где кровь ушла вглубь и отдала кислород, свет рассеивается выше неё — отсюда синева.
    blue = np.clip(REST_OXY - np.asarray(oxygen, float), 0, 0.5)[..., None] * np.array([-0.30, 0.02, 0.62])
    return a**vivid * np.exp(blue)


def palette(tone=4.0, light=(1.0, 0.86, 0.68), sky=(0.56, 0.52, 0.74), derm=None, name="skin", **kw):
    """Материал кожи (look.Mat) для тона по шкале Monk: пять цветов — свет, полутон, тень, глубокая
    тень, линия — посчитаны из одной и той же кожи под прямым светом light и небом sky (линейный RGB)."""
    from .look import Mat

    d = derm or Derm(melanin=monk(float(tone)))
    base = albedo(d.melanin, d.blood)
    warm = albedo(d.melanin, d.blood * 2.2, 0.9)  # свет, прошедший глубже, собрал больше крови
    L, S = np.array(light), np.array(sky)

    def hexa(c):
        return "".join(f"{int(round(v * 255)):02x}" for v in np.clip(to_srgb(c), 0, 1))

    dark = float(np.clip(base[1] / 0.35, 0.12, 1.0))
    ink = np.array([0.045, 0.012, 0.020]) * (0.55 + 0.45 * dark)
    return Mat(hexa(base * L * 2.05 + 0.02), hexa(base * (L * 1.28 + S * 0.10)), hexa(warm * (L * 0.34 + S * 0.42)), hexa(warm * (L * 0.05 + S * 0.24) + ink * 0.3), hexa(ink),
               bounce=hexa(warm * (L * 0.42 + S * 0.30)), sheen=hexa(np.minimum(L * 0.72 + base * 0.5, 1.0)), wrap=0.12, name=name, soft=0.13,
               gloss=0.22 + 0.14 * (1 - dark), glow=hexa(albedo(d.melanin, d.blood * 7, 0.95) * (L * 0.95 + 0.05)), derm=d, **kw)  # fmt: skip


__all__ = ["MONK", "Derm", "albedo", "monk", "palette", "reflectance", "scatter", "shift"]
