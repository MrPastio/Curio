"""Ядро Curio: время, кривые, шум, смешивание слоёв.

Слой — массив float32 (H, W, 4), цвет предумножен на альфу, значения 0..1.
Кривые, шум и размытие считает curio._native (Rust); простые формулы времени — здесь.
"""
import math
import numpy as np
from . import _native


# ---------------------------------------------------------------- цвет
def rgb(h):
    """'#RRGGBB' → np.array([r, g, b]) в 0..1."""
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def mix(a, b, t):
    return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t


# ---------------------------------------------------------------- время
def clamp01(x):
    return max(0.0, min(1.0, x))


def smooth(t):
    t = clamp01(t)
    return t * t * (3 - 2 * t)


def smoother(t):
    t = clamp01(t)
    return t * t * t * (t * (t * 6 - 15) + 10)


def ramp(t, t0, t1, f=smooth):
    """0 до t0, 1 после t1, плавно между."""
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return f((t - t0) / (t1 - t0))


def keys(t, pts, f=smooth):
    """Интерполяция по ключам [(время, значение), ...]; значения — числа или массивы."""
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1:
            k = f((t - t0) / max(1e-9, t1 - t0))
            if isinstance(v0, (int, float)):
                return v0 + (v1 - v0) * k
            return np.asarray(v0, np.float64) * (1 - k) + np.asarray(v1, np.float64) * k
    return pts[-1][1]


def wobble(t, seed=0, freq=0.5, octaves=3):
    """Плавный шум во времени в -1..1: дыхание камеры, покачивание."""
    rs = np.random.default_rng(seed)
    acc, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        f = freq * (2.03 ** o)
        ph = rs.uniform(0, 2 * math.pi, 2)
        acc += amp * (math.sin(2 * math.pi * f * t + ph[0]) * 0.6 + math.sin(2 * math.pi * f * 1.37 * t + ph[1]) * 0.4)
        tot += amp
        amp *= 0.5
    return acc / tot


# ---------------------------------------------------------------- кривые
def catmull(pts, closed=False, per=10):
    """Сплайн Катмулла — Рома через точки (n, 2); per — отсчётов на 25 единиц длины."""
    return _native.catmull(pts, closed, per)


def resample(pts, step=2.0):
    """Равномерные отсчёты вдоль ломаной с шагом step."""
    return _native.resample(pts, step)


def normals(p):
    """Единичные нормали к ломаной."""
    return _native.normals(p)


def ellipse(cx, cy, rx, ry, n=24, rot=0.0, a0=0.0, a1=2 * math.pi):
    a = np.linspace(a0, a1, n, endpoint=(a1 - a0) < 2 * math.pi - 1e-6)
    x, y = rx * np.cos(a), ry * np.sin(a)
    c, s = math.cos(rot), math.sin(rot)
    return np.c_[cx + c * x - s * y, cy + s * x + c * y]


def mirror(pts, cx=0.0):
    """Отражённая копия точек по вертикали x = cx (порядок обратный — для замыкания контура)."""
    p = np.asarray(pts, np.float64).copy()
    p[:, 0] = 2 * cx - p[:, 0]
    return p[::-1]


def sym(half, cx=0.0):
    """Симметричный замкнутый контур из правой половины (сверху вниз по центру)."""
    h = np.asarray(half, np.float64)
    return np.vstack([h, mirror(h, cx)[1:-1]])


def xf(pts, dx=0.0, dy=0.0, s=1.0, rot=0.0, ox=0.0, oy=0.0):
    """Поворот и масштаб вокруг (ox, oy), потом сдвиг."""
    p = np.asarray(pts, np.float64) - (ox, oy)
    c, si = math.cos(rot), math.sin(rot)
    p = np.c_[c * p[:, 0] - si * p[:, 1], si * p[:, 0] + c * p[:, 1]] * s
    return p + (ox + dx, oy + dy)


def lerp_pts(a, b, t):
    return np.asarray(a, np.float64) * (1 - t) + np.asarray(b, np.float64) * t


# ---------------------------------------------------------------- шум
_FBM = {}


def fbm(h, w, scale=60.0, octaves=5, seed=0, cache=True):
    """Фрактальный шум 0..1 (float32 h×w), scale — размер крупной детали в пикселях."""
    key = (h, w, round(scale, 2), octaves, seed)
    if cache and key in _FBM:
        return _FBM[key]
    acc = _native.fbm(h, w, float(scale), octaves, int(seed))
    if cache and len(_FBM) < 64:
        _FBM[key] = acc
    return acc


def tile_noise(h, w, x0, y0, scale, seed, big=2048):
    """Кусок большой фиксированной текстуры шума: шум «приклеен» к миру, а не к кадру."""
    T = fbm(big, big, scale, seed=seed)
    ys = (np.arange(h) + int(y0)) % big
    xs = (np.arange(w) + int(x0)) % big
    return T[np.ix_(ys, xs)]


# ---------------------------------------------------------------- слои
def layer(h, w):
    return np.zeros((h, w, 4), np.float32)


def over(dst, src, x0=0, y0=0):
    """Наложить предумноженный src на dst со смещением, с обрезкой по краям."""
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    ax, ay = max(0, x0), max(0, y0)
    bx, by = min(W, x0 + w), min(H, y0 + h)
    if bx <= ax or by <= ay:
        return dst
    s = src[ay - y0:by - y0, ax - x0:bx - x0]
    d = dst[ay:by, ax:bx]
    d *= (1 - s[..., 3:4])
    d += s
    return dst


def flatten(base_rgb, lay):
    """Положить слой на непрозрачную картинку RGB."""
    return base_rgb * (1 - lay[..., 3:4]) + lay[..., :3]


def blur(img, sigma):
    """Размытие по Гауссу (ядро int(3σ)·2+1, край продолжается последним пикселем); σ ≤ 0,3 — без размытия."""
    if sigma <= 0.3:
        return img
    return _native.blur(img, float(sigma))
