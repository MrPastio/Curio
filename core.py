"""Ядро движка «кино»: кривые, шум, время, смешивание слоёв.

Слой — массив float32 (H, W, 4), цвет предумножен на альфу, значения 0..1.
"""
import math
import numpy as np
import cv2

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
    p = np.asarray(pts, np.float64)
    if len(p) < 3:
        return p if len(p) < 2 else np.linspace(p[0], p[-1], per)
    if closed:
        p = np.vstack([p[-1], p, p[0], p[1]])
    else:
        p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        seg = np.linalg.norm(p2 - p1)
        m = max(3, int(per * max(0.5, min(4.0, seg / 25.0))))
        t = np.linspace(0, 1, m, endpoint=False)[:, None]
        q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                   + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t)
        out.append(q)
    if not closed:
        out.append(p[-2][None])
    return np.vstack(out)


def resample(pts, step=2.0):
    p = np.asarray(pts, np.float64)
    if len(p) < 2:
        return p
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if d[-1] < 1e-9:
        return p[:1]
    n = max(2, int(d[-1] / step) + 1)
    s = np.linspace(0, d[-1], n)
    return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])]


def normals(p):
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return np.c_[-d[:, 1], d[:, 0]]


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
    """Фрактальный шум 0..1, scale — размер крупной детали в пикселях."""
    key = (h, w, round(scale, 2), octaves, seed)
    if cache and key in _FBM:
        return _FBM[key]
    rs = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    tot, amp, sc = 0.0, 1.0, scale
    for _ in range(octaves):
        gh, gw = max(2, int(h / sc) + 3), max(2, int(w / sc) + 3)
        g = rs.random((gh, gw), dtype=np.float32)
        up = cv2.resize(g, (int(gw * sc), int(gh * sc)), interpolation=cv2.INTER_CUBIC)
        oy, ox = rs.integers(0, max(1, up.shape[0] - h)), rs.integers(0, max(1, up.shape[1] - w))
        acc += amp * up[oy:oy + h, ox:ox + w]
        tot += amp
        amp *= 0.55
        sc = max(1.0, sc / 2.1)
    acc /= tot
    lo, hi = np.percentile(acc, 1), np.percentile(acc, 99)
    acc = np.clip((acc - lo) / max(1e-6, hi - lo), 0, 1)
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
