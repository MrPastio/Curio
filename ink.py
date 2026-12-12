"""Рисованная графика: кривые Безье, линия с нажимом, «кипение» линии (boil).

Рисунок задаётся как у иллюстратора: составные кубические кривые Безье (точки и рычаги) или
строки SVG-пути. Линия — заливка контура переменной ширины: тонкий вход, полный нажим, сход на нет.
Кипение — лёгкое дрожание рисунка от «листа к листу» (каждые 2 кадра новый лист), как в ручной анимации.
"""
import math
import re
import numpy as np

from .core import resample, smooth


# ---------------------------------------------------------------- кривые
def bez(cp, step=2.5, closed=False):
    """Составная кубическая Безье [p0, c1, c2, p1, c1, c2, p2, ...] (3n+1 точек) → ломаная.

    closed=True: контур замкнут, последняя точка совпадает с первой (её можно не повторять,
    тогда достаточно 3n точек).
    """
    P = np.asarray(cp, np.float64)
    if closed and (len(P) - 1) % 3 != 0:
        P = np.vstack([P, P[:1]])
    n = (len(P) - 1) // 3
    out = []
    for i in range(n):
        p0, p1, p2, p3 = P[3 * i:3 * i + 4]
        L = np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1) + np.linalg.norm(p3 - p2)
        m = max(3, int(L / step))
        t = np.linspace(0, 1, m, endpoint=False)[:, None]
        u = 1 - t
        out.append(u * u * u * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t * t * t * p3)
    out.append(P[-1][None])
    q = np.vstack(out)
    if closed:
        q = q[:-1]
    return q


def smooth_bez(pts, tension=0.33, closed=False):
    """Гладкая Безье через опорные точки (рычаги по соседям): быстрое рисование «по точкам»."""
    p = np.asarray(pts, np.float64)
    n = len(p)
    if n < 2:
        return p
    cp = [p[0]]
    rng = range(n) if closed else range(n - 1)
    for i in rng:
        a, b = p[i], p[(i + 1) % n]
        pa = p[i - 1] if (closed or i > 0) else 2 * a - b
        nb = p[(i + 2) % n] if (closed or i + 2 < n) else 2 * b - a
        c1 = a + (b - pa) * tension / 2
        c2 = b - (nb - a) * tension / 2
        cp += [c1, c2, b]
    return np.asarray(cp)


_TOK = re.compile(r'[MmCcSsQqLlHhVvZz]|-?\d*\.?\d+(?:e-?\d+)?')


def svg(d, step=2.5):
    """Строка SVG-пути → список ломаных (по одной на подпуть). Поддержка M C S Q L H V Z."""
    tok = _TOK.findall(d)
    i, cur, start, prev_c = 0, np.zeros(2), np.zeros(2), None
    paths, cp, cmd = [], [], None
    closed_flags = []

    def num():
        nonlocal i
        v = float(tok[i])
        i += 1
        return v

    def flush(closed=False):
        nonlocal cp
        if len(cp) >= 4:
            paths.append(bez(cp, step, closed=False))
            closed_flags.append(closed)
        cp = []

    while i < len(tok):
        if re.match(r'[A-Za-z]', tok[i]):
            cmd = tok[i]
            i += 1
            if cmd in 'Zz':
                if cp:
                    if np.linalg.norm(cp[-1] - start) > 1e-6:
                        cp += [cp[-1] + (start - cp[-1]) / 3, cp[-1] + (start - cp[-1]) * 2 / 3, start.copy()]
                    flush(True)
                cur = start.copy()
                prev_c = None
                continue
        rel = cmd.islower()
        base = cur if rel else np.zeros(2)
        C = cmd.upper()
        if C == 'M':
            flush()
            cur = base + (num(), num())
            start = cur.copy()
            cp = [cur.copy()]
            cmd = 'l' if rel else 'L'
            prev_c = None
        elif C == 'L':
            p = base + (num(), num())
            cp += [cur + (p - cur) / 3, cur + (p - cur) * 2 / 3, p]
            cur, prev_c = p, None
        elif C == 'H':
            x = num() + (cur[0] if rel else 0)
            p = np.array([x, cur[1]])
            cp += [cur + (p - cur) / 3, cur + (p - cur) * 2 / 3, p]
            cur, prev_c = p, None
        elif C == 'V':
            y = num() + (cur[1] if rel else 0)
            p = np.array([cur[0], y])
            cp += [cur + (p - cur) / 3, cur + (p - cur) * 2 / 3, p]
            cur, prev_c = p, None
        elif C == 'C':
            c1, c2, p = base + (num(), num()), base + (num(), num()), base + (num(), num())
            cp += [c1, c2, p]
            cur, prev_c = p, c2
        elif C == 'S':
            c1 = 2 * cur - prev_c if prev_c is not None else cur.copy()
            c2, p = base + (num(), num()), base + (num(), num())
            cp += [c1, c2, p]
            cur, prev_c = p, c2
        elif C == 'Q':
            q, p = base + (num(), num()), base + (num(), num())
            cp += [cur + 2 / 3 * (q - cur), p + 2 / 3 * (q - p), p]
            cur, prev_c = p, None
        else:
            raise ValueError(f'svg: команда {cmd} не поддерживается')
    flush()
    return paths


# ---------------------------------------------------------------- кипение
def boil(q, amp, seed, wl=90.0, closed=False):
    """Дрожание ломаной по нормали: плавная волна вдоль длины, своя на каждый лист (seed)."""
    q = np.asarray(q, np.float64)
    if amp <= 0 or len(q) < 3:
        return q
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    rs = np.random.default_rng(seed)
    off = np.zeros((len(q), 2))
    for k, f in enumerate((1.0, 2.3, 4.1)):
        ph = rs.uniform(0, 2 * math.pi, 2)
        a = amp / (1.6 ** k)
        w = 2 * math.pi / (wl / f)
        if closed and d[-1] > 0:
            w = 2 * math.pi * max(1, round(d[-1] / (wl / f))) / d[-1]
        off[:, 0] += a * np.sin(d * w + ph[0])
        off[:, 1] += a * np.sin(d * w * 1.13 + ph[1])
    return q + off


# ---------------------------------------------------------------- линия с нажимом
def _norm_dir(q):
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return np.c_[-d[:, 1], d[:, 0]]


def stroke_poly(q, w, tin=0.18, tout=0.3, wmin=0.08, prof=None, light=None, lk=0.0, wn=0.0, seed=0,
                cap=True, closed=False):
    """Контур мазка переменной ширины вокруг ломаной q (пиксели).

    w — полная ширина; tin/tout — доля длины на нажим и сход; wmin — ширина кончика от w;
    prof — функция t→множитель (свой рисунок нажима); light (x, y) — направление НА свет:
    сторона линии, отвёрнутая от света, толще в 1+lk раз (тень утяжеляет линию);
    wn — дрожание руки по ширине; cap — скруглить толстые концы.
    """
    q = np.asarray(q, np.float64)
    if closed:
        q = np.vstack([q, q[:1]])
    q = resample(q, max(0.6, w * 0.3))
    if len(q) < 2:
        return None
    n = _norm_dir(q)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    L = d[-1]
    if L < 1e-6:
        return None
    t = d / L
    if closed:
        env = np.ones_like(t)
    else:
        ei = np.array([smooth(x / tin) if tin > 0 else 1.0 for x in t])
        eo = np.array([smooth((1 - x) / tout) if tout > 0 else 1.0 for x in t])
        env = wmin + (1 - wmin) * ei * eo
    ww = w * env
    if prof is not None:
        ww = ww * np.asarray([prof(x) for x in t])
    if wn > 0:
        rs = np.random.default_rng(seed)
        ph = rs.uniform(0, 6.28, 3)
        ww = ww * (1 + wn * (0.5 * np.sin(d / max(4, w * 6) + ph[0]) + 0.3 * np.sin(d / max(2, w * 2.3) + ph[1])
                             + 0.2 * np.sin(d / max(1, w * 0.9) + ph[2])))
    if light is not None and lk > 0:
        lx, ly = light
        ll = math.hypot(lx, ly) + 1e-9
        away = np.clip(-(n[:, 0] * lx + n[:, 1] * ly) / ll, -1, 1)
        wl_ = ww * (1 + lk * np.clip(-away, 0, 1))   # левая сторона (по нормали)
        wr_ = ww * (1 + lk * np.clip(away, 0, 1))
    else:
        wl_ = wr_ = ww
    left = q + n * (wl_ / 2)[:, None]
    right = q - n * (wr_ / 2)[:, None]
    if closed:
        return [left, right[::-1]]
    parts = [left]
    if cap and wr_[-1] > 1.2:
        c, r = q[-1], (wl_[-1] + wr_[-1]) / 4
        a0 = math.atan2(n[-1, 1], n[-1, 0])
        a = np.linspace(a0, a0 - math.pi, 7)[1:-1]
        parts.append(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)])
    parts.append(right[::-1])
    if cap and wr_[0] > 1.2:
        c, r = q[0], (wl_[0] + wr_[0]) / 4
        a0 = math.atan2(-n[0, 1], -n[0, 0])
        a = np.linspace(a0, a0 - math.pi, 7)[1:-1]
        parts.append(np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)])
    return [np.vstack(parts)]


def lerp(a, b, t):
    return np.asarray(a, np.float64) * (1 - t) + np.asarray(b, np.float64) * t
