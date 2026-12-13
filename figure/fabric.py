"""Ткань: сетка точек поверх тела, а не тело с запасом.

Прежняя модель (кольца тела + постоянный запас, одно кольцо — один эллипс) давала типичные дефекты:
  - рукав и штанина — одна цепочка колец через локоть и колено: на сгибе кольца перекручиваются,
    внутренняя сторона выворачивается (тёмный «срез трубы» на локте);
  - ткань повторяет тело во всех впадинах — брюки как лосины, свитер с талией;
  - вещи не знают друг о друге и о теле: нижний слой торчит сквозь верхний, колени — сквозь юбку,
    фартук висит доской в стороне от тела;
  - у ткани нет веса и инерции: подол не качается и не провисает.

Здесь вещь — сетка P (кольца × точки по кругу) с координатами выкройки (вдоль — см от верха, по кругу —
доля окружности). Порядок сборки одной детали:
  1. направляющая — кольца тела (body.rings) вдоль кости в полярном виде: радиус на K углах;
  2. посадка — радиус ткани = огибающая (тело + запас) с ограниченным наклоном вдоль и по кругу:
     ткань перекидывается через впадины (икра, талия, ложбинка спины), а не облегает их;
  3. вес — у наклонённой детали ткань провисает вниз (низ кольца дальше от тела, верх лежит на нём);
  4. столкновения — точки, попавшие внутрь тела, нижних вещей или предметов, выталкиваются наружу
     (Tube.depth: трубка из колец с полярным радиусом, скруглённые концы), смещение сглаживается;
  5. сгибы — рукав и штанина разрезаны на суставе на две детали с куполом на стыке (как тело): локоть и
     колено круглые снаружи, на внутренней стороне — заломы; кольца никогда не перекручиваются;
  6. свободные части (юбка, подол кожуха, фартук, хвост платка) — пряди, падающие под весом от линии
     крепления, ряд за рядом (drape): обтекают бёдра и колени, лежат на коленях сидящей, между коленями
     держатся кругом ткани; инерция — отклик затухающей пружины на движение тела (lag), по истории поз.
Складки — геометрией по координатам выкройки (не ползут по ткани в движении) и линиями-акцентами.

Единицы — сантиметры мира, как во всей фигуре.
"""

from dataclasses import dataclass, field
from collections import OrderedDict
from functools import lru_cache
from math import pi

import numpy as np

from .geom import Z, ortho_part, unit, v3
from .volume import FreeSection

K = 32  # точек по кругу у детали по умолчанию
GRAVITY = np.array([0.0, 0.0, -1.0])


# ------------------------------------------------------------------ полярные кольца
def thetas(K_):
    return np.linspace(0, 2 * pi, K_, endpoint=False)


def ellipse_polar(sec, e1, e2, th):
    """Полярный радиус эллиптического сечения sec по направлениям cos·e1 + sin·e2 (в плоскости)."""
    d = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
    ru, rv = max(np.linalg.norm(sec.u), 1e-9), max(np.linalg.norm(sec.v), 1e-9)
    a = d @ (sec.u / ru) / ru
    b = d @ (sec.v / rv) / rv
    return 1.0 / np.sqrt(np.maximum(a * a + b * b, 1e-12))


def frames_along(C, first_e1=None, axes=None):
    """Оси колец вдоль ломаной центров C: касательная и параллельный перенос (без лишней закрутки)."""
    S = len(C)
    if axes is None:
        A = np.empty((S, 3))
        if S == 1:
            A[0] = (0, 0, 1)
        else:
            A[1:-1] = C[2:] - C[:-2]
            A[0] = C[1] - C[0]
            A[-1] = C[-1] - C[-2]
        A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    else:
        A = np.asarray(axes, float)
    E1 = np.empty((S, 3))
    e = unit(ortho_part(v3(first_e1 if first_e1 is not None else (1, 0, 0)), A[0]), fallback=np.cross(A[0], (0, 1, 0)))
    for i in range(S):
        e = unit(ortho_part(e, A[i]), fallback=E1[i - 1] if i else np.cross(A[0], (0, 1, 0)))
        E1[i] = e
    E2 = np.cross(A, E1)
    return A, E1, E2


@dataclass
class Guide:
    """Направляющая детали: центры C, оси колец A (вдоль), E1, E2 (в плоскости кольца), длина по
    выкройке s (см от начала), радиус тела Rb (S, K) на углах thetas(K)."""

    C: np.ndarray
    A: np.ndarray
    E1: np.ndarray
    E2: np.ndarray
    s: np.ndarray
    Rb: np.ndarray

    @property
    def K(self):
        return self.Rb.shape[1]

    def dirs(self):
        th = thetas(self.K)
        return np.cos(th)[None, :, None] * self.E1[:, None, :] + np.sin(th)[None, :, None] * self.E2[:, None, :]

    def points(self, R):
        return self.C[:, None, :] + self.dirs() * np.asarray(R)[..., None]

    def cut(self, i0, i1):
        sl = slice(i0, i1)
        return Guide(self.C[sl], self.A[sl], self.E1[sl], self.E2[sl], self.s[sl], self.Rb[sl])

    def angle_of(self, i, d):
        """Угол (рад) на кольце i, смотрящий в мировом направлении d."""
        return float(np.arctan2(np.dot(d, self.E2[i]), np.dot(d, self.E1[i]))) % (2 * pi)


def _cr(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def guide(secs, step=1.6, K_=K, e1_hint=None, s0=0.0):
    """Направляющая по эллиптическим сечениям тела: центры и полуоси — сплайном, кольца — через
    равные step см по дуге. Ось ширины каждого кольца — ось u сечения тела (закрутка предплечья
    сохраняется)."""
    secs = list(secs)
    n = len(secs)
    Cs = np.array([s.c for s in secs])
    Us = [s.u for s in secs]
    Vs = [s.v for s in secs]
    for i in range(1, n):  # знаки осей по соседям (эллипс симметричен)
        if np.dot(Us[i], Us[i - 1]) < 0:
            Us[i] = -Us[i]
        if np.dot(Vs[i], Vs[i - 1]) < 0:
            Vs[i] = -Vs[i]
    per = 8
    cs, us, vs = [], [], []
    for i in range(n - 1):
        a, b, c, d = max(0, i - 1), i, i + 1, min(n - 1, i + 2)
        for j in range(per):
            t = j / per
            cs.append(_cr(Cs[a], Cs[b], Cs[c], Cs[d], t))
            us.append(_cr(Us[a], Us[b], Us[c], Us[d], t))
            vs.append(_cr(Vs[a], Vs[b], Vs[c], Vs[d], t))
    cs.append(Cs[-1])
    us.append(Us[-1])
    vs.append(Vs[-1])
    cs, us, vs = np.array(cs), np.array(us), np.array(vs)
    seg = np.linalg.norm(np.diff(cs, axis=0), axis=1)
    acc = np.concatenate([[0], np.cumsum(seg)])
    L = acc[-1]
    m = max(2, int(np.ceil(L / step)) + 1)
    sq = np.linspace(0, L, m)
    idx = np.clip(np.searchsorted(acc, sq, side="right") - 1, 0, len(cs) - 2)
    w = ((sq - acc[idx]) / np.maximum(acc[idx + 1] - acc[idx], 1e-9))[:, None]
    C = cs[idx] * (1 - w) + cs[idx + 1] * w
    U = us[idx] * (1 - w) + us[idx + 1] * w
    V = vs[idx] * (1 - w) + vs[idx + 1] * w
    A, _, _ = frames_along(C)
    E1 = np.array([unit(ortho_part(U[i], A[i]), fallback=np.cross(A[i], (0, 0, 1))) for i in range(m)])
    if e1_hint is not None and np.dot(E1[0], e1_hint) < 0:
        E1 = -E1
    E2 = np.cross(A, E1)
    th = thetas(K_)
    from .volume import Section

    Rb = np.array([ellipse_polar(Section(C[i], U[i], V[i]), E1[i], E2[i], th) for i in range(m)])
    return Guide(C, A, E1, E2, sq + s0, Rb)


def join(*gs):
    """Склеить направляющие подряд (рукав: плечо + предплечье) с общей длиной выкройки."""
    out = [gs[0]]
    for g in gs[1:]:
        prev = out[-1]
        ds = float(np.linalg.norm(g.C[0] - prev.C[-1]))
        g = Guide(g.C, g.A, g.E1 if np.dot(g.E1[0], prev.E1[-1]) >= 0 else -g.E1,
                  g.E2 if np.dot(g.E1[0], prev.E1[-1]) >= 0 else -g.E2, g.s - g.s[0] + prev.s[-1] + ds, g.Rb)
        out.append(g)
    return Guide(*[np.concatenate([getattr(g, f) for g in out]) for f in ("C", "A", "E1", "E2", "s", "Rb")])


# ------------------------------------------------------------------ посадка
def envelope_along(R, s, slope):
    """Огибающая вдоль: ткань не проваливается во впадину глубже, чем позволяет наклон slope
    (см на см). Малый наклон — прямой крой (брюки ниже колена висят цилиндром)."""
    if slope is None or len(R) < 2:
        return R
    d = np.abs(s[:, None] - s[None, :])  # (S, S)
    sl = np.broadcast_to(np.asarray(slope, float).reshape(-1, 1), d.shape) if np.ndim(slope) else slope
    return np.max(R[None, :, :] - (sl * d)[:, :, None], axis=1)


def envelope_around(R, lam):
    """Огибающая по кругу: ткань перекидывается через ложбинку (спина, грудь), lam — допустимый
    спад радиуса на радиан в долях среднего радиуса."""
    if not lam:
        return R
    K_ = R.shape[1]
    th = thetas(K_)
    dth = np.abs(th[:, None] - th[None, :])
    dth = np.minimum(dth, 2 * pi - dth)
    rm = R.mean(axis=1, keepdims=True)
    return np.max(R[:, None, :] - lam * rm[:, :, None] * dth[None, :, :], axis=2)


def sag(g: Guide, amount, down=GRAVITY):
    """Провис ткани под весом: добавка к радиусу (S, K) — внизу кольца amount × наклон кольца,
    вверху ноль (там ткань лежит на теле)."""
    gp = down[None, :] - g.A * (g.A @ down)[:, None]
    tilt = np.linalg.norm(gp, axis=1)
    th = thetas(g.K)
    a_down = np.arctan2(np.einsum("sk,sk->s", gp, g.E2), np.einsum("sk,sk->s", gp, g.E1))
    c = np.cos(th[None, :] - a_down[:, None])
    return np.asarray(amount, float).reshape(-1, 1) * tilt[:, None] * np.maximum(c, 0.0) ** 2


def bump(s, centers, width):
    """Гладкий бугор вдоль выкройки (0…1): exp(−(s−c)²/w²) по ближайшему центру."""
    s = np.asarray(s, float)
    out = np.zeros_like(s)
    for c in np.atleast_1d(centers):
        out = np.maximum(out, np.exp(-((s - c) / width) ** 2))
    return out


def smooth_ring(F, n=1, w=0.25):
    """Сглаживание поля (S, K, …) по кругу и вдоль (n проходов окном [w, 1−2w, w])."""
    F = np.asarray(F, float).copy()
    for _ in range(n):
        F = w * np.roll(F, 1, axis=1) + (1 - 2 * w) * F + w * np.roll(F, -1, axis=1)
        if len(F) > 2:
            G = F.copy()
            G[1:-1] = w * F[:-2] + (1 - 2 * w) * F[1:-1] + w * F[2:]
            F = G
    return F


# ------------------------------------------------------------------ препятствия
class Tube:
    """Препятствие — трубка из колец: центры C (S, 3), оси в плоскости E1, E2, полярный радиус R (S, M)
    на равных углах. Концы скруглены куполом (cap), поэтому локоть и колено закрыты. depth(Q) →
    насколько точка внутри (см, > 0 — внутри) и направление наружу."""

    def __init__(self, C, E1, E2, R, cap=(True, True), name=""):
        self.C = np.asarray(C, float)
        self.E1 = np.asarray(E1, float)
        self.E2 = np.asarray(E2, float)
        self.R = np.asarray(R, float)
        self.cap = cap
        self.name = name
        self.lo = (self.C - self.R.max(axis=1, keepdims=True)).min(axis=0)
        self.hi = (self.C + self.R.max(axis=1, keepdims=True)).max(axis=0)

    @classmethod
    def of_sections(cls, secs, M=24, cap=(True, True), name="", grow=0.0):
        secs = list(secs)
        C = np.array([s.c for s in secs])
        if len(secs) == 1:
            A = np.array([secs[0].axis])
        else:
            A, _, _ = frames_along(C)
        E1 = np.array([unit(ortho_part(s.u, A[i]), fallback=np.cross(A[i], (0, 0, 1))) for i, s in enumerate(secs)])
        for i in range(1, len(E1)):
            if np.dot(E1[i], E1[i - 1]) < 0:
                E1[i] = -E1[i]
        E2 = np.cross(A, E1)
        th = thetas(M)
        R = np.array([ellipse_polar(s, E1[i], E2[i], th) for i, s in enumerate(secs)]) + grow
        return cls(C, E1, E2, R, cap, name)

    @classmethod
    def of_grid(cls, P, M=24, cap=(True, True), name="", grow=0.0):
        P = np.asarray(P, float)
        C = P.mean(axis=1)
        A, E1, E2 = frames_along(C, first_e1=P[0, 0] - C[0])
        th = thetas(M)
        R = np.empty((len(P), M))
        for i in range(len(P)):
            rel = P[i] - C[i]
            x, y = rel @ E1[i], rel @ E2[i]
            a = np.arctan2(y, x) % (2 * pi)
            r = np.hypot(x, y)
            o = np.argsort(a)
            a, r = a[o], r[o]
            R[i] = np.interp(th, np.r_[a - 2 * pi, a, a + 2 * pi], np.r_[r, r, r])
        return cls(C, E1, E2, R + grow, cap, name)

    def depth(self, Q):
        Q = np.asarray(Q, float)
        n = len(Q)
        pen = np.full(n, -np.inf)
        out = np.zeros((n, 3))
        if n == 0:
            return pen, out
        rmax = self.R.max()
        near = np.all((Q >= self.lo - rmax * 0.2) & (Q <= self.hi + rmax * 0.2), axis=1)
        if not near.any():
            return pen, out
        q = Q[near]
        S = len(self.C)
        M = self.R.shape[1]
        if S == 1:
            a = self.C[:1]
            seg = np.cross(self.E1[:1], self.E2[:1]) * 1e-3
        else:
            a = self.C[:-1]
            seg = self.C[1:] - self.C[:-1]
        L2 = np.maximum(np.einsum("sk,sk->s", seg, seg), 1e-12)
        L = np.sqrt(L2)
        ax = seg / L[:, None]
        rel = q[:, None, :] - a[None]  # (n, m, 3)
        t = np.einsum("nmk,mk->nm", rel, seg) / L2[None]
        tc = np.clip(t, 0, 1)
        over = (t - tc) * L[None]  # см за концом звена
        m = len(a)
        valid = over == 0
        if self.cap[0]:
            valid[:, 0] |= t[:, 0] < 0
        if self.cap[-1]:
            valid[:, m - 1] |= t[:, m - 1] > 1
        i1 = np.minimum(np.arange(m) + 1, S - 1)
        e1 = self.E1[:m][None] * (1 - tc[..., None]) + self.E1[i1][None] * tc[..., None]
        e1 = e1 - ax[None] * np.einsum("nmk,mk->nm", e1, ax)[..., None]
        e1 /= np.maximum(np.linalg.norm(e1, axis=2, keepdims=True), 1e-9)
        e2 = np.cross(ax[None], e1)
        d = rel - tc[..., None] * seg[None]
        x = np.einsum("nmk,nmk->nm", d, e1)
        y = np.einsum("nmk,nmk->nm", d, e2)
        rho = np.hypot(x, y)
        f = (np.arctan2(y, x) % (2 * pi)) / (2 * pi) * M
        j0 = np.floor(f).astype(int) % M
        j1 = (j0 + 1) % M
        wj = f - np.floor(f)
        rows0 = self.R[:m]
        rows1 = self.R[i1]
        mi = np.broadcast_to(np.arange(m)[None], j0.shape)
        r0 = rows0[mi, j0] * (1 - wj) + rows0[mi, j1] * wj
        r1 = rows1[mi, j0] * (1 - wj) + rows1[mi, j1] * wj
        r = r0 * (1 - tc) + r1 * tc
        dist = np.sqrt(rho * rho + over * over)
        p = np.where(valid, r - dist, -np.inf)
        best = np.argmax(p, axis=1)
        ii = np.arange(len(q))
        pb = p[ii, best]
        rb = rho[ii, best]
        ob = over[ii, best]
        radial = (x[ii, best, None] * e1[ii, best] + y[ii, best, None] * e2[ii, best])
        dirv = radial + ax[best] * ob[:, None]
        nrm = np.linalg.norm(dirv, axis=1, keepdims=True)
        fallback = e1[ii, best]
        dirv = np.where(nrm > 1e-6, dirv / np.maximum(nrm, 1e-12), fallback)
        del rb
        pen[near] = pb
        out[near] = dirv
        return pen, out


class Sdf:
    """Препятствие-предмет по полю расстояния (скамья): внутри — минус."""

    def __init__(self, fn, name=""):
        self.fn = fn
        self.name = name

    def depth(self, Q):
        Q = np.asarray(Q, float)
        d = self.fn(Q)
        h = 0.25
        g = np.stack([self.fn(Q + np.array(e) * h) - self.fn(Q - np.array(e) * h)
                      for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))], axis=1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        return -d, g


class Floor:
    def __init__(self, z=0.0):
        self.z = z
        self.name = "floor"

    def depth(self, Q):
        Q = np.asarray(Q, float)
        return self.z - Q[:, 2], np.tile([0.0, 0.0, 1.0], (len(Q), 1))


def push(P, colliders, gap=0.3, iters=2, floor_of=None):
    """Вытолкнуть точки P (…, 3) из препятствий на зазор gap. floor_of — препятствия-«пол»
    (тело под тканью): после чужого толчка точку возвращают на них (ткань между рукой и боком)."""
    shp = P.shape
    Q = P.reshape(-1, 3).copy()
    hit = np.zeros(len(Q), bool)
    for _ in range(iters):
        for col in colliders:
            g = gap(col) if callable(gap) else gap
            pen, d = col.depth(Q)
            m = pen + g > 0
            if m.any():
                Q[m] += d[m] * (pen[m] + g)[:, None]
                hit |= m
        for col in floor_of or ():
            pen, d = col.depth(Q)
            m = pen + 0.15 > 0
            if m.any():
                Q[m] += d[m] * (pen[m] + 0.15)[:, None]
    return Q.reshape(shp), hit.reshape(shp[:-1])


def settle(P, colliders, gap=0.3, floor_of=None, smooth=2):
    """Столкновения с гладким результатом: толчок, сглаживание смещения (без острых бугров на месте
    кончика кости), ещё один толчок — без сглаживания, чтобы ничего не осталось внутри."""
    if not colliders and not floor_of:
        return P
    P0 = P
    P1, hit = push(P0, colliders, gap, floor_of=floor_of)
    if smooth and hit.any():
        D = smooth_ring(P1 - P0, n=smooth)
        P1 = P0 + np.where(np.linalg.norm(D, axis=-1, keepdims=True) > np.linalg.norm(P1 - P0, axis=-1, keepdims=True),
                           D, P1 - P0)
        P1, _ = push(P1, colliders, gap, iters=2, floor_of=floor_of)
    return P1


# ------------------------------------------------------------------ купола на стыках
def dome(P, axis, length, n=4, back=False, shrink=1.0):
    """Купол на конце детали: кольца сужаются к оси по четверти окружности. P — крайнее кольцо (K, 3),
    axis — наружу от детали, shrink — купол чуть уже края (прячется в соседней детали). Возвращает
    кольца (n, K, 3) от края к кончику."""
    c = P.mean(axis=0)
    rel = P - c
    out = []
    for a in np.linspace(0, pi / 2, n + 1)[1:]:
        k = max(np.cos(a), 0.06) * shrink
        out.append(c + axis * length * np.sin(a) + rel * k)
    arr = np.array(out)
    return arr[::-1] if back else arr


# ------------------------------------------------------------------ пряди (свободная ткань)
def drape(top, rows, colliders, flare=0.0, hoop=None, down=GRAVITY, gap=0.35, out_dir=None, sheet=False,
          lift=None, stiff=0.6):
    """Свободная ткань рядами сверху вниз: каждая прядь (столбец сетки) падает под весом с длиной
    звена rows[i], отклоняется наружу на flare[i] (А-силуэт), выталкивается из препятствий и
    удерживается кругом ткани hoop[i] (длина между соседними прядями, сжатие можно — это сборка).

    top (K, 3) — линия крепления; rows (n,) — длины звеньев; flare (n,) — наклон наружу (тангенс);
    sheet — лист (фартук): крайние пряди без соседа по кругу; stiff — жёсткость ряда на изгиб.
    lift не нужен: инерция добавляется потом (lag). Возвращает (n + 1, K, 3)."""
    top = np.asarray(top, float)
    Kp = len(top)
    rows = np.asarray(rows, float)
    n = len(rows)
    flare = np.broadcast_to(np.asarray(flare, float), (n,))
    out = [top]
    prev = top
    for i in range(n):
        c = prev.mean(axis=0)
        if out_dir is not None:
            od = np.broadcast_to(np.asarray(out_dir, float), prev.shape)
        else:
            od = prev - c
            od = od - np.outer(od @ down, down)
            od /= np.maximum(np.linalg.norm(od, axis=1, keepdims=True), 1e-9)
        if i:
            # Ткань продолжает своё направление (не ломается в каждом ряду), но тяжелеет вниз.
            cont = unit_rows(out[-1] - out[-2])
            d = unit_rows(cont * 0.55 + down[None] * 0.45 + od * flare[i])
        else:
            d = unit_rows(np.broadcast_to(down, prev.shape) + od * flare[i])
        Qf = prev + d * rows[i]
        Q = Qf
        for _ in range(4):
            Qp, hit = push(Q, colliders, gap, iters=1)
            if stiff and hit.any():
                # Жёсткость по кругу: опора передаётся соседним прядям (берётся большая из своей и
                # сглаженной), ряд не рассыпается — колено под тканью, а не между прядями. Свободный
                # ряд не трогается, поэтому А-силуэт не сжимается.
                D = Qp - Qf
                Ds = _ring_avg(D, sheet, stiff)
                D = np.where(np.linalg.norm(Ds, axis=1, keepdims=True) > np.linalg.norm(D, axis=1, keepdims=True), Ds, D)
                Qp = Qf + D
            Q = Qp
            if hoop is not None:
                Q = hoop_limit(Q, hoop[i], sheet=sheet)
            Q = prev + unit_rows(Q - prev) * rows[i]
        Q, _ = push(Q, colliders, gap, iters=2)
        out.append(Q)
        prev = Q
    return np.array(out)


def hang(X, rows, colliders, hoop=None, sheet=False, gap=0.35, iters=16, friction=0.5, down=GRAVITY, tol=0.03,
         stiff=0.3):
    """Равновесие свободной ткани под весом (позиционная динамика): верхний ряд закреплён, ткань
    нерастяжима вдоль прядей (rows) и по кругу (hoop, сжиматься можно — это складки), не проходит
    сквозь препятствия и держится трением на опоре. Начинает с раскладки прядями (drape) и тянет
    её туда, куда ткань сползла бы сама: подол, свисающий с колен сидящей, вытягивает юбку вперёд по
    коленям, а на скамье ткань остаётся лежать. stiff — жёсткость на изгиб по кругу: соседние пряди
    не расходятся по разные стороны колена, ткань перекидывается через него, а между коленями
    провисает мягко. X (n + 1, K, 3) → то же."""
    X = np.array(X, float, copy=True)
    n = len(X) - 1
    rows = np.asarray(rows, float)
    g = 0.35 * float(rows.mean())
    for _ in range(iters):
        X0 = X.copy()
        X[1:] += down * g
        for _ in range(2):
            # снизу вверх: вес нижней ткани тянет верхнюю (обе стороны звена двигаются)
            for i in range(n, 1, -1):
                d = X[i] - X[i - 1]
                L = np.linalg.norm(d, axis=1, keepdims=True)
                ex = np.maximum(L - rows[i - 1], 0) / np.maximum(L, 1e-9) * d
                X[i] -= 0.5 * ex
                X[i - 1] += 0.5 * ex
            # сверху вниз: от закреплённого края длина прядей точная
            for i in range(1, n + 1):
                d = X[i] - X[i - 1]
                L = np.linalg.norm(d, axis=1, keepdims=True)
                X[i] = X[i - 1] + d * np.minimum(1.0, rows[i - 1] / np.maximum(L, 1e-9))
                if hoop is not None:
                    X[i] = hoop_limit(X[i], hoop[i - 1], iters=1, sheet=sheet)
        Q, hit = push(X[1:], colliders, gap, iters=1)
        if stiff and hit.any():
            D = Q - X[1:]
            Ds = np.stack([_ring_avg(Dr, sheet, stiff) for Dr in D])
            D = np.where(np.linalg.norm(Ds, axis=-1, keepdims=True) > np.linalg.norm(D, axis=-1, keepdims=True), Ds, D)
            Q = X[1:] + D
            hit = hit | (np.linalg.norm(D, axis=-1) > 1e-6)
        # трение: у точек на опоре скольжение вдоль неё за шаг гасится
        D = Q - X0[1:]
        N = Q - X[1:]
        Nn = np.linalg.norm(N, axis=-1, keepdims=True)
        nrm = N / np.maximum(Nn, 1e-9)
        tang = D - np.sum(D * nrm, axis=-1, keepdims=True) * nrm
        X[1:] = np.where(hit[..., None], Q - friction * tang, Q)
        if np.abs(X - X0).max() < tol:
            break
    X[1:], _ = push(X[1:], colliders, gap, iters=2)
    return X


def refine(P, colliders, gap=0.3, k=2):
    """Сетка гуще по кругу (периодический Catmull-Rom) с толчком новых точек из препятствий: между
    редкими прядями хорда иначе срезает выпуклое (край голенища, колено) и оно торчит сквозь ткань.
    P (S, K, 3) → (S, K·k, 3); верхний ряд (крепление) не толкается."""
    P = np.asarray(P, float)
    S, K_, _ = P.shape
    t = np.arange(K_ * k) / k
    i1 = np.floor(t).astype(int)
    u = (t - i1)[None, :, None]
    p0, p1, p2, p3 = (P[:, (i1 + o) % K_] for o in (-1, 0, 1, 2))
    Q = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
    Q[1:], _ = push(Q[1:], colliders, gap, iters=2)
    return Q


def _ring_avg(D, sheet, k):
    """Сглаживание по кругу (или вдоль листа) с весом k: себя (1 − k), соседей k/2."""
    if sheet:
        nb = D.copy()
        nb[1:-1] = 0.5 * (D[:-2] + D[2:])
    else:
        nb = 0.5 * (np.roll(D, 1, axis=0) + np.roll(D, -1, axis=0))
    return D + k * (nb - D)


def unit_rows(V):
    V = np.asarray(V, float)
    return V / np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-9)


def hoop_limit(Q, rest, iters=3, sheet=False):
    """Круг ткани: соседние пряди не расходятся дальше rest (длина ткани между ними); ближе — можно."""
    Q = Q.copy()
    Kp = len(Q)
    rest = np.broadcast_to(np.asarray(rest, float), (Kp,))
    for _ in range(iters):
        nb = np.roll(Q, -1, axis=0)
        d = nb - Q
        L = np.linalg.norm(d, axis=1)
        ex = np.maximum(L - rest, 0.0)
        if sheet:
            ex[-1] = 0.0
        if not ex.any():
            break
        corr = d / np.maximum(L, 1e-9)[:, None] * (ex * 0.5)[:, None]
        Q += corr
        Q -= np.roll(corr, 1, axis=0)
    return Q


def hoop_strain(P, rest, sheet=False):
    """Сжатие круга ткани (0 — натянута, 0.4 — на 40 % короче выкройки) в каждой точке (S, K)."""
    d = np.linalg.norm(np.roll(P, -1, axis=1) - P, axis=2)
    c = 1.0 - d / np.maximum(np.asarray(rest, float).reshape(len(P), -1), 1e-9)
    if sheet:
        c[:, -1] = c[:, -2]
    c = np.clip(c, 0.0, 0.95)
    return 0.5 * (c + np.roll(c, 1, axis=1))


# ------------------------------------------------------------------ инерция
@lru_cache(maxsize=64)
def _h(omega, zeta, taus, fade=None):
    taus = np.asarray(taus, float)
    wd = omega * np.sqrt(max(1e-6, 1 - zeta * zeta))
    h = np.exp(-zeta * omega * taus) * np.sin(wd * taus) / wd
    if fade:
        # Хвост отклика плавно гаснет к краю окна истории: узел, уходящий из окна, уже ничего не
        # весит — иначе на каждом шаге сетки подол дёргался бы на долю миллиметра (рябь).
        x = np.clip((taus - 0.6 * fade) / (0.4 * fade), 0, 1)
        h = h * (0.5 + 0.5 * np.cos(np.pi * x))
    return h


def lag(times, X, t, omega=7.5, zeta=0.32, fade=None):
    """Отставание ткани от её «спокойной» формы: отклик затухающей пружины (частота omega рад/с,
    затухание zeta) на ускорение формы X по истории. times — моменты (по возрастанию, последний — t),
    X — формы в эти моменты (n, …, 3), кусочно-линейно между ними; fade — возраст узла, к которому
    его вклад плавно сходит на нет (длина окна истории). Детерминировано: результат зависит только
    от t, поэтому кадры можно считать параллельно и в любом порядке."""
    times = np.asarray(times, float)
    if len(times) < 3:
        return np.zeros_like(X[-1])
    dt = np.diff(times)
    V = np.diff(X, axis=0) / dt.reshape((-1,) + (1,) * (X.ndim - 1))  # скорость на отрезках
    A = V[1:] - V[:-1]  # толчки ускорения в узлах times[1:-1]
    taus = tuple(np.round(t - times[1:-1], 6))
    h = _h(float(omega), float(zeta), taus, None if fade is None else round(float(fade), 6))
    return -np.tensordot(h, A, axes=(0, 0))


@dataclass
class History:
    """Позы фигуры во времени для инерции ткани: fn(t) → Skel (или None до начала плана).
    key — устойчивое имя (план, фигура): по нему кэшируются формы ткани между кадрами.
    step — шаг выборки истории, window — сколько секунд помнить."""

    fn: object
    key: str
    t0: float = -1e9
    step: float = 1 / 12
    window: float = 1.25

    def __call__(self, t):
        return self.at(t)

    def at(self, t):
        return _skel_at(self, round(max(t, self.t0), 6))

    def knots(self, t):
        """Моменты выборки: сетка с шагом step по абсолютному времени (общая у соседних кадров) + t."""
        g = np.floor((t - 1e-9) / self.step) * self.step
        n = int(np.ceil(self.window / self.step))
        ts = [g - k * self.step for k in range(n, -1, -1)]
        ts = [max(x, self.t0) for x in ts]
        out = []
        for x in ts + [t]:
            if not out or x > out[-1] + 1e-6:
                out.append(x)
        return out

    def __hash__(self):
        return hash((self.key, id(self.fn)))

    def __eq__(self, other):
        return isinstance(other, History) and self.key == other.key and self.fn is other.fn


@lru_cache(maxsize=4096)
def _skel_at(hist, t):
    return hist.fn(t)


_FORMS = OrderedDict()
FORMS_MAX = 160  # окно истории (≈16 узлов) × несколько фигур — с запасом


def cached_form(key, build):
    """Кэш спокойных форм ткани по ключу (план, фигура, время) — между соседними кадрами в процессе.
    Старые записи вытесняются: нужны только узлы окна истории."""
    v = _FORMS.get(key)
    if v is None:
        v = _FORMS[key] = build()
        while len(_FORMS) > FORMS_MAX:
            _FORMS.popitem(last=False)
    else:
        _FORMS.move_to_end(key)
    return v


# ------------------------------------------------------------------ складки по выкройке
def waves(u, s, count, phase=0.0, skew=0.0):
    """Волна по кругу выкройки: sin(2π·count·u + phase + skew·s) — гребни привязаны к ткани."""
    return np.sin(2 * pi * count * np.asarray(u)[None, :] + phase + skew * np.asarray(s)[:, None])


def flute_amp(strain, wavelength):
    """Высота волны, в которую уходит лишняя ткань: синусоида длины λ и высоты A длиннее прямой
    примерно в 1 + (πA/λ)² раз."""
    f = 1.0 / np.maximum(1.0 - strain, 0.05) - 1.0
    return wavelength / pi * np.sqrt(np.maximum(f, 0.0))


def to_sections(P):
    """Сетка (S, K, 3) → цепочка свободных сечений для рисунка."""
    return [FreeSection(p) for p in np.asarray(P, float)]


def sheet_ring(F, thick=0.35, normal=None):
    """Лист (S, Kp, 3) → замкнутые тонкие кольца (S, 2·Kp, 3): лицо и изнанка на толщину thick."""
    F = np.asarray(F, float)
    S, Kp, _ = F.shape
    ta = np.zeros_like(F)
    ta[:, 1:-1] = F[:, 2:] - F[:, :-2]
    ta[:, 0] = F[:, 1] - F[:, 0]
    ta[:, -1] = F[:, -1] - F[:, -2]
    tl = np.zeros_like(F)
    tl[1:-1] = F[2:] - F[:-2]
    tl[0] = F[1] - F[0]
    tl[-1] = F[-1] - F[-2]
    n = np.cross(tl, ta)
    if normal is not None:
        sgn = np.sign(np.einsum("skx,x->sk", n, normal))
        sgn[sgn == 0] = 1
        n = n * sgn[..., None]
    n = unit_rows(n)
    # кромка чуть скруглена: у краёв толщина меньше
    k = np.ones(Kp)
    k[0] = k[-1] = 0.35
    off = n * (thick * 0.5 * k)[None, :, None]
    front = F + off
    back = (F - off)[:, ::-1]
    return np.concatenate([front, back], axis=1)


@dataclass
class Fold:
    """Линии-акценты складок: 3D-ломаные на поверхности и сила 0…1 (рисует cloth.Folds)."""

    lines: list = field(default_factory=list)


def grid_line(P, k, i0=0, i1=None, lift=0.15):
    """Линия «нити» k (может быть дробной) по сетке P от ряда i0 до i1, чуть над поверхностью."""
    P = np.asarray(P, float)
    Kp = P.shape[1]
    i1 = len(P) if i1 is None else i1
    f = k % Kp
    a = int(np.floor(f))
    w = f - a
    L = P[i0:i1, a] * (1 - w) + P[i0:i1, (a + 1) % Kp] * w
    if lift:
        C = P[i0:i1].mean(axis=1)
        L = L + unit_rows(L - C) * lift
    return L


def ring_path(P, i, k0, k1, lift=0.15, n=12):
    """Дуга по кольцу i сетки от нити k0 до k1 (по кругу вперёд)."""
    P = np.asarray(P, float)
    Kp = P.shape[1]
    ks = np.linspace(k0, k1 if k1 >= k0 else k1 + Kp, n) % Kp
    a = np.floor(ks).astype(int)
    w = (ks - a)[:, None]
    L = P[i, a] * (1 - w) + P[i, (a + 1) % Kp] * w
    if lift:
        L = L + unit_rows(L - P[i].mean(axis=0)) * lift
    return L
