"""Объём как у рисовальщика: цепочки эллиптических сечений («сосиски» конструктивного рисунка).

Каждая часть тела, кисти, одежды или предмета — Surface: одна или несколько цепочек сечений
(эллипс в 3D: центр и две полуоси). Соседние сечения цепочки дают «звено» (chunk) — усечённый
эллиптический конус; на экране это выпуклая оболочка двух спроецированных эллипсов. Силуэт
поверхности — объединение её звеньев, поэтому рука на сгибе остаётся одним контуром без шва
у локтя, а кисть в перспективе сокращается сама.

Все размеры — сантиметры мира; на экран переводит Camera.
"""

from dataclasses import dataclass, field
from math import pi

import numpy as np

from .geom import ortho_part, unit, v3

N_SAMPLES = 28
_A = np.linspace(0, 2 * pi, N_SAMPLES, endpoint=False)
COS, SIN = np.cos(_A), np.sin(_A)


@dataclass
class Section:
    """Эллипс сечения: центр c, полуоси-векторы u (ширина) и v (толщина), перпендикулярные оси."""

    c: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def points(self, ang=None):
        if ang is None:
            return self.c + np.outer(COS, self.u) + np.outer(SIN, self.v)
        return self.c + np.outer(np.cos(ang), self.u) + np.outer(np.sin(ang), self.v)

    def at(self, ang):
        """Точка на эллипсе: угол от оси u к оси v (радианы)."""
        return self.c + self.u * np.cos(ang) + self.v * np.sin(ang)

    def normal_plane(self, ang):
        # Нормаль эллипса x=r1·cos, y=r2·sin пропорциональна (cos/r1, sin/r2).
        r1 = max(float(np.linalg.norm(self.u)), 1e-9)
        r2 = max(float(np.linalg.norm(self.v)), 1e-9)
        n = np.multiply.outer(np.cos(ang) / r1, self.u / r1) + np.multiply.outer(np.sin(ang) / r2, self.v / r2)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    @property
    def axis(self):
        return unit(np.cross(self.u, self.v), fallback=(0, 0, 1))

    @property
    def r(self):
        return float(np.sqrt(np.linalg.norm(self.u) * np.linalg.norm(self.v)))

    def scaled(self, k1, k2=None, add1=0.0, add2=0.0):
        k2 = k1 if k2 is None else k2
        r1, r2 = np.linalg.norm(self.u), np.linalg.norm(self.v)
        return Section(
            self.c.copy(),
            unit(self.u, (1, 0, 0)) * (r1 * k1 + add1),
            unit(self.v, (0, 1, 0)) * (r2 * k2 + add2),
        )

    def moved(self, d):
        return Section(self.c + d, self.u.copy(), self.v.copy())


class FreeSection(Section):
    """Сечение произвольной формы: явные точки pts (K, 3) по кругу (ткань — складки, подол,
    вмятины от тела). c, u, v — вписанный эллипс (центр и главные оси) для мест, где нужен
    размер и направление сечения; рисуется форма по самим точкам.

    Все сечения одной цепочки должны иметь одинаковое K и общее начало отсчёта (точка 0 — на
    одной «нити» ткани), иначе поверхность между кольцами перекрутится. Нормали такой цепочки
    считаются по сетке (volume.project_chain), а не по формуле эллипса."""

    def __init__(self, pts, c=None, u=None, v=None):
        pts = np.asarray(pts, np.float64)
        self.pts = pts
        if c is None or u is None or v is None:
            c, u, v = _fit_ellipse(pts)
        self.c, self.u, self.v = np.asarray(c, float), np.asarray(u, float), np.asarray(v, float)

    def __repr__(self):
        return f"FreeSection(K={len(self.pts)}, c={np.round(self.c, 2)})"

    def _interp(self, ang):
        K = len(self.pts)
        x = (np.asarray(ang, float) % (2 * pi)) / (2 * pi) * K
        i = np.floor(x).astype(int) % K
        w = (x - np.floor(x))[..., None]
        return self.pts[i] * (1 - w) + self.pts[(i + 1) % K] * w

    def points(self, ang=None):
        if ang is None:
            return self.pts.copy()
        return self._interp(ang)

    def at(self, ang):
        """Точка «нити» ткани под углом ang (доля круга по выкройке, не угол эллипса)."""
        return self._interp(ang)

    def normal_plane(self, ang):
        P = self._interp(np.asarray(ang, float))
        K = len(self.pts)
        d = 2 * pi / K
        tg = self._interp(np.asarray(ang, float) + d) - self._interp(np.asarray(ang, float) - d)
        n = np.cross(tg, self.axis)
        out = P - self.c
        sgn = np.sign(np.sum(n * out, axis=-1, keepdims=True))
        sgn[sgn == 0] = 1
        n = n * sgn
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

    def scaled(self, k1, k2=None, add1=0.0, add2=0.0):
        k2 = k1 if k2 is None else k2
        r1, r2 = max(np.linalg.norm(self.u), 1e-9), max(np.linalg.norm(self.v), 1e-9)
        eu, ev = self.u / r1, self.v / r2
        rel = self.pts - self.c
        a, b = rel @ eu, rel @ ev
        rest = rel - np.outer(a, eu) - np.outer(b, ev)
        f1, f2 = (r1 * k1 + add1) / r1, (r2 * k2 + add2) / r2
        pts = self.c + np.outer(a * f1, eu) + np.outer(b * f2, ev) + rest
        return FreeSection(pts, self.c.copy(), eu * (r1 * k1 + add1), ev * (r2 * k2 + add2))

    def moved(self, d):
        d = np.asarray(d, float)
        return FreeSection(self.pts + d, self.c + d, self.u.copy(), self.v.copy())


def _fit_ellipse(pts, axis=None):
    """Центр и главные полуоси плоского (или почти плоского) кольца точек."""
    c = pts.mean(axis=0)
    X = pts - c
    if axis is None:
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        axis = vt[2]
    axis = unit(axis, fallback=(0, 0, 1))
    Xp = X - np.outer(X @ axis, axis)
    cov = Xp.T @ Xp
    w, V = np.linalg.eigh(cov)
    e1 = V[:, 2]
    e1 = unit(e1 - axis * (e1 @ axis), fallback=np.cross(axis, (1, 0, 0)) if abs(axis[0]) < 0.9 else (0, 1, 0))
    e2 = np.cross(axis, e1)
    r1 = max(float(np.abs(Xp @ e1).max()), 1e-6)
    r2 = max(float(np.abs(Xp @ e2).max()), 1e-6)
    return c, e1 * r1, e2 * r2


def is_free(chain):
    return any(isinstance(s, FreeSection) for s in chain)


def section(c, axis, side, r1, r2=None, off=(0.0, 0.0)):
    """Сечение в точке c, перпендикулярное оси axis. side — направление ширины (будет
    перпендикулярно оси), r1 — полуширина, r2 — полутолщина, off — сдвиг центра (по ширине, по толщине)."""
    axis = unit(axis)
    side = unit(ortho_part(v3(side), axis), fallback=np.cross(axis, (0, 0, 1)) if abs(axis[2]) < 0.9 else (1, 0, 0))
    depth = np.cross(axis, side)
    r2 = r1 if r2 is None else r2
    c = v3(c) + side * off[0] + depth * off[1]
    return Section(c, side * r1, depth * r2)


def loft(a, b, side_a, side_b, profile, axis=None):
    """Сечения вдоль отрезка a→b по профилю [(t, r1, r2, off1, off2), …] (t от 0 до 1).
    Ось ширины плавно поворачивается от side_a к side_b (скручивание предплечья и т. п.)."""
    a, b = v3(a), v3(b)
    ax = unit(b - a) if axis is None else unit(axis)
    out = []
    for row in profile:
        t, r1, r2 = row[:3]
        o1 = row[3] if len(row) > 3 else 0.0
        o2 = row[4] if len(row) > 4 else 0.0
        side = unit(ortho_part(v3(side_a) * (1 - t) + v3(side_b) * t, ax), fallback=side_a)
        out.append(section(a + (b - a) * t, ax, side, r1, r2, (o1, o2)))
    return out


def sweep(points, sides, radii, ups=None):
    """Сечения вдоль ломаной points; sides — направления ширины; radii — (r1, r2) для каждой точки.
    ups — направление толщины (иначе ось × ширина)."""
    P = np.asarray(points, float)
    out = []
    n = len(P)
    for i in range(n):
        a = P[max(0, i - 1)]
        b = P[min(n - 1, i + 1)]
        ax = unit(b - a, fallback=(0, 0, 1))
        r1, r2 = radii[i]
        out.append(section(P[i], ax, sides[i], r1, r2))
    return out


@dataclass
class Surface:
    """Часть фигуры или предмета для рисования.

    chains — список цепочек сечений; mat — материал (look.Mat); group — имя фигуры;
    joins — имена поверхностей, с которыми контур сливается без линии (кисть ↔ голое предплечье);
    self_occlude — звенья одной цепочки могут закрывать друг друга (палец, свёрнутый в кулак);
    bias — сдвиг по глубине в см (+ дальше); decor — функции деталей (складки, ногти, швы):
    decor(painter, proj) рисует поверх заливки внутри видимой области.
    open_end — у последнего сечения дырка (манжета, штанина): изнутри видна подкладка.
    """

    name: str
    chains: list
    mat: object = None
    group: str = ""
    joins: tuple = ()
    self_occlude: bool = False
    bias: float = 0.0
    decor: list = field(default_factory=list)
    open_end: bool = False
    lining: str = None
    line_w: float = 1.0
    streak: bool = True  # блик-полоса вдоль вытянутых цепочек (палец, рука); у ладони, торса — нет
    over: dict = field(default_factory=dict)  # имя/группа (префикс) → запас, см: эта поверхность лежит поверх той
    shade_blur: float = 0.0  # см: свет и тень по сглаженной форме (стёжка, мех) — без ряби тени на каждом бугорке
    tags: dict = field(default_factory=dict)

    def over_margin(self, other):
        """Насколько (см) эта поверхность считается ближе другой при равной глубине: волосы поверх
        головы, рукав поверх руки. Тонкий слой не спорит с тем, на чём лежит. Решает самый точный
        ключ (длиннейший префикс имени или группы): «поверх всей фигуры, кроме пальто» — это два
        ключа, общий и частный."""
        best, best_len = 0.0, -1
        for key, m in self.over.items():
            if other.name.startswith(key) or (other.group and other.group.startswith(key)):
                if len(key) > best_len or (len(key) == best_len and m > best):
                    best, best_len = m, len(key)
        return best

    def sections(self):
        for ch in self.chains:
            yield from ch


@dataclass
class ChainProj:
    """Проекция одной цепочки: точки (S, N, 2), глубины (S, N), нормали (S, N, 3), центры."""

    uv: np.ndarray
    depth: np.ndarray
    n3: np.ndarray
    p3: np.ndarray
    c2: np.ndarray
    cd: np.ndarray
    k: np.ndarray
    facing: np.ndarray  # (S, N) bool — нормаль к камере


def _cr(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def align(chain):
    """Знаки осей сечений по порядку цепочки. Эллипс симметричен, поэтому ось может прыгнуть на
    противоположную; тогда точки одного угла у соседних сечений лежат по разные стороны, и
    поверхность между ними перекручивается (глубина неверна, сквозь рукав видно руку)."""
    if not chain:
        return []
    out = [chain[0]]
    for s in chain[1:]:
        if isinstance(s, FreeSection) or isinstance(out[-1], FreeSection):
            out.append(s)  # у свободного сечения форма задана точками: оси не переворачиваем
            continue
        u, w = s.u, s.v
        if np.dot(u, out[-1].u) < 0:
            u = -u
        if np.dot(w, out[-1].v) < 0:
            w = -w
        out.append(s if (u is s.u and w is s.v) else Section(s.c, u, w))
    return out


def densify(chain, per=3):
    """Цепочка с промежуточными сечениями (сплайн Катмулла–Рома по центрам и осям эллипсов):
    терминатор и блики идут плавной кривой, а не ломаной по редким сечениям."""
    chain = align(list(chain))
    n = len(chain)
    if n < 2 or per < 2:
        return chain
    if is_free(chain):
        return _densify_free(chain, per)
    us, vs = [s.u for s in chain], [s.v for s in chain]
    cs = [s.c for s in chain]
    out = []
    for i in range(n - 1):
        a, b, c, d = max(0, i - 1), i, i + 1, min(n - 1, i + 2)
        out.append(chain[i])
        for j in range(1, per):
            t = j / per
            out.append(Section(_cr(cs[a], cs[b], cs[c], cs[d], t), _cr(us[a], us[b], us[c], us[d], t),
                               _cr(vs[a], vs[b], vs[c], vs[d], t)))
    out.append(chain[-1])
    return out


def _densify_free(chain, per):
    Ps = [s.points() for s in chain]
    n = len(chain)
    out = []
    for i in range(n - 1):
        a, b, c, d = max(0, i - 1), i, i + 1, min(n - 1, i + 2)
        out.append(chain[i])
        for j in range(1, per):
            out.append(FreeSection(_cr(Ps[a], Ps[b], Ps[c], Ps[d], j / per)))
    out.append(chain[-1])
    return out


def mesh_normals(P):
    """Нормали сетки (S, N, 3) замкнутых колец: поперёк — по соседям на кольце, вдоль — по соседним
    кольцам; наружу — по направлению обхода каждого кольца (вогнутая складка не переворачивает)."""
    S, N, _ = P.shape
    ta = np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)
    if S > 1:
        tl = np.empty_like(P)
        tl[1:-1] = P[2:] - P[:-2]
        tl[0] = P[1] - P[0]
        tl[-1] = P[-1] - P[-2]
    else:
        tl = np.zeros_like(P)
    C = P.mean(axis=1, keepdims=True)
    if S > 1:
        ax = np.empty((S, 3))
        ax[1:-1] = C[2:, 0] - C[:-2, 0]
        ax[0] = C[1, 0] - C[0, 0]
        ax[-1] = C[-1, 0] - C[-2, 0]
    else:
        ax = np.tile([0.0, 0.0, 1.0], (S, 1))
    axn = ax / np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-9)
    # Вдоль: если соседние кольца слиплись (кончик купола), берём ось цепочки.
    tln = np.linalg.norm(tl, axis=2, keepdims=True)
    tl = np.where(tln > 1e-6, tl, axn[:, None, :])
    n = np.cross(ta, tl)
    rel = P - C
    wind = np.einsum("sk,sk->s", np.cross(rel, np.roll(rel, -1, axis=1)).sum(axis=1), axn)
    n = n * np.where(wind < 0, -1.0, 1.0)[:, None, None]
    # Совсем вырожденные точки — радиально от центра кольца.
    nn = np.linalg.norm(n, axis=2, keepdims=True)
    rad = rel / np.maximum(np.linalg.norm(rel, axis=2, keepdims=True), 1e-9)
    n = np.where(nn > 1e-9, n / np.maximum(nn, 1e-12), rad)
    return n


A_FINE = np.linspace(0, 2 * pi, 96, endpoint=False)  # для тени: терминатор без ступенек


def project_chain(chain, cam, ang=None):
    A = _A if ang is None else ang
    P = np.stack([s.points(None if ang is None else A) for s in chain])  # (S, N, 3)
    S = len(chain)
    uv, d, k = cam.project(P)
    C = np.stack([s.c for s in chain])
    c2, cd, ck = cam.project(C)
    if is_free(chain):
        n3 = mesh_normals(P)
    else:
        # Нормали с учётом сужения: конус наклоняет нормаль к оси.
        n_list = []
        for i, s in enumerate(chain):
            n = s.normal_plane(A)
            a = chain[max(0, i - 1)]
            b = chain[min(S - 1, i + 1)]
            ax = b.c - a.c
            L = np.linalg.norm(ax)
            if L > 1e-6:
                ax = ax / L
                dr = (b.r - a.r) / L
                n = n - ax * dr
                n = n / np.linalg.norm(n, axis=-1, keepdims=True)
            n_list.append(n)
        n3 = np.stack(n_list)
    view = cam.view_dir(P)
    facing = np.einsum("snk,snk->sn", n3, view) < 0
    return ChainProj(uv, d, n3, P, c2, cd, ck, facing)
