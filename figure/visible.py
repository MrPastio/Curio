"""Что кого закрывает: видимые области поверхностей без z-буфера, векторно (shapely).

Звено (chunk) — выпуклая оболочка двух соседних сечений на экране. Глубину звена в точке экрана
считаем как у эллиптического цилиндра: глубина оси минус «выпуклость» к камере, которая
спадает к краю силуэта (q — расстояние от оси в долях полуширины, глубина = d − e·√(1−q²)).
Поэтому рука, висящая у бока, у кромки торса оказывается впереди него, а не обрезается.

Для каждой пары перекрывающихся звеньев разных поверхностей сравниваем глубины в точках
перекрытия; дальнее теряет эту область. Видимая область поверхности — объединение её звеньев
минус всё, что её закрыло. Края областей — это силуэты, поэтому они гладкие и не «кипят».
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

from .raster import chain_mesh, fill_nearest, grid_over, rasterize
from .volume import align, project_chain


@dataclass
class Chunk:
    surf: int
    chain: int
    i: int
    poly: object
    c0: np.ndarray
    c1: np.ndarray
    d0: float
    d1: float
    e0: float
    e1: float
    w0: float
    w1: float

    def depth_at(self, pt):
        return float(self.depth_many(np.asarray(pt, float)[None])[0])

    def depth_many(self, P):
        """Глубина звена в точках экрана P (n, 2)."""
        P = np.asarray(P, float)
        ax = self.c1 - self.c0
        L2 = float(ax @ ax)
        if L2 > 1e-6:
            t = np.clip((P - self.c0) @ ax / L2, 0, 1)
        else:
            t = np.full(len(P), 0.5)
        c = self.c0 + t[:, None] * ax
        w = np.maximum(1e-3, self.w0 + (self.w1 - self.w0) * t)
        q = np.minimum(1.0, np.linalg.norm(P - c, axis=1) / w)
        d = self.d0 + (self.d1 - self.d0) * t
        e = self.e0 + (self.e1 - self.e0) * t
        return d - e * np.sqrt(np.maximum(0.0, 1 - q * q))


@dataclass
class Proj:
    """Спроецированная поверхность: цепочки, звенья, полные и видимые области."""

    surf: object
    chains: list
    chunks: list = field(default_factory=list)
    full: object = None
    vis: object = None
    occluders: dict = field(default_factory=dict)  # индекс поверхности → область, которую она закрыла
    self_lines: list = field(default_factory=list)
    chain_hidden: dict = field(default_factory=dict)  # цепочка → где её закрыла другая цепочка той же поверхности
    meshes: list = field(default_factory=list)  # растровые сетки цепочек (raster.Mesh)
    hole: object = None
    depth: float = 0.0
    hollow: list = None  # вогнутость в вершинах сеток (кожа)
    used: list = None  # какие вершины кожи попали в сетки


GRID = 0.01  # px: итоговые области снапаются на сетку — GEOS не спотыкается о почти вырожденные кольца


def clean(g):
    """Площадная геометрия на сетке GRID: валидная, без линий и точек. Наложения (особенно со
    снапом) на почти совпадающих рёбрах вырождаются в линии — дальше такие куски ломают GEOS
    («mixed-dimension»), поэтому оставляем только полигоны."""
    if g is None or g.is_empty:
        return g
    if not g.is_valid:
        g = shapely.make_valid(g)
    g = shapely.set_precision(g, GRID)
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = [x for x in shapely.get_parts(g) if x.geom_type in ("Polygon", "MultiPolygon") and not x.is_empty]
    return unary_union(parts) if parts else Polygon()


def _hull(pts):
    h = cv2.convexHull(np.asarray(pts, np.float32)).reshape(-1, 2)
    if len(h) < 3:
        return None
    return Polygon(h.astype(float))


def _half_width(uv, c2, ax2):
    """Полуширина сечения на экране поперёк оси звена (или радиус, если ось вырождена)."""
    rel = uv - c2
    L = np.linalg.norm(ax2)
    if L < 1e-6:
        return float(np.max(np.linalg.norm(rel, axis=1)))
    nrm = np.array([-ax2[1], ax2[0]]) / L
    return float(np.max(np.abs(rel @ nrm)))


def _end_hole(s, chains, cam):
    """Открытый конец цепочки, видимый изнутри: срез смотрит на камеру → дыра (подкладку рисует
    отдельная поверхность-диск, её создаёт одежда)."""
    if not (s.open_end and chains and len(s.chains[-1]) > 1):
        return None
    sec = s.chains[-1]
    out = sec[-1].c - sec[-2].c
    look = cam.view_dir(sec[-1].c[None])[0]
    n = np.linalg.norm(out)
    if n < 1e-6 or np.dot(out / n, look) > -0.08:
        return None
    h = _hull(chains[-1].uv[-1])
    return None if h is None else h.buffer(-0.4)


def _project_sheet(s, cam):
    """Кожа — готовая сетка: область на экране берётся с её растра, а не из оболочек сечений."""
    from . import skin

    pr = Proj(s, [], full=Polygon())
    got = None if s.mesh.empty else skin.project(s.mesh, cam, s.bias)
    if got is not None:
        mesh, used = got
        pr.meshes, pr.hollow, pr.used = [mesh], [s.mesh.hollow[used]], [used]
        pr.full = skin.region(mesh, cam)
        pr.depth = float(np.mean(mesh.d[mesh.tri]))
    return pr


def project(surfaces, cam):
    out = []
    for si, s in enumerate(surfaces):
        if s.mesh is not None:
            out.append(_project_sheet(s, cam))
            continue
        chains = [project_chain(align(ch), cam) for ch in s.chains]
        pr = Proj(s, chains)
        pr.meshes = [chain_mesh(cp, s.bias) for cp in chains]
        pr.hole = _end_hole(s, chains, cam)
        polys = []
        for ci, cp in enumerate(chains):
            S = len(cp.uv)
            ext = cp.cd - cp.depth.min(axis=1)  # насколько сечение выпирает к камере
            for i in range(S - 1):
                pts = np.vstack([cp.uv[i], cp.uv[i + 1]])
                poly = _hull(pts)
                if poly is None or poly.area < 0.05:
                    continue
                if pr.hole is not None and ci == len(chains) - 1 and i >= S - 3:
                    poly = poly.difference(pr.hole)
                    if poly.is_empty or poly.area < 0.05:
                        continue
                ax2 = cp.c2[i + 1] - cp.c2[i]
                ch = Chunk(
                    si, ci, i, poly, cp.c2[i].copy(), cp.c2[i + 1].copy(),
                    float(cp.cd[i]) + s.bias, float(cp.cd[i + 1]) + s.bias,
                    float(ext[i]), float(ext[i + 1]),
                    _half_width(cp.uv[i], cp.c2[i], ax2), _half_width(cp.uv[i + 1], cp.c2[i + 1], ax2),
                )
                pr.chunks.append(ch)
                polys.append(poly)
            if S == 1:
                poly = _hull(cp.uv[0])
                if poly is not None:
                    polys.append(poly)
        pr.full = clean(unary_union(polys)) if polys else Polygon()
        pr.depth = float(np.mean([c.cd.mean() for c in chains])) if chains else 0.0
        out.append(pr)
    return out


UP = 4  # во сколько раз уточняется поле перед контуром
FINE = 260  # узлов по большей стороне перекрытия: грубее — у ушей и волос просвечивает фон


def _smooth_ring(xy, n=2 * UP + 1):
    """Скользящее среднее по кольцу: контур маски без ступенек."""
    if len(xy) < n + 2:
        return xy
    k = np.ones(n) / n
    pad = n // 2
    ext = np.vstack([xy[-pad:], xy, xy[:pad]])
    return np.c_[np.convolve(ext[:, 0], k, "valid"), np.convolve(ext[:, 1], k, "valid")]


def _level_polys(f, x0, y0, s):
    """Области f > 0 по сетке значений (шаг s от x0, y0): поле билинейно уточняется в UP раз,
    контур сглаживается — граница видимости идёт кривой, без ступенек сетки."""
    up = 2 if f.size > 40_000 else UP  # на густой сетке хватает меньшего уточнения
    fu = cv2.resize(f.astype(np.float32), (f.shape[1] * up, f.shape[0] * up), interpolation=cv2.INTER_LINEAR)
    st = s / up
    ox = x0 + s * (0.5 / up - 0.5)
    oy = y0 + s * (0.5 / up - 0.5)
    m = np.ascontiguousarray((fu > 0).astype(np.uint8)) * 255
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return Polygon()
    hier = hier[0]

    def ring(c):
        c = c.reshape(-1, 2).astype(float)
        return _smooth_ring(np.c_[ox + c[:, 0] * st, oy + c[:, 1] * st], 2 * up + 1)

    out = []
    for i, c in enumerate(cnts):
        if hier[i][3] != -1:
            continue
        shell = ring(c)
        holes = []
        j = hier[i][2]
        while j != -1:
            h = ring(cnts[j])
            if len(h) >= 3:
                holes.append(h)
            j = hier[j][0]
        if len(shell) >= 3:
            out.append(Polygon(shell, holes).buffer(0))
    if not out:
        return Polygon()
    return unary_union(out).buffer(st * 0.5, join_style=1).simplify(st * 0.3)


def _field(Am, Bm, grid, shift=0.0):
    """Разность глубин ближних слоёв групп A и B в узлах сетки; 0 там, где одной из них нет."""
    da, _ = rasterize(Am, grid)
    db, _ = rasterize(Bm, grid)
    ok = np.isfinite(da) & np.isfinite(db)
    f = np.zeros(da.shape)
    f[ok] = da[ok] - db[ok] - shift
    return f, ok


def _split(Am, Bm, inter, eps, shift=0.0):
    """Какую часть пересечения теряет группа A (закрыта B) и какую B. В каждом узле сетки
    сравниваются ближние слои обеих групп (растр треугольников, см. raster.py); если всюду один
    знак — область целиком, иначе граница по линии равной глубины."""
    minx, miny, maxx, maxy = inter.bounds
    size = max(maxx - minx, maxy - miny, 1e-3)
    s = max(0.75, size / FINE)
    grid = grid_over(inter.bounds, s)
    f, ok = _field(Am, Bm, grid, shift)
    x0, y0, _, nx, ny = grid
    gx, gy = np.meshgrid(x0 + np.arange(nx) * s, y0 + np.arange(ny) * s)
    near = shapely.contains_xy(inter.buffer(s * 1.5), gx.ravel(), gy.ravel()).reshape(ny, nx)
    fi = f[near & ok]
    if fi.size == 0 or np.abs(fi).max() <= eps:
        return None, None
    if (fi > 0).all():
        return inter, None
    if (fi < 0).all():
        return None, inter
    f = fill_nearest(f, ok)
    lostA = clean(_level_polys(f, x0, y0, s)).intersection(clean(inter))
    lostB = clean(inter).difference(lostA)
    return (None if lostA.is_empty else lostA), (None if lostB.is_empty else lostB)


def solve(projs, eps=0.15):
    """Заполнить vis у каждой проекции. eps — допуск по глубине (см).

    Решение принимается между поверхностями (и между цепочками одной поверхности для тени),
    а не между отдельными звеньями: в каждой точке сравниваются ближайшие слои, поэтому
    соседние звенья одной формы не спорят друг с другом и граница не идёт ступеньками.
    """
    for p in projs:
        p.occluders, p.chain_hidden, p.self_lines = {}, {}, []
    alive = [i for i, p in enumerate(projs) if p.full is not None and not p.full.is_empty]
    tree = shapely.STRtree([projs[i].full for i in alive])
    hits = tree.query([projs[i].full for i in alive], predicate="intersects")
    lost = {i: [] for i in range(len(projs))}
    for a, b in zip(*hits):
        if a >= b:
            continue
        ia, ib = alive[a], alive[b]
        A, B = projs[ia], projs[ib]
        inter = clean(A.full.intersection(B.full))
        if inter is None or inter.is_empty or inter.area < 0.3:
            continue
        # A поверх B на margin см: A теряет, только если дальше больше чем на запас.
        shift = A.surf.over_margin(B.surf) - B.surf.over_margin(A.surf)
        # Сросшиеся формы (шея↔голова, палец↔ладонь): у стыка глубины почти равны — там ничья,
        # и решает порядок рисования, а не шум модели глубины.
        e = eps
        for other, _, rad in A.surf.joins:
            if other == B.surf.name:
                e = max(e, 0.3 * rad)
        for other, _, rad in B.surf.joins:
            if other == A.surf.name:
                e = max(e, 0.3 * rad)
        lA, lB = _split(A.meshes, B.meshes, inter, e, shift)
        if lA is not None:
            lost[ia].append(lA)
            A.occluders[ib] = lA
        if lB is not None:
            lost[ib].append(lB)
            B.occluders[ia] = lB
    # Цепочки одной поверхности: заливка одна, но тень и блик закрытой цепочки рисовать нельзя.
    for p in projs:
        if len(p.chains) < 2:
            continue
        groups = {}
        for c in p.chunks:
            groups.setdefault(c.chain, []).append(c)
        keys = sorted(groups)
        hulls = {k: unary_union([c.poly for c in groups[k]]) for k in keys}
        mesh_of = {k: [p.meshes[k]] for k in keys}
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                ka, kb = keys[x], keys[y]
                if not hulls[ka].intersects(hulls[kb]):
                    continue
                inter = clean(hulls[ka].intersection(hulls[kb]))
                if inter is None or inter.is_empty or inter.area < 0.3:
                    continue
                lA, lB = _split(mesh_of[ka], mesh_of[kb], inter, eps)
                if lA is not None:
                    p.chain_hidden.setdefault(ka, []).append(lA)
                if lB is not None:
                    p.chain_hidden.setdefault(kb, []).append(lB)
    for i, p in enumerate(projs):
        v = p.full
        if lost[i] and v is not None and not v.is_empty:
            v = v.difference(unary_union(lost[i]))
        p.vis = clean(v) if v is not None else Polygon()
        p.chain_hidden = {k: clean(unary_union(g)) for k, g in p.chain_hidden.items()}
    return projs
