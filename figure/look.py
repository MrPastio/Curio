"""Рисунок фигуры в рисованной манере: кисть Cairo, градиент формы,
собственная тень по терминатору, рефлекс, контровой свет, линия тушью с нажимом, тень от
перекрытия. Всё считается из объёма, поэтому свет поворачивается вместе с формой.

Материал Mat — пять цветов от света к тени (свет, полутон, тень, глубокая
тень, линия) и цвета рефлекса/контрового. Свет Light — направления в мире (на источник).
"""

from dataclasses import dataclass

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .. import _native
from ..brush import _paint, grad
from .geom import unit, v3
from .skinlight import Derm


@dataclass(frozen=True)
class Mat:
    lit: str
    mid: str
    shade: str
    deep: str
    line: str
    bounce: str = None
    sheen: str = None
    shadow_a: float = 0.66
    deep_a: float = 0.42
    wrap: float = 0.08  # сдвиг терминатора к тени (+) или к свету (−)
    gloss: float = 0.22
    edge: float = 0.75  # яркость светлой кромки со стороны ключевого света
    line_a: float = 0.92
    line_k: float = 1.0
    name: str = ""
    soft: float = 0.0  # > 0 — тон по форме (skin.tone): полуширина терминатора; 0 — плоские пятна тени
    glow: str = None  # цвет кромки тени: свет сквозь кожу
    derm: object = None  # skinlight.Derm: из чего сделана кожа — тогда цвет живёт (кровь, загар, холод)


@dataclass
class Light:
    """key — направление на ключевой свет (мир), rim — на контровой (обычно сзади)."""

    key: tuple = (-0.55, 0.45, 0.7)
    key_col: str = "ffd7a0"
    rim: tuple = None
    rim_col: str = "cfe6ff"
    rim_a: float = 0.85
    ao: str = "1a0f1e"
    ao_a: float = 0.5

    def k(self):
        return unit(v3(self.key))

    def r(self):
        return None if self.rim is None else unit(v3(self.rim))


# Готовые материалы. Тёплый интерьер у огня и лунная ночь.
SKIN_WARM = Mat("ffd9b4", "eeab80", "c07460", "74333a", "3b1721", bounce="cf8468", sheen="fff0d6", wrap=0.12, name="skin", soft=0.13, glow="c85a40", derm=Derm())
SKIN_NIGHT = Mat("efe0dc", "c9a7b4", "8a6c8e", "45365c", "1d1830", bounce="8ea4cf", sheen="fff4ea", wrap=0.12, name="skin", soft=0.13, glow="a0587a", derm=Derm(melanin=0.022))
SKIN_OLD = Mat("f6caa6", "dd9a74", "a55c4a", "5d2a33", "36161f", bounce="bd7a62", sheen="ffe9cf", wrap=0.12, name="skin", soft=0.13, glow="b8503c", derm=Derm(melanin=0.034, tan=0.45, freckles=0.35, moles=16, veins=0.8, oil=0.3))


def rings(geom):
    """Кольца многоугольников геометрии shapely одним массивом: точки (n, 2) и начало каждого
    кольца. Линии и точки внутри коллекций пропускаются."""
    if geom is None or geom.is_empty:
        return None, None
    parts = shapely.get_parts(geom)
    while True:  # вложенные коллекции
        nested = shapely.get_type_id(parts) >= 4  # Multi* и коллекции
        if not nested.any():
            break
        parts = np.concatenate([parts[~nested], shapely.get_parts(parts[nested])])
    parts = parts[shapely.get_type_id(parts) == 3]
    if len(parts) == 0:
        return None, None
    rs = shapely.get_rings(parts)
    xy, idx = shapely.get_coordinates(rs, return_index=True)
    if len(xy) == 0:
        return None, None
    starts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1]])
    return xy, starts.tolist()


def fill(leaf, geom, col, a=1.0):
    xy, starts = rings(geom)
    if xy is None:
        return
    leaf._n.fill_rings(xy, starts, _paint(col), a, True)


class clip:
    def __init__(self, leaf, geom):
        self.leaf, self.geom = leaf, geom

    def __enter__(self):
        xy, starts = rings(self.geom)
        if xy is None:  # пустая область: всё отсечено
            xy, starts = np.zeros((0, 2)), []
        self.leaf._n.clip_rings(xy, starts)

    def __exit__(self, *a):
        self.leaf._n.pop()


def polys(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]


def brush_line(leaf, pts, col, w, a=1.0, prof=None, closed=False, tin=0.12, tout=0.18):
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return
    leaf._n.stroke(pts, w, _paint(col), a, tin, tout, 0.25, prof, closed, False)


def runs(mask):
    """Индексы непрерывных участков True в замкнутом кольце."""
    n = len(mask)
    if mask.all():
        return [np.arange(n)]
    if not mask.any():
        return []
    start = int(np.argmin(mask))  # первый False
    order = (np.arange(n) + start) % n
    out, cur = [], []
    for i in order:
        if mask[i]:
            cur.append(i)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return out


def ring_normals(xy):
    """Внешние нормали замкнутого кольца, ориентированного против часовой (алгебраически)."""
    d = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], axis=1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def silhouette(p, step=2.5):
    """Видимые участки силуэта: список (точки, нормали)."""
    out = []
    if p.full is None or p.full.is_empty or p.vis is None or p.vis.is_empty:
        return out
    near = p.vis.buffer(1.2)
    for poly in polys(p.full):
        poly = orient(poly, 1.0)
        # orient: внешнее кольцо против часовой, дыры по часовой — ring_normals у обоих даёт
        # нормаль из материала наружу (у дыры — в дыру), переворачивать не нужно.
        for ring in [poly.exterior, *poly.interiors]:
            ls = LineString(ring.coords)
            L = ls.length
            if L < 3:
                continue
            m = max(8, int(L / step))
            xy = shapely.get_coordinates(shapely.line_interpolate_point(ls, np.linspace(0, 1, m, endpoint=False), normalized=True))
            nrm = ring_normals(xy)
            ok = shapely.contains_xy(near, xy[:, 0], xy[:, 1])
            for r in runs(ok):
                if len(r) >= 2:
                    closed = len(r) == len(xy)
                    out.append((xy[r], nrm[r], closed))
    return out


def screen_light(cam, p, light):
    c3 = np.mean([s.c for s in p.surf.sections()], axis=0)
    return cam.screen_dir(c3, light.k()), c3


def group_frames(projs, cam, light):
    """Рамка градиента на группу поверхностей (кисть целиком, рукав, юбка): один градиент на
    группу, чтобы на стыке ладони и пальца не было скачка тона. Без группы — своя рамка."""
    out = {}
    by = {}
    for p in projs:
        if p.vis is None or p.vis.is_empty:
            continue
        by.setdefault(p.surf.group or p.surf.name, []).append(p)
    for g, ps in by.items():
        b = np.array([q.full.bounds for q in ps])
        minx, miny = b[:, 0].min(), b[:, 1].min()
        maxx, maxy = b[:, 2].max(), b[:, 3].max()
        c3 = np.mean([s.c for q in ps for s in q.surf.sections()], axis=0)
        l2 = cam.screen_dir(c3, light.k())
        out[g] = ((minx + maxx) / 2, (miny + maxy) / 2, max(maxx - minx, maxy - miny) / 2 + 1, l2)
    return out


def paint_surface(leaf, p, cam, light, all_projs=None, cover=None, frames=None, front=None):
    s, m = p.surf, p.surf.mat
    if m is None or p.vis is None or p.vis.is_empty:
        return
    L3 = light.k()
    l2, c3 = screen_light(cam, p, light)
    k = float(cam.project(c3)[2])
    region = p.vis
    fr = (frames or {}).get(s.group or s.name)
    if fr is None:
        minx, miny, maxx, maxy = region.bounds
        fr = ((minx + maxx) / 2, (miny + maxy) / 2, max(maxx - minx, maxy - miny) / 2 + 1, l2)
    cx, cy, ext, gl = fr
    if front is not None and m.soft > 0:
        from . import skin
        from .visible import GRID, clean

        # Чуть шире видимой области, но не дальше своего силуэта: между соседями не остаётся щелей.
        body = clean(shapely.intersection(clean(region.buffer(1.5)), clean(p.full.buffer(0.45)), grid_size=GRID))
        if body is None or body.is_empty:
            return
        skin.tone(leaf, p, cam, light, front, body)
        if s.decor:
            with clip(leaf, body):
                for dec in s.decor:
                    dec(leaf, p, cam, light)
        return
    # 1. Основа: градиент от света к тени поперёк формы (общий на группу).
    g = grad(cx + gl[0] * ext, cy + gl[1] * ext, cx - gl[0] * ext, cy - gl[1] * ext, m.lit, m.mid, m.mid, m.shade)
    fill(leaf, region.buffer(0.45), g)
    with clip(leaf, region.buffer(0.45)):
        _shading(leaf, p, cam, light, L3, l2, k)
        for dec in s.decor:
            dec(leaf, p, cam, light)
        if all_projs is not None:
            _occlusion_shadow(leaf, p, all_projs, light, l2, k)


def paint_lines(leaf, p, cam, light, all_projs=None, cover=None, front=None):
    """Контур поверхности. Рисуется после всех заливок: соседняя форма не съедает половину линии."""
    if p.surf.mat is None or p.vis is None or p.vis.is_empty:
        return
    l2, c3 = screen_light(cam, p, light)
    k = float(cam.project(c3)[2])
    if p.surf.mesh is not None:
        from . import skin

        skin.outline(leaf, p, cam, light, front, line_width(p, k))
    else:
        _outline(leaf, p, cam, light, l2, k, cover, all_projs)


def _shading(leaf, p, cam, light, L3, l2, k):

    from .raster import fill_nearest, grid_over, rasterize
    from .visible import _level_polys, clean

    m = p.surf.mat
    streaks = []
    for ci, cp in enumerate(p.chains):
        lam = np.einsum("snk,k->sn", cp.n3, L3)
        S = len(cp.uv)
        line = []
        span = float(np.linalg.norm(np.diff(cp.c2, axis=0), axis=1).sum()) if S > 1 else 0.0
        girth = 2 * float(np.median(np.linalg.norm(cp.uv - cp.c2[:, None], axis=2).max(axis=1)))
        S_line = S if (p.surf.streak and span >= 1.8 * girth) else 0
        for i in range(S_line):
            f = cp.facing[i]
            if not f.any():
                continue
            j = np.argmax(np.where(f, lam[i], -9))
            if lam[i][j] > 0.35:
                line.append((cp.uv[i][j], lam[i][j], np.linalg.norm(cp.uv[i] - cp.c2[i], axis=1).max(), cp.depth[i][j]))
        if len(line) >= 2:
            streaks.append(line)
    # Мягкость края тени — от толщины формы на экране: палец и бедро в одном кадре выглядят одинаково.
    if p.chains:
        rad = float(np.median([np.median(np.linalg.norm(cp.uv - cp.c2[:, None], axis=2).max(axis=1)) for cp in p.chains]))
    else:
        rad = float(np.median([s.r for s in p.surf.sections()])) * k
    soft = float(np.clip(0.18 * rad, 0.8, 30.0))
    # Терминатор — линия уровня освещённости по растру нормалей ближнего слоя поверхности:
    # нормали интерполируются по треугольникам, поэтому граница тени — гладкая кривая, а закрытая
    # цепочка (костяшка за пальцем) своей тени не даёт — в узле виден только ближний слой.
    step = float(np.clip(rad / 7, 0.6, 3.0))
    grid = grid_over(p.vis.bounds, step, pad=2)
    depth, nrm = rasterize(p.meshes, grid, want_normal=True)
    p.gbuf = (grid, depth)  # для деталей поверх (складки, швы): видна ли точка линии
    ok = np.isfinite(depth)
    if ok.any() and p.surf.shade_blur > 0:
        # Нормали усредняются по окну ~shade_blur: терминатор идёт по общей форме вещи,
        # а мелкий рельеф (секции пуховика) остаётся швами и бликами, не пятнами тени.
        k_px = float(cam.scale_at(np.mean([s.c for s in p.surf.sections()], axis=0)))
        sig = p.surf.shade_blur * k_px / step
        if sig > 0.5:
            w = ok.astype(np.float32)
            nb = _native.gaussian_blur((nrm * w[..., None]).astype(np.float32), sig)
            wb = _native.gaussian_blur(w, sig)
            nrm = nb / np.maximum(wb[..., None], 1e-6)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
    if ok.any():
        lam = nrm @ L3
        x0, y0, s_, _, _ = grid
        sh_f = fill_nearest(m.wrap - lam, ok)
        sh = clean(_level_polys(sh_f, x0, y0, s_))
        if sh is not None and not sh.is_empty:
            sh = sh.intersection(p.vis)
            fill(leaf, sh.buffer(soft), m.shade, m.shadow_a * 0.3)
            fill(leaf, sh, m.shade, m.shadow_a * 0.75)
        dp = clean(_level_polys(sh_f - 0.5, x0, y0, s_))
        if dp is not None and not dp.is_empty:
            fill(leaf, dp.intersection(p.vis).buffer(-soft), m.deep, m.deep_a)
    # Мягкий блик вдоль формы (как свет на трубе), шириной в полформы.
    sheen = m.sheen or m.lit
    for line in streaks:
        pts = np.array([q for q, _, _, _ in line])
        dd = np.array([z for _, _, _, z in line])
        w = np.median([r for _, _, r, _ in line])
        # Блик только там, где цепочка — ближний слой поверхности: купол стыка внутри соседней
        # детали (локоть рукава) своего блика сквозь неё не даёт.
        (x0, y0, s_, nx, ny), depth = p.gbuf
        gi = np.clip(np.rint((pts[:, 0] - x0) / s_).astype(int), 0, nx - 1)
        gj = np.clip(np.rint((pts[:, 1] - y0) / s_).astype(int), 0, ny - 1)
        front = depth[gj, gi]
        vis = np.isfinite(front) & (dd <= front + 0.35)
        for idx in _open_runs(vis):
            if len(idx) < 2:
                continue
            brush_line(leaf, pts[idx], sheen, max(1.5, 0.9 * w), m.gloss * 0.5, tin=0.3, tout=0.3)
            brush_line(leaf, pts[idx], sheen, max(1.0, 0.35 * w), m.gloss, tin=0.3, tout=0.3)


def _occlusion_shadow(leaf, p, projs, light, l2, k):
    """Контактная тень от того, что лежит поверх: узкая полоса за краем ближней формы, на стороне
    от света. Все полосы сливаются в одну область и заливаются один раз — без грязных наслоений."""
    from .visible import GRID, clean

    # Наложения — со снапом на сетку (grid_size): сдвинутые и отрезанные кольца иначе дают GEOS
    # «side location conflict» на почти совпадающих рёбрах.
    g = GRID
    off = float(np.clip(0.3 * k, 1.2, 12.0))
    bands = []
    joined = {}
    for uv, rad, j in getattr(p, "join_px", ()):
        joined.setdefault(j, []).append(Point(*uv).buffer(2.0 * rad))
    for j, reg in p.occluders.items():
        q = projs[j]
        if q.vis is None or q.vis.is_empty:
            continue
        src = clean(shapely.intersection(q.vis, clean(reg.buffer(off * 2.5)), grid_size=g))
        if src.is_empty:
            continue
        moved = clean(affinity.translate(src, -l2[0] * off, -l2[1] * off))
        band = clean(shapely.difference(moved, q.vis, grid_size=g))
        if j in joined and not band.is_empty:  # срощенные формы (палец из ладони) друг на друга тень не кладут
            band = clean(shapely.difference(band, clean(unary_union(joined[j])), grid_size=g))
        if not band.is_empty:
            bands.append(band)
    if not bands:
        return
    sh = clean(shapely.intersection(clean(shapely.union_all(bands, grid_size=g)), p.vis, grid_size=g))
    if sh.is_empty:
        return
    m = p.surf.mat
    fill(leaf, sh.buffer(off * 0.4), m.deep, 0.16)
    fill(leaf, sh, m.deep, 0.32)


def line_width(p, k):
    return p.surf.line_w * p.surf.mat.line_k * float(np.clip(0.55 + 0.2 * k, 1.0, 5.5))


def _smooth(x, n=5):
    if len(x) < n:
        return x
    ker = np.ones(n) / n
    pad = n // 2
    xp = np.r_[np.full(pad, x[0]), x, np.full(pad, x[-1])]
    return np.convolve(xp, ker, mode="valid")


def _join_fade(p, pts, nrm, w, projs):
    """Множитель толщины у стыков (палец↔ладонь, кисть↔рукав): там, где за линией лежит
    присоединённая форма, линия сходит на нет к точке стыка — как карандашом, без обрубка."""
    out = np.ones(len(pts))
    if projs is None:
        return out
    probe = pts + nrm * (0.8 + 0.5 * w)
    for uv, rad, j in getattr(p, "join_px", ()):
        q = projs[j]
        if q.vis is None or q.vis.is_empty:
            continue
        over = shapely.contains_xy(q.vis.buffer(w), probe[:, 0], probe[:, 1])
        if not over.any():
            continue
        d = np.linalg.norm(pts - uv, axis=1) / max(1e-3, 2.2 * rad)
        f = np.clip((d - 0.35) / 0.65, 0, 1)
        f = f * f * (3 - 2 * f)
        out = np.minimum(out, np.where(over, f, 1.0))
    return _smooth(out, 3)


def _outline(leaf, p, cam, light, l2, k, cover=None, projs=None):
    """Контур тушью. Внешний край фигуры (за ним фон) — полной толщины, внутренний (за ним другая
    форма) — тоньше; на теневой стороне линия тяжелее. Контровой свет — только по внешнему краю."""
    m = p.surf.mat
    w = line_width(p, k)
    rim3 = light.r()
    r2 = None
    if rim3 is not None:
        c3 = np.mean([s.c for s in p.surf.sections()], axis=0)
        r2 = cam.screen_dir(c3, rim3)
    for pts, nrm, closed in silhouette(p):
        facing = nrm @ np.asarray(l2)
        if cover is not None:
            probe = pts + nrm * (1.5 + 0.6 * w)
            outer = ~shapely.contains_xy(cover, probe[:, 0], probe[:, 1])
        else:
            outer = np.ones(len(pts), bool)
        side = _smooth(np.where(outer, 1.0, 0.62))
        jm = _join_fade(p, pts, nrm, w, projs)
        prof_w = side * jm * (1.0 + 0.55 * np.clip(-facing, 0, 1) - 0.4 * np.clip(facing, 0, 1))
        keep = jm > 0.12
        for r in (runs(keep) if closed else _open_runs(keep)):
            if len(r) < 2:
                continue
            sub = pts[r]
            sub_w = prof_w[r]
            prof = (np.linspace(0, 1, len(sub)), sub_w)  # нажим по длине: ядро интерполирует как np.interp
            whole = closed and len(r) == len(pts)
            brush_line(leaf, sub, m.line, w, m.line_a, prof=prof, closed=whole,
                       tin=0.0 if whole else 0.12, tout=0.0 if whole else 0.18)
        # Светлая кромка со стороны ключевого света (внутри силуэта).
        lit = (facing > 0.35) & keep
        for r in runs(lit) if closed else _open_runs(lit):
            if len(r) >= 3:
                inner = pts[r] - nrm[r] * (w * 1.0)
                a = m.edge * (0.55 if outer[r].mean() > 0.5 else 0.3)
                brush_line(leaf, inner, light.key_col, max(0.9, w * 0.6), a)
        if r2 is not None:
            rim = (nrm @ r2 > 0.3) & outer
            for r in runs(rim) if closed else _open_runs(rim):
                if len(r) >= 4:
                    inner = pts[r] - nrm[r] * (w * 1.05)
                    brush_line(leaf, inner, light.rim_col, max(1.0, w * 0.8), light.rim_a * 0.8)


def _open_runs(mask):
    out, cur = [], []
    for i, v in enumerate(mask):
        if v:
            cur.append(i)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return out


def paint(leaf, projs, cam, light):
    """Нарисовать все поверхности от дальних к ближним."""
    order = sorted(range(len(projs)), key=lambda i: -projs[i].depth)
    cover = unary_union([p.vis for p in projs if p.vis is not None and not p.vis.is_empty])
    frames = group_frames(projs, cam, light)
    front = _front(projs, cam)
    for i in order:
        paint_surface(leaf, projs[i], cam, light, projs, cover, frames, front)
    for i in order:
        paint_lines(leaf, projs[i], cam, light, projs, cover, front)


def _front(projs, cam):
    """Глубина кадра — только если есть чем её занять: кожа (сетка) или материал с тоном по форме."""
    need = [p for p in projs if p.surf.mat is not None and p.vis is not None and not p.vis.is_empty
            and (p.surf.mesh is not None or p.surf.mat.soft > 0)]
    if not need:
        return None
    from .skin import Front

    b = np.array([p.vis.bounds for p in need])
    return Front(projs, cam, (*b[:, :2].min(axis=0), *b[:, 2:].max(axis=0)))


# Волосы и ткани (полутона в духе одобренного кадра: тёплый свет, лиловые тени).
HAIR_DARK = Mat("6b4a46", "4a3036", "33202c", "1e1220", "140b16", sheen="a77d6c", gloss=0.18, edge=0.35, name="hair", soft=0.16, wrap=0.05)
HAIR_BROWN = Mat("a56f4f", "7a4b3b", "57323a", "33202c", "1e1220", sheen="d9a27a", gloss=0.2, edge=0.4, name="hair", soft=0.16, wrap=0.05)
HAIR_GREY = Mat("d9d2d6", "aaa1ad", "7d7189", "4e4660", "2a2236", sheen="ffffff", gloss=0.2, edge=0.5, name="hair", soft=0.16, wrap=0.05)


def surface_line(leaf, p, cam, P3, col, w, a=1.0, tin=0.25, tout=0.25, tol=0.9, prof=None):
    """Линия по поверхности (складка, шов, стёжка): 3D-точки P3 проецируются, рисуются только
    куски, лежащие на ближнем слое поверхности (по растру глубины из _shading): шов на спине не
    просвечивает через грудь, складка уходит за край формы вместе с ней."""
    P3 = np.asarray(P3, float)
    if len(P3) < 2 or getattr(p, "gbuf", None) is None:
        return
    uv, d, _ = cam.project(P3)
    (x0, y0, s, nx, ny), depth = p.gbuf
    i = np.clip(np.rint((uv[:, 0] - x0) / s).astype(int), 0, nx - 1)
    j = np.clip(np.rint((uv[:, 1] - y0) / s).astype(int), 0, ny - 1)
    front = depth[j, i]
    vis = np.isfinite(front) & (d <= front + tol)
    for idx in _open_runs(vis):
        if len(idx) >= 2:
            brush_line(leaf, uv[idx], col, w, a, tin=tin, tout=tout, prof=prof)
