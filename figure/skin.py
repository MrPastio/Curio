"""Рисунок кожи: тон по форме, падающая тень и контур там, где поверхность уходит от взгляда.

Кожа (Surface.mesh) — одна сетка на руку, ногу или торс, поэтому линии по границам деталей нет и быть
не может. Контур берётся с самой формы: нормаль перпендикулярна взгляду. Толщина линии — по тому,
что за ней: фон — полный нажим, другая часть тела рядом — тоньше, мышца переходит в мышцу — линия
сходит на нет. Так рисуют от руки, и так не появляется колец на локтях и коленях.

Тон (`tone`) считается в точке: свет → полутон → тень → глубокая тень с мягким терминатором, отсвет
снизу, темнее в складках. Тень от подбородка на шею и от руки на бок — проход по глубине кадра к свету.
Им рисуются все материалы с `Mat.soft > 0` — тело, голова, кисти: на стыках тон один и тот же.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely

from .. import _native
from ..brush import Leaf
from .geom import unit, v3
from .raster import Mesh, fill_nearest, grid_over, rasterize

MARGIN = 48  # px: насколько поверхность считается за краем кадра


@dataclass
class Sheet:
    """Кусок кожи: вершины, нормали, вогнутость (1/см) и треугольники. form — нормали для контура,
    если свет ложится глаже самой формы (ткань)."""

    v: np.ndarray
    n: np.ndarray
    hollow: np.ndarray
    tri: np.ndarray
    form: np.ndarray = None

    def keep(self, mask):
        """Только треугольники, где хоть одна вершина отмечена."""
        t = self.tri[mask[self.tri].any(axis=1)]
        return Sheet(self.v, self.n, self.hollow, t, self.form)

    def cut(self, f):
        """Часть, где f(вершины) > 0. Треугольники на границе разрезаются: край — ровная линия,
        а не зубцы сетки. → (кусок, рёбра края (E, 2) — индексы вершин)."""
        g = np.asarray(f, float).copy()
        g[g == 0] = 1e-9
        pos = g > 0
        t = self.tri
        full = t[pos[t].all(axis=1)]
        mix = t[pos[t].any(axis=1) & ~pos[t].all(axis=1)]
        # Повернуть обход: первая вершина — та, что одна на своей стороне.
        one = pos[mix].sum(axis=1) == 1
        k = np.argmax(pos[mix] == one[:, None], axis=1)
        a, b, c = (mix[np.arange(len(mix)), (k + i) % 3] for i in range(3))
        n = len(self.v)
        w1, w2 = g[a] / (g[a] - g[b]), g[a] / (g[a] - g[c])

        def blend(X):
            s = (slice(None),) + (None,) * (X.ndim - 1)
            return np.concatenate([X, X[a] + (X[b] - X[a]) * w1[s], X[a] + (X[c] - X[a]) * w2[s]])

        i = np.arange(len(mix))
        ab, ac = n + i, n + len(mix) + i
        new = [full, np.stack([a, ab, ac], 1)[one], np.stack([ab, b, c], 1)[~one], np.stack([ab, c, ac], 1)[~one]]
        def turn(n):
            N = blend(n)
            return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)

        form = None if self.form is None else turn(self.form)
        return Sheet(blend(self.v), turn(self.n), blend(self.hollow), np.vstack(new), form), np.stack([ab, ac], 1)

    @property
    def empty(self):
        return len(self.tri) == 0


def smoothstep(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ проекция
def project(sheet: Sheet, cam, bias=0.0):
    """Сетка на экране (raster.Mesh) и вершины, которые в неё попали. Всё за камерой, далеко за краем
    кадра и повёрнутое от зрителя отбрасывается: кусок кожи открыт на срезе, и без этого сквозь
    срез видна изнанка дальней стороны."""
    C = cam.cam(sheet.v)
    t = sheet.tri[(C[sheet.tri, 2] > 1.0).all(axis=1)]
    a, b, c = (C[t[:, i]] for i in range(3))
    look = np.broadcast_to((0.0, 0.0, 1.0), a.shape) if cam.ortho else a + b + c
    # Базис камеры (вправо, вниз, вглубь) правый, обход треугольника — наружу.
    t = t[np.einsum("ij,ij->i", np.cross(b - a, c - a), look) < 0]
    if len(t) == 0:
        return None
    used = np.unique(t)
    back = np.full(len(C), -1)
    back[used] = np.arange(len(used))
    uv, d, _ = cam.project(sheet.v[used])
    t = back[t]
    w, h = cam.size
    lo, hi = uv[t].min(axis=1), uv[t].max(axis=1)
    t = t[(hi[:, 0] > -MARGIN) & (lo[:, 0] < w + MARGIN) & (hi[:, 1] > -MARGIN) & (lo[:, 1] < h + MARGIN)]
    if len(t) == 0:
        return None
    return Mesh.build(uv, d + bias, sheet.n[used], t), used


def region(mesh, cam):
    """Область, которую сетка занимает на экране: контур маски с точностью до долей пикселя."""
    from .visible import _level_polys, clean

    w, h = cam.size
    lo, hi = mesh.lo.min(axis=0), mesh.hi.max(axis=0)
    b = (max(lo[0], -MARGIN), max(lo[1], -MARGIN), min(hi[0], w + MARGIN), min(hi[1], h + MARGIN))
    if b[2] - b[0] < 0.5 or b[3] - b[1] < 0.5:
        return clean(_level_polys(np.zeros((2, 2)), 0, 0, 1.0))
    s = float(np.clip(min(b[2] - b[0], b[3] - b[1]) / 160, 0.4, 1.0))
    grid = grid_over(b, s, pad=3)
    depth, _ = rasterize([mesh], grid)
    f = _native.gaussian_blur(np.isfinite(depth).astype(np.float32), 0.85)
    return clean(_level_polys(f - 0.5, grid[0], grid[1], s))


# ------------------------------------------------------------------ глубина всего кадра
class Front:
    """Ближний слой кадра по всем поверхностям, шаг 1 px: видна ли точка, что за линией, где тень."""

    def __init__(self, projs, cam, bounds):
        w, h = cam.size
        x0, y0 = np.floor(max(bounds[0], -MARGIN)) - 2, np.floor(max(bounds[1], -MARGIN)) - 2
        x1, y1 = np.ceil(min(bounds[2], w + MARGIN)) + 2, np.ceil(min(bounds[3], h + MARGIN)) + 2
        self.x0, self.y0 = float(x0) + 0.5, float(y0) + 0.5
        self.nx, self.ny = int(max(x1 - x0, 2)), int(max(y1 - y0, 2))
        ms = [m for p in projs for m in p.meshes]
        self.depth, _ = rasterize(ms, (self.x0, self.y0, 1.0, self.nx, self.ny))
        d = self.depth.astype(np.float32)
        d[~np.isfinite(d)] = 1e6
        self.d = d
        # Дальний из соседних пикселей: у самого контура ближний слой — уже соседняя форма.
        self.far = cv2.dilate(d, np.ones((3, 3), np.uint8))

        self._projs, self._skins = projs, {}

    def seam(self, group, k):
        """Нормали тела одним куском и близость стыка зон. Торс и рука — отдельные сетки, и в крайней
        позе их формы у подмышки чуть расходятся: возле стыка обе берут одну, общую и сглаженную.
        → (нормали (ny, nx, 3), доля стыка (ny, nx)) в сетке кадра или None."""
        if group not in self._skins:
            ps = [p for p in self._projs if p.surf.group == group and p.surf.mesh is not None and p.surf.mat is not None and p.surf.mat.name == "skin"]
            got = None
            if len(ps) > 1:
                ms = []
                for i, p in enumerate(ps):
                    ms += [(m.uv, m.d, np.column_stack([m.n, np.full(len(m.d), float(i))]), m.tri) for m in p.meshes]
                z, a = _native.rasterize_attrs(ms, (self.x0, self.y0, 1.0, self.nx, self.ny), 4)
                ok = np.isfinite(z)
                n, who = a[..., :3].astype(np.float32), np.where(ok, np.rint(a[..., 3]), -1)
                z = np.where(ok, z, 1e6)
                edge = np.zeros(z.shape, bool)
                for ax in (0, 1):
                    q = (np.diff(who, axis=ax) != 0) & (np.abs(np.diff(z, axis=ax)) < 0.8) & (np.minimum(*(np.take(who, np.arange(s, who.shape[ax] - 1 + s), ax) for s in (0, 1))) >= 0)
                    edge |= np.pad(q, [(0, 1), (0, 0)] if ax == 0 else [(0, 0), (0, 1)])
                if edge.any():
                    w = ok.astype(np.float32)
                    s = max(0.7 * k, 1.0)
                    soft = _native.gaussian_blur(n * w[..., None], s) / np.maximum(_native.gaussian_blur(w, s), 1e-3)[..., None]
                    d = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
                    got = soft, np.exp(-((d / (1.1 * k)) ** 2)).astype(np.float32)
            self._skins[group] = got
        return self._skins[group]

    def at(self, uv, field=None):
        f = self.d if field is None else field
        i = np.rint(uv[..., 0] - self.x0).astype(int)
        j = np.rint(uv[..., 1] - self.y0).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return np.where(ok, f[np.clip(j, 0, self.ny - 1), np.clip(i, 0, self.nx - 1)], 1e6)

    def shadow(self, uv, depth, k, cam, L, reach=16.0, start=0.9, steps=12):
        """Доля тени в точках: луч к свету по буферу глубины. Перекрывает то, что ближе луча, но не
        толще 14 см — дальний предмет перед фигурой на неё не «падает»."""
        l2 = np.array([L @ cam.right, L @ cam.down])
        ld = float(L @ cam.forward)
        out = np.zeros(depth.shape, np.float32)
        for s in np.geomspace(start, reach, steps):
            q = uv + l2 * (s * k)[..., None]
            gap = (depth + ld * s) - self.at(q)
            hit = (gap > 0.25 + 0.05 * s) & (gap < 14.0)
            out = np.maximum(out, hit * (1 - 0.55 * s / reach))
        return out


# ------------------------------------------------------------------ тон
def _rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def tone(leaf, p, cam, light, front, clip_region):
    """Закрасить видимую область поверхности тоном по форме."""
    from .look import clip

    s, m = p.surf, p.surf.mat
    x0, y0, x1, y1 = clip_region.bounds
    x0, y0 = np.floor(max(x0, 0)) - 1, np.floor(max(y0, 0)) - 1
    x1, y1 = np.ceil(min(x1, cam.size[0])) + 1, np.ceil(min(y1, cam.size[1])) + 1
    nx, ny = int(x1 - x0), int(y1 - y0)
    if nx < 2 or ny < 2:
        return
    grid = (x0 + 0.5, y0 + 0.5, 1.0, nx, ny)
    depth, nrm = rasterize(p.meshes, grid, want_normal=True)
    p.gbuf = (grid, depth)
    ok = np.isfinite(depth)
    if not ok.any():
        return
    k_mid = float(cam.scale_at(v3(np.mean([q.c for q in s.sections()], axis=0))))
    w = ok.astype(np.float32)
    # У сетки нормали уже гладкие (поле), размывать на экране нужно только трубки кисти.
    sig = 0.0 if s.mesh is not None else max(s.shade_blur, 0.35) * k_mid
    if sig > 0.5:
        nrm = _native.gaussian_blur((nrm * w[..., None]).astype(np.float32), sig)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    d = fill_nearest(np.where(ok, depth, 0.0), ok)
    nrm = fill_nearest(nrm, ok)
    if s.mesh is not None and m.name == "skin":
        both = front.seam(s.group, k_mid)
        if both is not None:
            i, j = int(round(x0 + 0.5 - front.x0)), int(round(y0 + 0.5 - front.y0))
            a, b = slice(max(j, 0), min(j + ny, front.ny)), slice(max(i, 0), min(i + nx, front.nx))
            c, e = slice(a.start - j, a.stop - j), slice(b.start - i, b.stop - i)
            if a.stop > a.start and b.stop > b.start:
                w = both[1][a, b][..., None]
                q = nrm[c, e] * (1 - w) + both[0][a, b] * w
                nrm = nrm.copy()
                nrm[c, e] = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6)
    L = light.k()
    lam = nrm @ L
    k = np.full(d.shape, float(cam.ortho)) if cam.ortho else cam.f / np.maximum(d, 1.0)
    gx, gy = np.meshgrid(x0 + 0.5 + np.arange(nx), y0 + 0.5 + np.arange(ny))
    uv = np.stack([gx, gy], -1)
    # За краем этого куска — соседний кусок того же тела: тень считается по нему, и на стыке нет ступенек.
    near = front.at(uv)
    under = np.where(~ok & (np.abs(near - d) < 6.0), near, d)
    cast = front.shadow(uv, under, k, cam, L, steps=int(np.clip(2.2 * k_mid, 12, 30)))
    cast = _native.gaussian_blur(cast.astype(np.float32), max(0.8, 0.8 * k_mid))
    hollow = np.zeros(d.shape, np.float32)
    if p.hollow is not None:
        # Растр отдаёт единичный вектор, поэтому число едет как тангенс угла: (h, 1, 0).
        _, h3 = rasterize([Mesh(q.uv, q.d, np.stack([np.clip(h, -0.8, 0.8), np.ones(len(h)), np.zeros(len(h))], 1), q.tri, q.lo, q.hi)
                           for q, h in zip(p.meshes, p.hollow)], grid, want_normal=True)
        hollow = fill_nearest(h3[..., 0] / np.maximum(h3[..., 1], 0.3), ok)
    q = m.soft
    live = living(p, grid, ok, k, nrm, hollow, lam, cast, k_mid, cam, L) if m.derm is not None else None
    if live is None:
        lit = smoothstep(m.wrap - q, m.wrap + q, lam - 0.35 * np.maximum(hollow, 0)) * (1 - 0.92 * cast)
        by_channel = lit[..., None]
    else:
        lam = live["lam"]
        by_channel = smoothstep(m.wrap - q, m.wrap + q, live["reach"] - 0.35 * np.maximum(hollow, 0)[..., None]) * (1 - 0.92 * live["cast"])
        lit = by_channel[..., 1]
    high = smoothstep(0.42, 1.0, lam + 0.15 * np.maximum(-hollow - 0.1, 0)) * lit
    # В тени форму держит рассеянный свет: грань к зрителю светлее, уходящая — темнее.
    turn = np.clip(-(nrm @ cam.forward), 0, 1)
    core = (1 - lit) * np.clip(1.15 - 1.05 * turn + 0.25 * smoothstep(0.2, -0.7, lam), 0, 1)
    low = (1 - lit) * smoothstep(0.1, -0.8, nrm @ v3(0, 0, 1))
    mid, shade, deep = _rgb(m.mid), _rgb(m.shade), _rgb(m.deep)
    c = shade + (mid - shade) * by_channel
    c += (_rgb(m.lit) - c) * (0.85 * high)[..., None]
    c += (deep - c) * (m.deep_a * 0.95 * core)[..., None]
    c += (_rgb(m.bounce or m.mid) - c) * (0.42 * low)[..., None]
    rim = light.r()
    if rim is not None:
        # Второй свет со стороны контрового: спина и бок в тени не плоские.
        fill = smoothstep(-0.25, 1.0, nrm @ unit(v3(rim[0], rim[1], 0.35))) * (1 - lit) * (1 - 0.6 * cast)
        c += (mid - c) * (0.58 * fill)[..., None]
    # Кромка тени теплее самой тени: свет проходит сквозь кожу.
    edge = np.exp(-(((lam - m.wrap + q * 0.4) / (0.8 * q)) ** 2)) * (1 - cast) * (0.22 if live is None else 0.12)
    c += (_rgb(m.glow or m.shade) - c) * edge[..., None]
    if live is not None:
        c = live["tint"](c)
    if m.sheen:
        # Блик: свет, отражённый к зрителю, — на лбу, плечах, прядях.
        half = unit(L - cam.forward)
        if live is None:
            spark = m.gloss * 1.6 * smoothstep(0.86, 0.99, nrm @ half) * lit
        else:
            spark = live["shine"](nrm @ half, lit, m.gloss)
        c += (_rgb(m.sheen) - c) * spark[..., None]
    fold = np.clip((hollow - 0.10) * 0.9, 0, 0.34)
    if live is not None:
        # В ямке свет ходит от стенки к стенке и краснеет: пологая вогнутость теплее, а не серее.
        warm = 0.5 * (shade + _rgb(m.glow or m.shade))
        c += (warm - c) * (0.7 * fold * (1 - 0.6 * lit))[..., None]
        fold = 0.52 * live["crease"]
        c = live["through"](c, light)
    c += (deep - c) * fold[..., None]
    if live is not None and live["hair"].any():
        c += (_rgb("3a2822") * (0.35 + 0.65 * lit)[..., None] - c) * live["hair"][..., None]
    patch = Leaf(nx, ny, base=np.dstack([np.clip(c[..., ::-1] + 0.5, 0, 255), np.full(d.shape, 255.0)]).astype(np.uint8))
    with clip(leaf, clip_region):
        leaf.stamp(patch, x0, y0)


def living(p, grid, ok, k, nrm, hollow, lam, cast, k_mid, cam, L):
    """Живая кожа поверхности p: кровь, загар, пот, рельеф и свет, прошедший под поверхностью.
    → поля для tone или None, если неизвестно, чья это кожа."""
    from . import skinlight as SL
    from . import skinmap as SM

    s = p.surf
    sk, derm = s.tags.get("sk"), s.mat.derm
    if sk is None:
        return None
    x0, y0, step, nx, ny = grid
    zone = s.tags.get("zone") or ("head" if "style" in s.tags else None)
    flat = ok.ravel()
    if s.mesh is not None and zone is not None:
        sets = [(m, SM.attributes(sk, zone, derm, s.mesh.v[u], h, m.tri)) for m, u, h in zip(p.meshes, p.used, p.hollow)]
        _, A = _native.rasterize_attrs([(m.uv, m.d, a, m.tri) for m, a in sets], tuple(grid), SM.WIDTH)
        q = SM.paint(sk, zone, derm, A.reshape(-1, SM.WIDTH)[flat], float(np.median(k[ok])))
        radius = 1 / np.clip(-np.minimum(hollow, 0) * (3.0 if zone == "head" else 1.0), 0.03, 2.5)
        A = A.reshape(-1, SM.WIDTH)[flat]
        sweat, oil = A[:, SM.SWEAT], A[:, SM.OIL]
    else:  # кисть: одна часть — один тон
        part = "fingers" if s.tags.get("finger") else "hand"
        n = int(flat.sum())
        w = SM.state(sk, zone or "", derm, {part: np.ones(1)})[0]
        one = np.ones(n)
        q = {"mel": np.exp(w[4]) * one, "blood": np.exp(w[0]) * one, "oxy": w[1] * one, "height": 0 * one, "drops": 0 * one, "crease": 0 * one, "hair": 0 * one}
        sweat, oil = w[2] * one, w[5] * one
        radius = np.full(ok.shape, 0.8 if part == "fingers" else 2.4)

    def spread(f, fill=0.0):
        out = np.full(ok.shape, fill, np.float32)
        out[ok] = f
        return fill_nearest(out, ok)  # на полпикселя шире сетки: на стыке зон нет полоски чужого тона

    # Рельеф пор, вен и капель поворачивает нормаль: одна сторона бугорка ловит свет, другая в тени.
    h = spread(q["height"])
    if h.max() > 1e-4:
        gy, gx = np.gradient(h)
        lam = lam - np.clip((gx * float(L @ cam.right) + gy * float(L @ cam.down)) * k, -0.5, 0.5)
    reach = lam[..., None] + 1.15 * SL.scatter(lam, radius)
    # Край падающей тени: красный свет уходит под кожей дальше синего.
    soft = np.stack([_native.gaussian_blur(cast.astype(np.float32), max(e * k_mid, 0.3)) for e in (0.42, 0.14, 0.05)], -1)
    ratio = np.ones((*ok.shape, 3), np.float32)
    ratio[ok] = SL.shift(derm, derm.melanin * q["mel"], derm.blood * q["blood"], q["oxy"])
    ratio = fill_nearest(ratio, ok)
    drops, wet, oil = spread(q["drops"]), spread(sweat), spread(oil, 0.6)

    def tint(c):
        # Работает степень, а не точная кривая sRGB: разница меньше единицы из 255, а кадр вдвое быстрее.
        return np.clip(c * ratio ** (1 / 2.25), 0, 255)

    def shine(cos, lit, gloss):
        # Сухая кожа матовая, жирная и мокрая собирает блик в узкое яркое пятно; капля блестит сама.
        g = gloss * (0.55 + 0.75 * derm.oil * oil)
        broad = smoothstep(0.80 - 0.10 * wet, 0.99, cos)
        film = wet * (0.55 * smoothstep(0.90, 0.985, cos) + 0.10 * smoothstep(0.55, 0.95, cos))
        bead = 0.85 * smoothstep(0.55, 0.95, drops) * smoothstep(0.30, 0.85, cos)
        return np.clip((g * 1.5 * broad + film + bead) * (0.25 + 0.75 * lit), 0, 0.9)

    def through(c, light):
        # Свет сзади проходит тонкое насквозь: край уха, пальцы, крыло носа горят красным.
        for D, power in ((L, 1.0), (light.r(), 0.8)):
            if D is None or float(D @ cam.forward) < 0.15:
                continue
            path = 2 * np.minimum(radius, 6.0) * np.clip(-(nrm @ cam.forward), 0.05, 1)
            pass_ = np.stack([np.exp(-path / e) for e in (0.55, 0.16, 0.10)], -1)
            back = np.clip(-(nrm @ D) + 0.35, 0, 1) * float(D @ cam.forward) * power
            glow = SL.to_srgb(SL.albedo(derm.melanin, derm.blood * 6, 0.95) * 2.6) * 255.0
            c = c + (np.minimum(glow, 255) - c) * np.clip(pass_ * back[..., None], 0, 0.75)
        return c

    return {"lam": lam, "reach": reach, "cast": soft, "tint": tint, "shine": shine, "crease": spread(q["crease"]), "hair": spread(q["hair"]), "through": through}


# ------------------------------------------------------------------ линии
def _resample(P, step):
    d = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] < step:
        return None
    m = max(4, int(s[-1] / step) + 1)
    x = np.linspace(0, s[-1], m)
    return np.stack([np.interp(x, s, P[:, i]) for i in range(P.shape[1])], 1)


def _smooth(P, n, closed):
    if len(P) < 2 * n + 1:
        n = max(1, (len(P) - 1) // 2)
    w = np.hanning(2 * n + 3)[1:-1]
    w /= w.sum()
    ext = np.vstack([P[-n - 1:-1], P, P[1:n + 1]]) if closed else np.vstack([2 * P[0] - P[n:0:-1], P, 2 * P[-1] - P[-2:-n - 2:-1]])
    return np.stack([np.convolve(ext[:, i], w, "valid") for i in range(P.shape[1])], 1)


def _close_gaps(ok, n):
    """Короткие дыры в видимости — шум буфера, а не настоящий разрыв линии."""
    ok = ok.copy()
    i = 0
    while i < len(ok):
        if ok[i]:
            i += 1
            continue
        j = i
        while j < len(ok) and not ok[j]:
            j += 1
        if 0 < i and j < len(ok) and j - i <= n:
            ok[i:j] = True
        i = j
    return ok


def outline(leaf, p, cam, light, front, w):
    """Контур кожи тушью с нажимом."""
    from .look import _open_runs, brush_line

    sheet, m = p.surf.mesh, p.surf.mat
    lines = _native.mesh_contours(sheet.v, sheet.n if sheet.form is None else sheet.form, sheet.tri, None if cam.ortho else tuple(cam.pos), tuple(cam.forward))
    if not lines:
        return
    L = light.k()
    rim = light.r()
    # Спор слоёв (шапка поверх волос) уже решён в видимой области, глубина про него не знает.
    near = p.vis.buffer(1.6)
    shapely.prepare(near)
    l2 = unit(np.array([L @ cam.right, L @ cam.down]), (0, -1))
    step = 1.6
    for q in lines:
        P3 = q[:, :3]
        if (cam.cam(P3)[:, 2] <= 1.0).any():
            continue
        uv, d, k = cam.project(P3)
        out = np.stack([q[:, 3:] @ cam.right, q[:, 3:] @ cam.down], 1)
        closed = len(q) > 8 and np.allclose(P3[0], P3[-1])
        if "style" in p.surf.tags and np.linalg.norm(np.diff(P3, axis=0), axis=1).sum() < 7.0:
            continue  # краешек дальнего уха из-за щеки: целиком обведённый, он читается кляксой
        R = _resample(np.column_stack([uv, d + p.surf.bias, out, k]), step)
        if R is None or len(R) < 6:
            continue
        R = _smooth(R, 4, closed)
        uv, d, k = R[:, :2], R[:, 2], R[:, 5]
        out = R[:, 3:5] / np.maximum(np.linalg.norm(R[:, 3:5], axis=1, keepdims=True), 1e-6)
        tol = 0.35 + 1.6 / k
        seen = (front.at(uv - out * 0.7, front.far) >= d - tol) & shapely.contains_xy(near, uv[:, 0], uv[:, 1])
        seen = _close_gaps(seen & (front.at(uv - out * 1.5) >= d - 3.5 * tol), 5)
        behind = np.maximum(front.at(uv + out * (1.6 + 0.6 * w)), front.at(uv + out * (3.0 + w)))
        gap = np.where(behind > 9e5, 60.0, behind - d)
        # Нажим: фон — 1, тело за телом — тоньше, форма продолжается — линия гаснет.
        press = np.interp(gap, [0.25, 1.0, 3.5, 12.0, 50.0], [0.0, 0.32, 0.62, 0.78, 1.0])
        press = _smooth(press[:, None], 5, closed)[:, 0]
        facing = out @ l2
        press = press * (1.0 + 0.5 * np.clip(-facing, 0, 1) - 0.35 * np.clip(facing, 0, 1))
        for r in _open_runs(seen & (press > 0.1)):
            if len(r) < 7:
                continue
            # Обрывок внутри формы (бугорок виска, ямка на спине) — не складка, а грязь.
            if len(r) * step / float(np.median(k[r])) < 2.8 and float(np.median(gap[r])) < 6:
                continue
            whole = closed and len(r) == len(uv)
            taper = 0.0 if whole else min(0.3, 9.0 / len(r) + 0.06)
            brush_line(leaf, uv[r], m.line, w, m.line_a, prof=(np.linspace(0, 1, len(r)), press[r]), closed=whole, tin=taper, tout=taper)
        if rim is not None:
            r2 = np.array([rim @ cam.right, rim @ cam.down])
            edge = seen & (gap > 14) & (out @ unit(r2, (1, 0)) > 0.35)
            for r in _open_runs(edge):
                if len(r) >= 8:
                    brush_line(leaf, uv[r] - out[r] * w * 1.0, light.rim_col, max(0.9, 0.6 * w), light.rim_a * 0.42, tin=0.3, tout=0.3)
