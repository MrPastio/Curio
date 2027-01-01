"""Предметы: те же поверхности из сечений, что и у тела, плюс поле расстояния sdf(P) → см до
поверхности (минус — внутри). По sdf кисть сжимает пальцы до касания (Hand.grasp), а проверки
(check.py) ловят пальцы внутри предмета и «хват воздуха».

Положение — at (точка в мире) и R (поворот 3×3, столбцы — оси предмета). Анимация — просто
новые at/R в каждом кадре; предмет в руке едет за кистью через attach().
"""

from dataclasses import dataclass, field

import numpy as np

from .. import _native
from .geom import X, Y, Z, unit, v3
from .look import Mat, brush_line, surface_line
from .volume import FreeSection, Section, Surface, densify

LINEN = Mat("f1e2c6", "d8c09c", "b0926e", "765a46", "382a22", bounce="e0c8a0", sheen="fff6e4", gloss=0.08, wrap=0.12, name="linen")
WOOD = Mat("b88a5c", "93663f", "6c472d", "44291c", "20130e", bounce="a57a50", sheen="e8c49a", gloss=0.1, wrap=0.1, name="wood")
CLAY = Mat("e5a274", "c27a4e", "92553a", "5c3326", "2c1712", bounce="d08c60", sheen="ffd8b8", gloss=0.3, wrap=0.08, name="clay")


@dataclass
class Prop:
    name: str
    mat: Mat = None
    at: tuple = (0.0, 0.0, 0.0)
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    soft: float = 0.0  # насколько (см) предмет мнётся под пальцами: проверка прощает это вдавливание

    def to(self, q):
        return v3(self.at) + np.asarray(self.R, float) @ np.asarray(q, float)

    def local(self, P):
        return (np.asarray(P, float) - v3(self.at)) @ np.asarray(self.R, float)

    def attach(self, wrist, Rw, offset, Roff=None):
        """Предмет в руке: смещение offset и поворот Roff в системе запястья."""
        self.at = tuple(v3(wrist) + Rw @ v3(offset))
        self.R = Rw @ (np.eye(3) if Roff is None else Roff)
        return self


class _ContactProp(Prop):
    def sdf(self, P):
        return self._solid().distance(np.asarray(P, float))

    def _solid(self):
        return _native.Solid(self.at, np.asarray(self.R, float).tolist(), *self._shape())


def solid_for(sdf):
    """Снимок формы в текущей позе. Пользовательские поля вызываем как есть."""
    if getattr(sdf, '__func__', None) is _ContactProp.sdf:
        return sdf.__self__._solid()
    return None


@dataclass
class Bundle(_ContactProp):
    """Свёрток (узелок): ткань вокруг мягкого груза, узел сверху, перевязка крест-накрест."""

    size: tuple = (16.0, 11.0, 10.0)  # полуоси x, y, z, см
    mat: Mat = LINEN
    soft: float = 1.2  # ткань с мягким грузом
    band: str = "b8363a"

    def surfaces(self):
        rx, ry, rz = self.size
        R = np.asarray(self.R, float)
        body = []
        for z, k in ((-1.0, 0.25), (-0.8, 0.7), (-0.4, 0.96), (0.1, 1.0), (0.55, 0.85), (0.85, 0.5), (1.0, 0.18)):
            body.append(Section(self.to((0, 0, z * rz)), R @ X * rx * k, R @ Y * ry * k))
        knot = [Section(self.to((0, 0, rz * (0.9 + 0.25 * t))), R @ X * w, R @ Y * w * 0.8)
                for t, w in ((0.0, 2.6), (0.4, 3.0), (0.9, 2.0))]
        ears = []
        for s in (1, -1):
            ears.append([Section(self.to((s * k * 6, 0, rz * 1.08 + k * 3)), R @ X * w, R @ Y * w * 0.5)
                         for k, w in ((0.2, 1.6), (0.7, 1.3), (1.0, 0.5))])

        def bands(leaf, p, cam, light):
            for a in (0.0, np.pi / 2):
                pts = []
                for t in np.linspace(-np.pi, np.pi, 40):
                    q = np.array([np.cos(a) * np.sin(t) * rx, np.sin(a) * np.sin(t) * ry, np.cos(t) * rz]) * 1.02
                    pts.append(self.to(q))
                k = float(cam.scale_at(v3(self.at)))
                surface_line(leaf, p, cam, pts, self.band, max(1.5, 1.6 * k), 0.85, tin=0.02, tout=0.02, tol=1.5)

        return [Surface(f"{self.name}", [densify(body, 2), densify(knot, 2)] + [densify(e, 2) for e in ears],
                        self.mat, self.name, streak=False, decor=[bands])]

    def _shape(self):
        return "ellipsoid", self.size

    def side(self, s):
        """Точка и нормаль на боку свёртка (s=+1 — по +x) — куда класть ладонь."""
        R = np.asarray(self.R, float)
        return self.to((s * self.size[0] * 0.92, 0, -self.size[2] * 0.15)), R @ X * s

    def bottom(self, s, back=0.0):
        R = np.asarray(self.R, float)
        return self.to((s * self.size[0] * 0.45, back, -self.size[2] * 0.95)), -(R @ Z)


@dataclass
class Bench(_ContactProp):
    """Скамья: доска на четырёх ножках. at — середина пола под скамьёй, ось X — вдоль доски."""

    length: float = 140.0
    width: float = 30.0
    height: float = 45.0
    thick: float = 5.0
    mat: Mat = WOOD
    sign: str = "MrPastio"  # нацарапано на торце доски

    def surfaces(self):
        R = np.asarray(self.R, float)
        L, W, H, T = self.length, self.width, self.height, self.thick
        seat = [Section(self.to((x, 0, H - T / 2)), R @ Y * W / 2, R @ Z * T / 2) for x in np.linspace(-L / 2, L / 2, 7)]
        seat[0] = seat[0].scaled(0.96, 0.9)
        seat[-1] = seat[-1].scaled(0.96, 0.9)
        out = [Surface(f"{self.name}.seat", [seat], self.mat, self.name, streak=False, decor=[self._grain])]
        for sx in (-1, 1):
            for sy in (-1, 1):
                c = (sx * (L / 2 - 12), sy * (W / 2 - 6))
                leg = [Section(self.to((c[0], c[1], z)), R @ X * 2.6, R @ Y * 2.2) for z in (0, H * 0.5, H - T)]
                out.append(Surface(f"{self.name}.leg{sx}{sy}", [leg], self.mat, self.name, streak=False))
        return out

    def _grain(self, leaf, p, cam, light):
        L, W, H, T = self.length, self.width, self.height, self.thick
        k = float(cam.scale_at(v3(self.at)))
        rng = np.random.default_rng(3)
        for y in np.linspace(-W * 0.38, W * 0.38, 5):
            xs = np.linspace(-L * 0.47, L * 0.47, 30)
            pts = [self.to((x, y + rng.normal(0, 0.3), H + 0.2)) for x in xs]
            surface_line(leaf, p, cam, pts, p.surf.mat.shade, max(0.6, 0.15 * k), 0.4, tin=0.2, tout=0.3)
        # Подпись автора: процарапана мелко на лицевой кромке доски, ближе к краю.
        if self.sign:
            q = self.to((L * 0.32, -W / 2 - 0.3, H - T * 0.5))
            n = np.asarray(self.R, float) @ (-Y)
            if float(-np.dot(n, cam.view_dir(q[None])[0])) > 0.2:
                u, v = cam.xy(q[None])[0]
                leaf.label(self.sign, u, v, max(6, 2.4 * k), p.surf.mat.deep, 0.55)

    def _shape(self):
        return "box", (self.length / 2, self.width / 2, self.thick / 2), self.height - self.thick / 2

    def seat_z(self):
        return self.at[2] + self.height


@dataclass
class Cup(_ContactProp):
    """Кружка: цилиндр со скруглённым дном и ручка. at — центр дна."""

    r: float = 4.2
    h: float = 9.5
    mat: Mat = CLAY

    def surfaces(self):
        R = np.asarray(self.R, float)
        body = [Section(self.to((0, 0, z)), R @ X * self.r * k, R @ Y * self.r * k)
                for z, k in ((0.0, 0.8), (0.6, 0.97), (self.h * 0.5, 1.0), (self.h, 1.02))]
        hd = []
        for a in np.linspace(-1.2, 1.2, 9):
            c = self.to((self.r + 2.2 * np.cos(a) + 0.4, 0, self.h * 0.55 + 2.8 * np.sin(a)))
            tg = R @ unit(v3(-np.sin(a), 0, np.cos(a)))
            hd.append(Section(c, R @ Y * 0.8, np.cross(tg, R @ Y) * 0.55))
        return [Surface(f"{self.name}", [body], self.mat, self.name, streak=True, open_end=True, lining=self.mat.deep),
                Surface(f"{self.name}.handle", [hd], self.mat, self.name, streak=False,
                        joins=((self.name, self.to((self.r, 0, self.h * 0.55)), 3.0),))]

    def _shape(self):
        return "cylinder", (self.r, self.r, self.h)


GRAPHITE = Mat("4e5160", "363846", "252632", "171720", "0b0b10", bounce="3c4152", sheen="b9c4dc", gloss=0.45, wrap=0.08, name="graphite")


def _rounded_rect(a, b, r, K):
    """K точек по контуру прямоугольника с полуосями a, b и радиусом скругления r, равномерно по длине.
    Начало — середина стороны +x, обход против часовой (+x → +z): у всех сечений одна «нить»."""
    r = float(min(r, a, b))
    sx, sz = a - r, b - r
    segs = [("l", (a, 0), (a, sz)), ("c", (sx, sz), 0.0), ("l", (sx, b), (-sx, b)), ("c", (-sx, sz), np.pi / 2),
            ("l", (-a, sz), (-a, -sz)), ("c", (-sx, -sz), np.pi), ("l", (-sx, -b), (sx, -b)), ("c", (sx, -sz), 1.5 * np.pi),
            ("l", (a, -sz), (a, 0))]
    lens = [np.hypot(q[2][0] - q[1][0], q[2][1] - q[1][1]) if q[0] == "l" else r * np.pi / 2 for q in segs]
    edges = np.concatenate([[0], np.cumsum(lens)])
    out = []
    for s in np.arange(K) * edges[-1] / K:
        i = min(int(np.searchsorted(edges, s, side="right")) - 1, len(segs) - 1)
        u = (s - edges[i]) / max(lens[i], 1e-9)
        kind, p0, p1 = segs[i]
        if kind == "l":
            out.append((p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u))
        else:
            ang = p1 + u * np.pi / 2
            out.append((p0[0] + r * np.cos(ang), p0[1] + r * np.sin(ang)))
    return np.array(out)


@dataclass
class Phone(_ContactProp):
    """Телефон: плоский брусок со скруглёнными углами и рёбрами. at — центр; оси предмета: x — ширина,
    y — длина (верх экрана к +y), z — нормаль экрана.

    screen — картинка экрана в формате brush.Leaf.px (BGRA с предумноженной альфой) или None, если
    экран погас. Её кладёт на стекло рисунок поверхности (decor) в перспективе камеры и только в видимой
    части: палец над экраном закрывает её сам. Пальцы ложатся по sdf (Hand.grasp), точка на стекле —
    screen_point(u, v), u и v от 0 до 1 от левого верхнего угла экрана."""

    w: float = 7.2
    l: float = 15.0
    d: float = 0.82
    corner: float = 0.95  # радиус углов в плане, см
    edge: float = 0.34  # радиус рёбер в разрезе
    bezel: float = 0.22  # рамка вокруг экрана
    mat: Mat = GRAPHITE
    screen: object = None
    glass: str = "07090f"  # погасшее стекло

    def _half_w(self, y):
        a, rc = self.w / 2, self.corner
        e = abs(y) - (self.l / 2 - rc)
        return a if e <= 0 else a - rc + np.sqrt(max(rc * rc - e * e, 0.0))

    def surfaces(self):
        R = np.asarray(self.R, float)
        half, rc = self.l / 2, self.corner
        ends = half - rc + rc * np.sin(np.linspace(0, np.pi / 2, 8))
        ys = np.concatenate([-ends[::-1], np.linspace(-(half - rc), half - rc, 5)[1:-1], ends])
        K = 44
        chain = []
        for y in ys:
            a = self._half_w(y)
            # У самого торца ребро скругляется сильнее: брусок не обрывается острой гранью.
            b = self.d / 2 * (1.0 if abs(y) < half - 0.01 else 0.96)
            P = _rounded_rect(a, b, self.edge, K)
            pts = np.array([self.to((x, y, z)) for x, z in P])
            chain.append(FreeSection(pts, self.to((0, y, 0)), R @ X * a, R @ Z * b))
        # Торцы — плоские крышки: последнее кольцо стягивается в точку на той же высоте.
        for k, y in ((0, -half), (-1, half)):
            c = self.to((0, y, 0))
            cap = FreeSection(np.repeat(c[None], K, 0) + (chain[k].pts - c) * 0.02, c, R @ X * 0.05, R @ Z * 0.02)
            if k == 0:
                chain.insert(0, cap)
            else:
                chain.append(cap)
        return [Surface(self.name, [chain], self.mat, self.name, streak=False, decor=[self._glass],
                        shade_blur=0.3)]

    def screen_quad(self):
        """Углы стекла в мире: левый верх, правый верх, правый низ, левый низ."""
        a = self.w / 2 - self.bezel
        b = self.l / 2 - self.bezel
        z = self.d / 2 + 0.02
        return np.array([self.to(q) for q in ((-a, b, z), (a, b, z), (a, -b, z), (-a, -b, z))])

    def screen_point(self, u, v):
        q = self.screen_quad()
        top = q[0] + (q[1] - q[0]) * u
        bottom = q[3] + (q[2] - q[3]) * u
        return top + (bottom - top) * v

    def _glass(self, leaf, p, cam, light):
        import cv2

        from ..brush import Leaf

        normal = np.asarray(self.R, float) @ Z
        if float(-np.dot(normal, cam.view_dir(v3(self.at)[None])[0])) <= 0.02:
            return  # экран отвёрнут от камеры
        dst = cam.xy(self.screen_quad()).astype(np.float32)
        x0, y0 = np.floor(dst.min(0)).astype(int) - 2
        x1, y1 = np.ceil(dst.max(0)).astype(int) + 2
        H, W = leaf.px.shape[:2]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            return
        k = float(cam.scale_at(v3(self.at)))
        r = self.corner * 0.75 * k
        glass = Leaf(x1 - x0, y1 - y0)
        corners = dst - (x0, y0)
        glass.shape([tuple(c) for c in corners], self.glass)
        if self.screen is not None:
            img = self.screen
            h, w = img.shape[:2]
            src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
            M = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
            warped = cv2.warpPerspective(img, M, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA if k < 30 else cv2.INTER_LINEAR)
            glass.px[:] = warped
            glass.s.mark_dirty()
        # Скругление стекла: углы экрана повторяют углы корпуса.
        mask = np.zeros(glass.px.shape[:2], np.uint8)
        pts = np.round(corners).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 255, cv2.LINE_AA)
        if r > 2:
            ero = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(r) | 1, int(r) | 1)))
            mask = cv2.dilate(ero, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(r) | 1, int(r) | 1)))
        glass.px[:] = (glass.px.astype(np.uint16) * mask[:, :, None] // 255).astype(np.uint8)
        glass.s.mark_dirty()
        leaf.stamp(glass, x0, y0)
        # Блик стекла от ключевого света — тонкая косая полоса, гаснет на ярком экране.
        if self.screen is None:
            mid = cam.xy(self.screen_point(0.3, 0.25)[None])[0]
            leaf.glow(*mid, 0.9 * k * self.w, 0.12 * k * self.w, self.mat.sheen, 0.12, -0.6)

    def _shape(self):
        return "box", (self.w / 2, self.l / 2, self.d / 2), 0., self.edge


IRON = Mat("6a6f7c", "474b57", "2e313b", "1b1d25", "0c0d12", bounce="4a5060", sheen="dfe6f2", gloss=0.42, wrap=0.1, name="iron", soft=0.16)
RUBBER = Mat("e8694a", "c2432f", "87292a", "4e1a22", "240c12", bounce="b8503c", sheen="ffd2b8", gloss=0.22, wrap=0.12, name="rubber", soft=0.16)


def _ball(c, r, R, n=11, squash=1.0):
    a = np.linspace(-np.pi / 2, np.pi / 2, n)[1:-1]
    return [Section(c + R @ Z * r * squash * np.sin(q), R @ X * r * np.cos(q), R @ Y * r * np.cos(q)) for q in a]


@dataclass
class Kettlebell(_ContactProp):
    """Гиря. at — середина дужки (там кисть), тело висит по −z. mass — кг: от неё и размер."""

    mass: float = 16.0
    mat: Mat = IRON

    @property
    def r(self):
        return 9.6 * (self.mass / 16.0) ** (1 / 3)

    def surfaces(self):
        R, r = np.asarray(self.R, float), self.r
        c = self.to((0, 0, -r * 1.62))
        body = _ball(c, r, R, 13, 0.96)
        # Дужка: плечи выходят из шара, сверху — прямой хват под ладонь.
        bow = np.array([(-0.40, -0.98), (-0.54, -0.66), (-0.55, -0.30), (-0.42, -0.06), (-0.20, 0.0), (0.20, 0.0), (0.42, -0.06), (0.55, -0.30), (0.54, -0.66), (0.40, -0.98)]) * r
        ax = np.gradient(bow, axis=0)
        arc = [Section(self.to((x, 0, z)), R @ Y * 1.65, np.cross(R @ unit(v3(dx, 0, dz)), R @ Y) * 1.65) for (x, z), (dx, dz) in zip(bow, ax)]
        return [Surface(self.name, [densify(body, 2)], self.mat, self.name, streak=False),
                Surface(f"{self.name}.handle", [densify(arc, 3)], self.mat, self.name, streak=False, joins=((self.name, c + R @ Z * r * 0.9, 4.0),))]

    def _shape(self):
        return "cylinder", (1.65, 1.65, 9.0)


@dataclass
class Ball(_ContactProp):
    """Мяч: at — центр, r — радиус, squash — сплющен по z своей системы (удар, лежит под весом)."""

    r: float = 14.0
    squash: float = 1.0
    mat: Mat = RUBBER

    def surfaces(self):
        R = np.asarray(self.R, float)
        return [Surface(self.name, [densify(_ball(v3(self.at), self.r, R, 15, self.squash), 2)], self.mat, self.name, streak=False, decor=[self._seams])]

    def _seams(self, leaf, p, cam, light):
        k = float(cam.scale_at(v3(self.at)))
        for ax in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            a = np.linspace(0, 2 * np.pi, 49)
            e1, e2 = (v3(*np.roll(ax, 1)), v3(*np.roll(ax, 2)))
            pts = [self.to((e1 * np.cos(q) + e2 * np.sin(q)) * self.r * 1.003 * (1, 1, self.squash)) for q in a]
            surface_line(leaf, p, cam, pts, p.surf.mat.deep, max(0.8, 0.35 * k), 0.75, tin=0.05, tout=0.05, tol=0.8)

    def _shape(self):
        return "cylinder", (self.r, self.r, self.r)
