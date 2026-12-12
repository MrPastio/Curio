"""Предметы: те же поверхности из сечений, что и у тела, плюс поле расстояния sdf(P) → см до
поверхности (минус — внутри). По sdf кисть сжимает пальцы до касания (Hand.grasp), а проверки
(check.py) ловят пальцы внутри предмета и «хват воздуха».

Положение — at (точка в мире) и R (поворот 3×3, столбцы — оси предмета). Анимация — просто
новые at/R в каждом кадре; предмет в руке едет за кистью через attach().
"""

from dataclasses import dataclass, field

import numpy as np

from .geom import X, Y, Z, unit, v3
from .look import Mat, brush_line, surface_line
from .volume import Section, Surface, densify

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


@dataclass
class Bundle(Prop):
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

    def sdf(self, P):
        q = self.local(P) / np.array(self.size)
        return (np.linalg.norm(q, axis=1) - 1.0) * min(self.size)

    def side(self, s):
        """Точка и нормаль на боку свёртка (s=+1 — по +x) — куда класть ладонь."""
        R = np.asarray(self.R, float)
        return self.to((s * self.size[0] * 0.92, 0, -self.size[2] * 0.15)), R @ X * s

    def bottom(self, s, back=0.0):
        R = np.asarray(self.R, float)
        return self.to((s * self.size[0] * 0.45, back, -self.size[2] * 0.95)), -(R @ Z)


@dataclass
class Bench(Prop):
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

    def sdf(self, P):
        q = self.local(P) - np.array([0, 0, self.height - self.thick / 2])
        d = np.abs(q) - np.array([self.length / 2, self.width / 2, self.thick / 2])
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)

    def seat_z(self):
        return self.at[2] + self.height


@dataclass
class Cup(Prop):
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

    def sdf(self, P):
        q = self.local(P)
        dr = np.linalg.norm(q[:, :2], axis=1) - self.r
        dz = np.abs(q[:, 2] - self.h / 2) - self.h / 2
        d = np.stack([dr, dz], 1)
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)
