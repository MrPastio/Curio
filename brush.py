"""Общий холст Cairo для рисованной анимации. Пример в README движка.

Здесь общие кисти, листы и их композиция; дизайн персонажей, декорации и постановка — в проекте.
"""

from contextlib import contextmanager
from functools import lru_cache
from math import hypot, pi

import cairocffi as cr
import cv2
import numpy as np

from .ink import stroke_poly, svg
from .post import text_mask


@lru_cache(1024)
def rgb(h):
    return tuple(i / 255 for i in bytes.fromhex(h))


def grad(x, y, u, v, *colors):
    """Цвета RRGGBB[AA] или пары (позиция от 0 до 1, цвет)."""
    if len(colors) < 2:
        raise ValueError("Для градиента нужно хотя бы два цвета")
    g = cr.LinearGradient(x, y, u, v)
    for i, c in enumerate(colors):
        t, c = (i / (len(colors) - 1), c) if isinstance(c, str) else c
        g.add_color_stop_rgba(t, *rgb(c[:6]), int(c[6:] or "ff", 16) / 255)
    return g


@lru_cache(1024)
def paths(q):
    return tuple(a.tolist() for a in svg(q, step=2))


@lru_cache(512)
def stroke(q, w):
    return [
        l.tolist()
        for a in paths(q)
        for l in stroke_poly(a, w, tin=0.33, tout=0.52, cap=False)
    ]


class Leaf:
    """Прозрачный лист. px — uint8 BGRA с предумноженной альфой (little-endian).
    base копируется. Контуры — SVG-пути curio.ink или списки пар (x, y).
    """

    def __init__(self, w=1920, h=1080, base=None):
        if base is not None and (
            base.ndim != 3 or base.shape[2] != 4 or base.dtype != np.uint8
        ):
            raise ValueError("base должен быть массивом uint8 высота × ширина × 4")
        self.px = np.zeros((h, w, 4), np.uint8) if base is None else base.copy()
        h, w = self.px.shape[:2]
        self.s = cr.ImageSurface.create_for_data(self.px, cr.FORMAT_ARGB32, w, h)
        self.c = cr.Context(self.s)
        self.c.set_line_cap(cr.LINE_CAP_ROUND)
        self.c.set_line_join(cr.LINE_JOIN_ROUND)

    @contextmanager
    def at(self, x=0, y=0, z=1, r=0, sy=None):
        """Локальное начало, поворот в радианах, масштаб по X и Y."""
        c = self.c
        c.save()
        try:
            c.translate(x, y)
            c.rotate(r)
            c.scale(z, z if sy is None else sy)
            yield
        finally:
            c.restore()

    def stamp(self, leaf, x=0, y=0, a=1):
        """Положить готовый лист в локальных координатах по левому верхнему углу."""
        with self.c:
            self.c.set_source_surface(leaf.s, x, y)
            self.c.paint_with_alpha(a)

    def trace(self, q):
        c = self.c
        if isinstance(q, str):
            if q.startswith("M"):
                for line in paths(q):
                    self.trace(line)
            else:
                raise ValueError(q)
        else:
            c.move_to(*q[0])
            for p in q[1:]:
                c.line_to(*p)

    @contextmanager
    def clip(self, q):
        with self.c:
            self.trace(q)
            self.c.clip()
            yield

    def pigment(self, col, a=1):
        if isinstance(col, str):
            self.c.set_source_rgba(*rgb(col), a)
        elif a != 1 and isinstance(col, cr.LinearGradient):
            faded = cr.LinearGradient(*col.get_linear_points())
            for stop, red, green, blue, alpha in col.get_color_stops():
                faded.add_color_stop_rgba(stop, red, green, blue, alpha * a)
            self.c.set_source(faded)
        else:
            self.c.set_source(col)

    def shape(self, q, col, a=1):
        self.trace(q)
        self.pigment(col, a)
        self.c.fill()

    def line(self, q, col, w=1, a=1):
        self.trace(q)
        self.pigment(col, a)
        self.c.set_line_width(w)
        self.c.stroke()

    def ink(self, q, col, w=1, a=1):
        if isinstance(q, str):
            for l in stroke(q, w):
                self.shape(l, col, a)
        else:
            v = stroke_poly(q, w, tin=0.34, tout=0.52, cap=False)
            for poly in v:
                self.shape(poly.tolist(), col, a)

    def dot(self, x, y, rx, ry, col, a=1, r=0):
        with self.at(x, y, rx, r, ry):
            self.c.arc(0, 0, 1, 0, 2 * pi)
            self.pigment(col, a)
            self.c.fill()

    def glow(self, x, y, rx, ry, col, a=1, r=0):
        with self.at(x, y, rx, r, ry):
            g = cr.RadialGradient(0, 0, 0, 0, 0, 1)
            for u, v in ((0, 1), (0.4, 0.69), (0.78, 0.15), (1, 0)):
                g.add_color_stop_rgba(u, *rgb(col), a * v)
            self.c.rectangle(-1, -1, 2, 2)
            self.c.set_source(g)
            self.c.fill()

    def mark(self, x, y, u, v, w, col, a=1):
        dx, dy = u - x, v - y
        k = w * 0.5 / max(0.01, hypot(dx, dy))
        self.shape(
            [
                (x, y),
                (x + 0.37 * dx - dy * k, y + 0.37 * dy + dx * k),
                (u, v),
                (x + 0.43 * dx + dy * k, y + 0.43 * dy - dx * k),
            ],
            col,
            a,
        )

    def hair(self, x, y, u, v, dx, dy, w, col, a=1):
        length = max(0.01, hypot(x - u, y - v))
        ox = (y - v) / length * w * 0.68
        oy = (u - x) / length * w * 0.68
        mx = (x + u) / 2 + dx
        my = (y + v) / 2 + dy
        c = self.c
        c.move_to(x, y)
        c.curve_to(x * 0.5 + 0.5 * mx, y * 0.5 + 0.5 * my, mx - ox, my - oy, u, v)
        c.curve_to(
            mx + ox, my + oy, x * 0.5 + 0.5 * mx + ox, y * 0.5 + 0.5 * my + oy, x, y
        )
        self.pigment(col, a)
        c.fill()

    def sign(self, x, y, size, ink, a=1):
        self.label("MrPastio", x, y, size, ink, a, "Caveat[wght].ttf")

    def label(self, text, x, y, size, ink, a=1, font="SofiaSans[wght].ttf"):
        """Общая надпись для реквизита и реплик. Якорь в центре."""
        surf, w, h = _letters(text, size, font)
        self.pigment(ink, a)
        self.c.mask_surface(surf, x - w / 2, y - h / 2)


@lru_cache(96)
def _letters(text, size, font):
    m = text_mask(text, size, font)
    h, w = m.shape
    data = np.zeros((h, (w + 3) // 4 * 4), np.uint8)
    data[:, :w] = m * 255
    return cr.ImageSurface.create_for_data(data, cr.FORMAT_A8, w, h), w, h


def over(back, front):
    """Фон и передний план в формате Leaf.px, включая полупрозрачные листы."""
    m = cv2.merge([255 - front[:, :, 3]] * 4)
    return cv2.add(cv2.multiply(back, m, scale=1 / 255), front)


def pan(img, x, y, z, angle=0, size=(1920, 1080)):
    """Камера с центром (x,y) на листе. Угол в градусах, size = (ширина, высота)."""
    m = cv2.getRotationMatrix2D((x, y), angle, z)
    m[:, 2] += (size[0] / 2 - x, size[1] / 2 - y)
    return cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR)
