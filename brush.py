"""Общий холст для рисованной анимации. Пример в README движка.

Здесь общие кисти, листы и их композиция; дизайн персонажей, декорации и постановка — в проекте.
Рисует ядро `curio._native` (cairo из Rust); `Leaf.s` и `Leaf.c` — те же поверхность и контекст
в виде объектов cairocffi, для своих операций cairo поверх кистей.
"""

from contextlib import contextmanager
from functools import lru_cache

import cairocffi as cr
import numpy as np

from . import _native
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


def _paint(col):
    """Цвет RRGGBB как есть, узор cairocffi — адресом для ядра."""
    if isinstance(col, str):
        return col
    if isinstance(col, cr.Pattern):
        return int(cr.ffi.cast("uintptr_t", col._pointer))
    raise TypeError(f"цвет — строка RRGGBB или узор cairo, а не {type(col).__name__}")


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
        self._n = _native.Leaf(self.px)
        self._s = self._c = None

    @property
    def s(self):
        """Поверхность cairocffi (та же память, что px)."""
        if self._s is None:
            p = cr.ffi.cast("cairo_surface_t *", self._n.surface_ptr)
            self._s = cr.Surface._from_pointer(p, incref=True)
        return self._s

    @property
    def c(self):
        """Контекст cairocffi (то же состояние, что у кистей)."""
        if self._c is None:
            p = cr.ffi.cast("cairo_t *", self._n.context_ptr)
            self._c = cr.Context._from_pointer(p, incref=True)
        return self._c

    @contextmanager
    def at(self, x=0, y=0, z=1, r=0, sy=None):
        """Локальное начало, поворот в радианах, масштаб по X и Y."""
        self._n.push(x, y, z, r, z if sy is None else sy)
        try:
            yield
        finally:
            self._n.pop()

    def stamp(self, leaf, x=0, y=0, a=1):
        """Положить готовый лист в локальных координатах по левому верхнему углу."""
        self._n.stamp(leaf._n, x, y, a)

    def trace(self, q):
        self._n.trace(q)

    @contextmanager
    def clip(self, q):
        self._n.clip_push(q)
        try:
            yield
        finally:
            self._n.pop()

    def pigment(self, col, a=1):
        self._n.pigment(_paint(col), a)

    def shape(self, q, col, a=1):
        self._n.shape(q, _paint(col), a)

    def line(self, q, col, w=1, a=1):
        self._n.line(q, _paint(col), w, a)

    def ink(self, q, col, w=1, a=1):
        self._n.ink(q, _paint(col), w, a)

    def dot(self, x, y, rx, ry, col, a=1, r=0):
        self._n.dot(x, y, rx, ry, _paint(col), a, r)

    def glow(self, x, y, rx, ry, col, a=1, r=0):
        self._n.glow(x, y, rx, ry, col, a, r)

    def mark(self, x, y, u, v, w, col, a=1):
        self._n.mark(x, y, u, v, w, _paint(col), a)

    def hair(self, x, y, u, v, dx, dy, w, col, a=1):
        self._n.hair(x, y, u, v, dx, dy, w, _paint(col), a)

    def sign(self, x, y, size, ink, a=1):
        self.label("MrPastio", x, y, size, ink, a, "Caveat[wght].ttf")

    def label(self, text, x, y, size, ink, a=1, font="SofiaSans[wght].ttf"):
        """Общая надпись для реквизита и реплик. Якорь в центре."""
        m, w, h = _letters(text, size, font)
        self._n.mask_a8(m, x - w / 2, y - h / 2, _paint(ink), a)


@lru_cache(96)
def _letters(text, size, font):
    """Маска надписи uint8 и её ширина и высота."""
    m = (text_mask(text, size, font) * 255).astype(np.uint8)
    m.flags.writeable = False
    h, w = m.shape
    return m, w, h


def over(back, front):
    """Фон и передний план в формате Leaf.px, включая полупрозрачные листы."""
    return _native.over_u8(back, front)


def pan(img, x, y, z, angle=0, size=(1920, 1080)):
    """Камера с центром (x,y) на листе. Угол в градусах, size = (ширина, высота)."""
    m = _native.pan_matrix(x, y, z, angle, size[0], size[1])
    return _native.warp_affine(img, m, size[0], size[1])
