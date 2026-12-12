"""Геометрия фигуры: векторы, повороты, камера.

Мир в сантиметрах, как в curio.walk: x вправо, y вперёд (куда смотрит фигура), z вверх.
Экран в пикселях кадра 1920×1080: u вправо, v вниз. Камера даёт ещё глубину и масштаб k —
сколько пикселей в одном сантиметре на этой глубине (толщина линий, размеры деталей).
"""

from dataclasses import dataclass, field
from math import atan2, cos, radians, sin, tan

import numpy as np

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])


def v3(*a):
    if len(a) == 1:
        return np.asarray(a[0], np.float64).reshape(3)
    return np.array(a, np.float64)


def unit(v, fallback=None):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    if n < 1e-12:
        if fallback is None:
            raise ValueError("Нулевой вектор нельзя нормировать")
        return np.asarray(fallback, np.float64)
    return v / n


def rot(axis, angle):
    """Поворот на angle радиан вокруг оси (Родриг). Правый винт."""
    a = unit(axis)
    x, y, z = a
    c, s = cos(angle), sin(angle)
    C = 1 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def rx(deg):
    return rot(X, radians(deg))


def ry(deg):
    return rot(Y, radians(deg))


def rz(deg):
    return rot(Z, radians(deg))


def aim(a, b):
    """Кратчайший поворот, переводящий направление a в направление b."""
    a, b = unit(a), unit(b)
    c = float(np.dot(a, b))
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        side = np.cross(a, X)
        if np.linalg.norm(side) < 1e-6:
            side = np.cross(a, Y)
        return rot(side, np.pi)
    return rot(np.cross(a, b), np.arccos(np.clip(c, -1, 1)))


def frame(x=None, y=None, z=None):
    """Правый ортонормированный базис по двум осям (третья — векторным произведением).
    Вторая заданная ось подправляется, чтобы быть перпендикулярной первой."""
    if x is not None and y is not None:
        x = unit(x)
        y = unit(y - x * np.dot(x, y))
        return np.column_stack([x, y, np.cross(x, y)])
    if y is not None and z is not None:
        y = unit(y)
        z = unit(z - y * np.dot(y, z))
        return np.column_stack([np.cross(y, z), y, z])
    if x is not None and z is not None:
        z = unit(z)
        x = unit(x - z * np.dot(z, x))
        return np.column_stack([x, np.cross(z, x), z])
    raise ValueError("Нужны две оси")


def angle_between(a, b):
    a, b = unit(a), unit(b)
    return float(np.arccos(np.clip(np.dot(a, b), -1, 1)))


def signed_angle(a, b, axis):
    """Угол от a к b вокруг оси axis (радианы, правый винт)."""
    axis = unit(axis)
    a = a - axis * np.dot(a, axis)
    b = b - axis * np.dot(b, axis)
    return float(atan2(np.dot(np.cross(a, b), axis), np.dot(a, b)))


def ortho_part(v, axis):
    """Часть вектора, перпендикулярная оси."""
    axis = unit(axis)
    return v - axis * np.dot(v, axis)


@dataclass
class Camera:
    """Камера с перспективой (lens — фокусное расстояние в мм на кадре 36 мм) или ортографией
    (ortho — пикселей в сантиметре; для листов модели). roll — завал горизонта в градусах."""

    pos: tuple = (0.0, -400.0, 120.0)
    target: tuple = (0.0, 0.0, 100.0)
    lens: float = 50.0
    size: tuple = (1920, 1080)
    roll: float = 0.0
    ortho: float = 0.0
    shift: tuple = (0.0, 0.0)
    _basis: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        p = v3(self.pos)
        fwd = unit(v3(self.target) - p)
        right = np.cross(fwd, Z)
        if np.linalg.norm(right) < 1e-9:
            right = X.copy()
        right = unit(right)
        down = np.cross(fwd, right)
        if self.roll:
            r = rot(fwd, radians(self.roll))
            right, down = r @ right, r @ down
        self._basis = np.stack([right, down, fwd])
        self.f = self.size[0] * self.lens / 36.0

    @property
    def right(self):
        return self._basis[0]

    @property
    def down(self):
        return self._basis[1]

    @property
    def forward(self):
        return self._basis[2]

    @property
    def center(self):
        return (self.size[0] / 2 + self.shift[0], self.size[1] / 2 + self.shift[1])

    def cam(self, P):
        """Точки в координатах камеры: (вправо, вниз, вглубь)."""
        P = np.asarray(P, np.float64)
        return (P - v3(self.pos)) @ self._basis.T

    def project(self, P):
        """(…, 3) → экран (…, 2), глубина (…), масштаб k (…) пикс/см."""
        C = self.cam(P)
        cx, cy = self.center
        d = C[..., 2]
        if self.ortho:
            k = np.full(d.shape, float(self.ortho))
        else:
            if np.any(d <= 1e-3):
                raise ValueError("Точка за камерой или в её плоскости")
            k = self.f / d
        uv = np.stack([cx + C[..., 0] * k, cy + C[..., 1] * k], axis=-1)
        return uv, d, k

    def xy(self, P):
        return self.project(P)[0]

    def view_dir(self, P):
        """Единичные направления от камеры к точкам (для ортографии — одна ось)."""
        P = np.asarray(P, np.float64)
        if self.ortho:
            return np.broadcast_to(self.forward, P.shape).copy()
        d = P - v3(self.pos)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def ray(self, uv):
        """Луч через точку экрана: начало и направление в мире."""
        cx, cy = self.center
        u, v = uv
        if self.ortho:
            o = v3(self.pos) + self.right * (u - cx) / self.ortho + self.down * (v - cy) / self.ortho
            return o, self.forward.copy()
        d = self.forward * self.f + self.right * (u - cx) + self.down * (v - cy)
        return v3(self.pos), unit(d)

    def screen_dir(self, P, d):
        """Экранное направление (единичное) мирового вектора d, приложенного в точке P."""
        a = self.xy(P)
        b = self.xy(v3(P) + unit(d) * 5.0)
        return unit(b - a, fallback=(0.0, -1.0))

    def scale_at(self, P):
        return float(self.project(v3(P))[2])

    def fov(self):
        return 2 * atan2(self.size[0] / 2, self.f)


def lens_for(width_cm, distance_cm, frame_w=1920):
    """Объектив, при котором предмет шириной width_cm на расстоянии distance занимает весь кадр."""
    return 36.0 * distance_cm / width_cm


def orbit(target, distance, azimuth, elevation, lens=50.0, size=(1920, 1080), roll=0.0, shift=(0, 0)):
    """Камера на сфере вокруг цели. Фигура смотрит на +y, поэтому азимут 0 — камера спереди
    (на +y), 90 — справа от фигуры (+x), 180 — со спины. Высота — угол над горизонтом."""
    t = v3(target)
    a, e = radians(azimuth), radians(elevation)
    pos = t + distance * np.array([sin(a) * cos(e), cos(a) * cos(e), sin(e)])
    return Camera(tuple(pos), tuple(t), lens, size, roll, shift=shift)


def tan_deg(d):
    return tan(radians(d))
