"""Походка для рисованного персонажа.

Шаги задают время. В целые моменты новая нога касается земли, в чётные — левая.
Точки в сантиметрах (вправо, вперёд, вверх). Проекцию и костюм выбирает сцена.
"""

from dataclasses import dataclass
from math import cos, dist, floor, pi, sin, sqrt

from .core import ramp

Point = tuple[float, float, float]


@dataclass(frozen=True)
class Side:
    hip: Point
    knee: Point
    ankle: Point
    pitch: float
    shoulder: Point
    elbow: Point
    wrist: Point

    def sole(self, forward, right=0):
        """Отрезок подошвы от пятки (-7 см) до носка (16 см)."""
        x, z, h = self.ankle
        c, s = cos(self.pitch), sin(self.pitch)
        return x + right, z + forward * c - 8 * s, h - forward * s - 8 * c


def knee(hip: Point, ankle: Point) -> Point:
    """Пересечение двух сфер радиуса 44 см в плоскости шага."""
    length = dist(hip, ankle)
    if not 0 < length <= 88:
        raise ValueError(f"Недостижимая длина ноги {length:.2f} см")
    x, z, h = hip
    a, b, c = ankle
    # Вперёд, перпендикулярно бедру-лодыжке.
    k = sqrt((44**2 - 0.25 * length**2) / ((h - c) ** 2 + (b - z) ** 2))
    return (x + a) * 0.5, (z + b) * 0.5 + k * (h - c), (h + c) * 0.5 + k * (b - z)


@dataclass(frozen=True)
class Walk:
    """Спокойный шаг взрослого. step — расстояние между соседними следами."""

    step: float = 60

    def __post_init__(self):
        if not 35 <= self.step <= 64:
            raise ValueError("Шаг этого скелета от 35 до 64 см")

    def print_at(self, i: int) -> Point:
        """Точка под лодыжкой в момент постановки ноги."""
        return (7 if i % 2 else -7), i * self.step, 0

    def side(self, u: float, side: int) -> Side:
        if side not in (-1, 1):
            raise ValueError("Сторона -1 или 1")
        i = floor((u - (side == 1)) / 2) * 2 + (side == 1)
        p = u - i
        wave = pi * p
        # До переноса веса опора всей подошвой. Затем перекат вокруг носка.
        swing = ramp(p, 1.17, 2)
        pitch = 0.92 * ramp(p, 0.83, 1.34) * (1 - ramp(p, 1.34, 1.91))
        clearance = 10 * sin(pi * swing) ** 0.85
        x, z, _ = self.print_at(i)
        ankle = (
            x + side * 2.7 * sin(pi * swing),
            z + 2 * self.step * swing + 16 * (1 - cos(pitch)) + 8 * sin(pitch),
            8 * cos(pitch) + 16 * sin(pitch) + clearance,
        )
        weight = sin(wave - 0.12)
        up = sin(wave - 0.19) ** 2
        center = (u - 0.5) * self.step
        turn = cos(wave)
        hip = (
            side * (9 + 3.1 * weight),
            center + 2.7 * turn,
            88 + 4.4 * up + 0.9 * weight,
        )
        shoulder = (
            side * (19.5 + 3.5 * weight),
            center + 5 - 3.8 * turn,
            140 + 3.6 * up - 1.2 * weight,
        )
        arm = -0.11 - 0.335 * cos(wave - 0.24)
        bend = 0.29 - 0.14 * cos(wave - 0.43)

        def joint(origin, angle, length, out):
            x, z, h = origin
            d = sqrt(length * length - out * out)
            return x + side * out, z + d * sin(angle), h - d * cos(angle)

        elbow = joint(shoulder, arm, 31, 5)
        wrist = joint(elbow, arm + bend, 26, 2 + 1.6 * turn)
        return Side(hip, knee(hip, ankle), ankle, pitch, shoulder, elbow, wrist)
