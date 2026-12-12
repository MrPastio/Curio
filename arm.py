"""Двухзвенная рука для рисованных поз.

Сначала ставим пальцы на предмет, потом ищем запястье и локоть.
Рисунок ткани, кистей и порядок перекрытий задаёт художник сцены.
"""

from dataclasses import dataclass
from math import atan2, cos, dist, sin, sqrt

Point = tuple[float, float]


def wrist_at(target: Point, contact: Point, angle=0, scale=1, mirror=1) -> Point:
    """Поместить точку кисти contact на цель. Ось кисти от запястья вправо."""
    x = scale * mirror * contact[0]
    y = scale * contact[1]
    return (
        target[0] - x * cos(angle) + y * sin(angle),
        target[1] - x * sin(angle) - y * cos(angle),
    )


@dataclass(frozen=True)
class Arm:
    shoulder: Point
    elbow: Point
    wrist: Point

    @classmethod
    def reach(cls, shoulder: Point, wrist: Point, upper: float, lower: float, bend=1):
        """Пересечение окружностей в плоскости рисунка. Длины заданы в проекции.

        bend=1 даёт локоть ниже горизонтальной руки, тянущейся вправо.
        За пределами досягаемости запрещено растягивать руку незаметно.
        """
        length = dist(shoulder, wrist)
        if bend not in (-1, 1) or min(upper, lower, length) <= 0:
            raise ValueError("Нужны длины > 0 и сторона сгиба ±1")
        if not abs(upper - lower) <= length <= upper + lower:
            raise ValueError("Кисть вне досягаемости, измени позу плеча")
        x, y = shoulder
        ux, uy = (wrist[0] - x) / length, (wrist[1] - y) / length
        along = (upper * upper - lower * lower + length * length) / (2 * length)
        offset = bend * sqrt(max(0, upper * upper - along * along))
        return cls(
            shoulder,
            (x + ux * along - uy * offset, y + uy * along + ux * offset),
            wrist,
        )

    def axes(self):
        """Начало, угол от вертикали вниз и длина каждого участка рукава."""
        for a, b in ((self.shoulder, self.elbow), (self.elbow, self.wrist)):
            yield a, atan2(a[0] - b[0], b[1] - a[1]), dist(a, b)
