"""Сборка кадра: поверхности фигур и предметов → видимость → рисунок на листе curio.brush.Leaf."""

from . import look, visible


def solve(surfaces, cam):
    """Проекции с видимыми областями (без рисования) — для проверок и своих приёмов сцены."""
    projs = visible.project(surfaces, cam)
    visible.solve(projs)
    names = {p.surf.name: i for i, p in enumerate(projs)}
    for p in projs:
        p.join_px = []
        for other, point, radius in p.surf.joins:
            if other in names:
                uv, d, k = cam.project(point)
                p.join_px.append((uv, float(radius * k), names[other]))
    return projs


def draw(leaf, surfaces, cam, light):
    projs = solve(surfaces, cam)
    look.paint(leaf, projs, cam, light)
    return projs
