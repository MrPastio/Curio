"""Растр по сетке: глубина и нормали поверхностей в узлах регулярной сетки экрана.

Цепочка сечений — это трубка; между соседними сечениями поверхность линейчатая (точки одного
угла соединены прямыми). Здесь она честно бьётся на треугольники, и глубина в узле сетки — это
глубина ближнего треугольника, линейно интерполированная (z-буфер в curio._native). Модель одна для всех звеньев, поэтому
поле глубины непрерывно: граница «кто впереди» и терминатор идут гладкой кривой, без ступенек
на стыках звеньев.

Сетка задаётся (x0, y0, s, nx, ny): узел (i, j) лежит в (x0 + i·s, y0 + j·s).
"""

from dataclasses import dataclass

import numpy as np

from .. import _native


@dataclass
class Mesh:
    uv: np.ndarray  # (V, 2) экран
    d: np.ndarray  # (V,) глубина, см
    n: np.ndarray  # (V, 3) нормаль в мире
    tri: np.ndarray  # (T, 3) индексы вершин
    lo: np.ndarray  # (T, 2) рамка треугольника
    hi: np.ndarray

    @staticmethod
    def build(uv, d, n, tri):
        T = uv[tri]
        return Mesh(uv, d, n, tri, T.min(axis=1), T.max(axis=1))


def chain_mesh(cp, bias=0.0):
    """Сетка трубки из проекции цепочки (ChainProj): бока + торцевые веера."""
    S, N = cp.depth.shape
    uv = cp.uv.reshape(-1, 2)
    d = cp.depth.reshape(-1) + bias
    n = cp.n3.reshape(-1, 3)
    tris = []
    if S > 1:
        i = np.arange(S - 1)[:, None]
        j = np.arange(N)[None, :]
        a = i * N + j
        b = i * N + (j + 1) % N
        c = (i + 1) * N + j
        e = (i + 1) * N + (j + 1) % N
        tris.append(np.stack([a, b, c], -1).reshape(-1, 3))
        tris.append(np.stack([b, e, c], -1).reshape(-1, 3))
    # Торцы: веер к центру сечения, нормаль — вдоль оси наружу.
    uv_x, d_x, n_x = [uv], [d], [n]
    base = len(uv)
    ends = [(0, 1)] if S == 1 else [(0, 1), (S - 1, S - 2)]
    for k, (s, s2) in enumerate(ends):
        ax = cp.p3[s].mean(axis=0) - cp.p3[s2].mean(axis=0) if S > 1 else np.array([0.0, 0.0, 1.0])
        L = np.linalg.norm(ax)
        ax = ax / L if L > 1e-9 else np.array([0.0, 0.0, 1.0])
        uv_x.append(cp.c2[s][None])
        d_x.append(np.array([cp.cd[s] + bias]))
        n_x.append(ax[None])
        ctr = base + k
        j = np.arange(N)
        tris.append(np.stack([s * N + j, s * N + (j + 1) % N, np.full(N, ctr)], -1))
    uv = np.vstack(uv_x)
    d = np.concatenate(d_x)
    n = np.vstack(n_x)
    return Mesh.build(uv, d, n, np.vstack(tris).astype(np.int64))


def rasterize(meshes, grid, want_normal=False):
    """Ближайший слой сеток в узлах сетки: глубина (ny, nx) с inf вне сеток; при want_normal —
    ещё нормаль (ny, nx, 3), интерполированная по вершинам ближнего треугольника.
    Считает curio._native: z-буфер с тем же порядком обхода, результат — до бита как у прежней версии."""
    return _native.rasterize([(m.uv, m.d, m.n, m.tri) for m in meshes], tuple(grid), want_normal)


def grid_over(bounds, step, pad=1.0):
    minx, miny, maxx, maxy = bounds
    x0, y0 = minx - pad * step, miny - pad * step
    nx = int(np.ceil((maxx - x0) / step)) + 2
    ny = int(np.ceil((maxy - y0) / step)) + 2
    return (x0, y0, step, nx, ny)


def fill_nearest(f, valid):
    """Значения вне valid — из ближайшего валидного узла (чтобы край сетки не рисовал ложных границ).
    Ближайший — по фаске 5×5, как cv2.distanceTransformWithLabels."""
    if valid.all() or not valid.any():
        return f
    idx = _native.nearest_valid(np.ascontiguousarray(valid, bool))
    flat = f.reshape((-1,) + f.shape[2:])
    return flat[idx]
