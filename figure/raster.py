"""Растр по сетке: глубина и нормали поверхностей в узлах регулярной сетки экрана.

Цепочка сечений — это трубка; между соседними сечениями поверхность линейчатая (точки одного
угла соединены прямыми). Здесь она честно бьётся на треугольники, и глубина в узле сетки — это
глубина ближнего треугольника, линейно интерполированная. Модель одна для всех звеньев, поэтому
поле глубины непрерывно: граница «кто впереди» и терминатор идут гладкой кривой, без ступенек
на стыках звеньев. Всё векторизовано: треугольники разом, без цикла по ним.

Сетка задаётся (x0, y0, s, nx, ny): узел (i, j) лежит в (x0 + i·s, y0 + j·s).
"""

from dataclasses import dataclass

import numpy as np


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
    ещё нормаль (ny, nx, 3), интерполированная по вершинам ближнего треугольника."""
    x0, y0, s, nx, ny = grid
    depth = np.full(ny * nx, np.inf)
    nrm = np.zeros((ny * nx, 3)) if want_normal else None
    if not meshes:
        return depth.reshape(ny, nx), (nrm.reshape(ny, nx, 3) if want_normal else None)
    xmax, ymax = x0 + (nx - 1) * s, y0 + (ny - 1) * s
    P_all, D_all, N_all = [], [], []
    for m in meshes:
        keep = (m.hi[:, 0] >= x0) & (m.lo[:, 0] <= xmax) & (m.hi[:, 1] >= y0) & (m.lo[:, 1] <= ymax)
        if not keep.any():
            continue
        tri = m.tri[keep]
        lo, hi = m.lo[keep], m.hi[keep]
        i0 = np.clip(np.ceil((lo[:, 0] - x0) / s), 0, nx).astype(np.int64)
        i1 = np.clip(np.floor((hi[:, 0] - x0) / s), -1, nx - 1).astype(np.int64)
        j0 = np.clip(np.ceil((lo[:, 1] - y0) / s), 0, ny).astype(np.int64)
        j1 = np.clip(np.floor((hi[:, 1] - y0) / s), -1, ny - 1).astype(np.int64)
        ni = np.maximum(0, i1 - i0 + 1)
        nj = np.maximum(0, j1 - j0 + 1)
        cnt = ni * nj
        ok = cnt > 0
        if not ok.any():
            continue
        tri, i0, j0, ni, cnt = tri[ok], i0[ok], j0[ok], ni[ok], cnt[ok]
        t_idx = np.repeat(np.arange(len(tri)), cnt)
        start = np.cumsum(cnt) - cnt
        k = np.arange(int(cnt.sum())) - np.repeat(start, cnt)
        ii = i0[t_idx] + k % ni[t_idx]
        jj = j0[t_idx] + k // ni[t_idx]
        px = x0 + ii * s
        py = y0 + jj * s
        A = m.uv[tri[t_idx, 0]]
        B = m.uv[tri[t_idx, 1]]
        C = m.uv[tri[t_idx, 2]]
        v0x, v0y = B[:, 0] - A[:, 0], B[:, 1] - A[:, 1]
        v1x, v1y = C[:, 0] - A[:, 0], C[:, 1] - A[:, 1]
        v2x, v2y = px - A[:, 0], py - A[:, 1]
        den = v0x * v1y - v1x * v0y
        good = np.abs(den) > 1e-12
        den = np.where(good, den, 1.0)
        l1 = (v2x * v1y - v1x * v2y) / den
        l2 = (v0x * v2y - v2x * v0y) / den
        l0 = 1.0 - l1 - l2
        e = -1e-6
        ins = good & (l0 >= e) & (l1 >= e) & (l2 >= e)
        if not ins.any():
            continue
        t_idx, l0, l1, l2 = t_idx[ins], l0[ins], l1[ins], l2[ins]
        pix = (jj * nx + ii)[ins]
        T = tri[t_idx]
        d = l0 * m.d[T[:, 0]] + l1 * m.d[T[:, 1]] + l2 * m.d[T[:, 2]]
        P_all.append(pix)
        D_all.append(d)
        if want_normal:
            N_all.append(l0[:, None] * m.n[T[:, 0]] + l1[:, None] * m.n[T[:, 1]] + l2[:, None] * m.n[T[:, 2]])
    if not P_all:
        return depth.reshape(ny, nx), (nrm.reshape(ny, nx, 3) if want_normal else None)
    pix = np.concatenate(P_all)
    d = np.concatenate(D_all)
    order = np.lexsort((d, pix))
    pu, first = np.unique(pix[order], return_index=True)
    win = order[first]
    depth[pu] = d[win]
    if want_normal:
        nn = np.vstack(N_all)[win]
        nn /= np.maximum(1e-9, np.linalg.norm(nn, axis=1, keepdims=True))
        nrm[pu] = nn
        nrm = nrm.reshape(ny, nx, 3)
    return depth.reshape(ny, nx), nrm


def grid_over(bounds, step, pad=1.0):
    minx, miny, maxx, maxy = bounds
    x0, y0 = minx - pad * step, miny - pad * step
    nx = int(np.ceil((maxx - x0) / step)) + 2
    ny = int(np.ceil((maxy - y0) / step)) + 2
    return (x0, y0, step, nx, ny)


def fill_nearest(f, valid):
    """Значения вне valid — из ближайшего валидного узла (чтобы край сетки не рисовал ложных границ)."""
    import cv2

    if valid.all() or not valid.any():
        return f
    inv = (~valid).astype(np.uint8)
    _, lab = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    src = np.argwhere(valid)
    # метка каждого валидного пикселя → его координаты
    lab_of_src = lab[valid]
    table = np.zeros((lab.max() + 1, 2), np.int64)
    table[lab_of_src] = src
    yx = table[lab]
    return f[yx[..., 0], yx[..., 1]]
