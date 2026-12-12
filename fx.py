"""Атмосфера: снег, пар дыхания, звёзды, искры. Всё детерминировано от времени t."""
import math
import numpy as np
import cv2

from .core import blur, tile_noise, clamp01, smooth


class Snow:
    """Падающий снег слоями глубины. depth 0 — у камеры (крупно, размыто), 1 — далеко."""

    def __init__(self, n=400, box=(0, 0, 1920, 1080), seed=1, speed=60.0, drift=12.0, size=(1.2, 9.0)):
        rs = np.random.default_rng(seed)
        self.box = box
        self.d = rs.random(n) ** 1.6          # больше дальних
        self.x0 = rs.uniform(box[0], box[2], n)
        self.y0 = rs.uniform(box[1], box[3], n)
        self.ph = rs.uniform(0, 6.28, n)
        self.fr = rs.uniform(0.15, 0.45, n)
        self.speed, self.drift, self.size = speed, drift, size

    def pos(self, t, cam_dx=0.0):
        x0, y0, x1, y1 = self.box
        near = 1 - self.d
        v = self.speed * (0.35 + 0.9 * near)
        y = y0 + (self.y0 - y0 + v * t) % (y1 - y0)
        x = self.x0 + self.drift * t + 14 * near * np.sin(self.ph + self.fr * 2 * math.pi * t) - cam_dx * near
        x = x0 + (x - x0) % (x1 - x0)
        r = self.size[0] + (self.size[1] - self.size[0]) * near ** 2.2
        return x, y, r, near

    def draw(self, p, t, col=(0.9, 0.93, 1.0), alpha=0.85, cam_dx=0.0, focus=0.5,
             layers=((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01))):
        """focus — какая глубина в фокусе (0 далеко, 1 у камеры): остальные хлопья размыты и тусклее."""
        x, y, r, near = self.pos(t, cam_dx)
        for lo, hi in layers:
            sel = (near >= lo) & (near < hi)
            if not sel.any():
                continue
            mid = (lo + hi) / 2
            defocus = abs(mid - focus)
            rm = float(r[sel].mean())
            soft = 0.15 + rm * (0.25 + 2.2 * defocus ** 1.5)
            a = alpha * (1.0 - 0.6 * defocus) * (0.5 + 0.5 * mid)
            p.dots(np.c_[x[sel], y[sel]], r[sel], col, alpha=a, soft=soft, lit=False)


def breath(p, puffs, t, col=(0.82, 0.88, 1.0), seed=3, light=None, max_a=0.5, occlusion=1.0):
    """Пар дыхания. puffs: [(t0, длительность, (x, y), (dx, dy), сила)] в мировых координатах.

    Выдох — струя у рта, которая разбухает в рваное облако, уносится по (dx, dy), всплывает и тает.
    Плотность ломается двумя слоями шума; край облака со стороны света (light — направление на свет
    в кадре, (x, y)) светлее: пар просвечивает, как в контровом свете.
    occlusion — насколько пар заслоняет то, что за ним (1 — обычное наложение, 0 — только светится):
    редкий пар почти не прячет лицо, а подсвечивает воздух перед ним.
    """
    for i, (t0, dur, (ox, oy), (dx, dy), power) in enumerate(puffs):
        u = (t - t0) / dur
        if u <= 0 or u >= 1:
            continue
        rs = np.random.default_rng(seed + i * 17)
        nb = 11
        grow = 1 - (1 - u) ** 2.4
        fade = smooth(u / 0.07) * (1 - smooth((u - 0.2) / 0.8))
        R = 26 + 200 * grow
        # шарики облака (мир), потом область кадра — по их охвату, чтобы край области не резал пар
        blobs = []
        for b in range(nb):
            k = b / (nb - 1)
            along = 0.08 + 1.0 * k
            bx = ox + dx * grow * along + rs.uniform(-0.3, 0.3) * R * 0.55
            by = oy + dy * grow * along + rs.uniform(-0.3, 0.2) * R * 0.55 - 30 * u * k
            br = (0.2 + 0.3 * rs.random()) * R * (0.45 + 0.8 * k)
            blobs.append((p.P([(bx, by)])[0], max(1.0, p.S(br)), 1.0 - 0.55 * k))
        reach = np.array([[q[0] - 2.2 * r, q[1] - 2.2 * r, q[0] + 2.2 * r, q[1] + 2.2 * r] for q, r, _ in blobs])
        x0, y0 = int(reach[:, 0].min()), int(reach[:, 1].min())
        w, h = int(reach[:, 2].max()) - x0 + 1, int(reach[:, 3].max()) - y0 + 1
        reg = p._region(x0, y0, h, w)
        if reg is None:
            continue
        dens = np.zeros((h, w), np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for q, r, wgt in blobs:
            d2 = ((xx + x0 - q[0]) ** 2 + (yy + y0 - q[1]) ** 2) / r ** 2
            dens += np.exp(-d2 * 1.5) * wgt
        sc = max(6.0, p.S(R) * 0.55)
        nz = tile_noise(h, w, x0 - int(p.S(dx) * u * 0.5), y0 + int(p.S(50) * u), sc, seed + 101)
        nz2 = tile_noise(h, w, x0 + 300 + int(p.S(20) * u), y0 - int(p.S(30) * u), sc * 0.45, seed + 102)
        a = dens * (0.35 + 0.9 * nz) * (0.6 + 0.5 * nz2)
        a = blur(a, max(0.8, p.S(R) * 0.04))
        a = np.clip(a * power * fade, 0, max_a)
        c = np.broadcast_to(np.asarray(col, np.float32), (h, w, 3))
        if light is not None:
            lx, ly = light
            L = math.hypot(lx, ly) + 1e-6
            B = blur(a, max(1.0, p.S(R) * 0.08))
            gx = cv2.Sobel(B, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(B, cv2.CV_32F, 0, 1, ksize=3)
            facing = np.clip(-(gx * lx + gy * ly) / L * p.S(R) * 0.25, 0, 1)
            c = c * (0.7 + 0.5 * facing)[..., None]
        (fy, fx), (my, mx) = reg
        aa = a[my, mx][..., None]
        dst = p.buf[fy, fx]
        ao = aa * occlusion
        dst[..., :3] = dst[..., :3] * (1 - ao) + c[my, mx] * aa
        dst[..., 3:4] = dst[..., 3:4] * (1 - ao) + ao


def stars(p, n, box, seed=5, t=0.0, size=(0.6, 2.4), col=(0.95, 0.95, 1.0), alpha=1.0, twinkle=0.35):
    rs = np.random.default_rng(seed)
    x = rs.uniform(box[0], box[2], n)
    y = rs.uniform(box[1], box[3], n)
    m = rs.random(n) ** 3.5
    r = size[0] + (size[1] - size[0]) * m
    ph = rs.uniform(0, 6.28, n)
    fr = rs.uniform(0.3, 1.4, n)
    tw = 1 - twinkle * (0.5 + 0.5 * np.sin(ph + fr * 2 * math.pi * t))
    # по яркости тремя пачками, чтобы мерцание было видно
    for lo, hi in ((0, 0.55), (0.55, 0.85), (0.85, 1.01)):
        s = (tw >= lo) & (tw < hi)
        if s.any():
            p.dots(np.c_[x[s], y[s]], r[s], col, alpha=alpha * (lo + hi) / 2, lit=False, mode='add')
    big = m > 0.75
    for xi, yi, ri in zip(x[big], y[big], r[big]):
        p.radial(xi, yi, ri * 6, np.asarray(col) * 0.35, alpha=alpha, mode='add', power=2.5)
    return x, y, r
