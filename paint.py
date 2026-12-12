"""Рисовальщик: вектор (cairo) → живописный слой (numpy).

Каждая форма рисуется в свою маску и получает:
- объём: нормали из размытой маски, освещение направленным светом (форма «надувается» по краю);
- фактуру гуаши: неравномерность цвета и зерно;
- акварельный край: пигмент темнее у границы;
- по желанию цветную контурную линию.
Координаты задаются в мировых единицах; камера (zoom, центр) переводит их в пиксели кадра.
"""
import math
import numpy as np
import cv2
import cairocffi as cairo

from .core import catmull, resample, normals, layer, blur, tile_noise, fbm

# ---------------------------------------------------------------- фактуры мазка
# Фактура в мировых единицах (1 тексель = 1 единица мира), читается от якоря персонажа:
# мазки «нарисованы» на герое и едут вместе с ним, а не стоят на экране, как бумага.
BRUSHES = {
    'skin': dict(scale=5.0, angle=0.4, length=5, seed=71, contrast=1.4),      # мелкая неровность кожи
    'stroke': dict(scale=9.0, angle=-0.85, length=15, seed=72, contrast=1.8),   # гуашевые мазки тени
    'stroke2': dict(scale=8.0, angle=0.6, length=12, seed=73, contrast=1.6),    # мазки поперёк
    'dry': dict(scale=2.2, angle=0.0, length=1, seed=74, contrast=2.4),         # сухая линия: зерно туши
}
TEX_SIZE, TEX_OFF = 2048, 1024
_BRUSH = {}


def brush_tex(kind):
    """Фактура мазка 0..1: шум, протянутый вдоль направления кисти; считается один раз на процесс."""
    T = _BRUSH.get(kind)
    if T is not None:
        return T
    sp = BRUSHES[kind]
    T = fbm(TEX_SIZE, TEX_SIZE, sp['scale'], octaves=4, seed=sp['seed'], cache=False)
    L = int(sp['length'])
    if L > 1:
        k = np.zeros((L | 1, L | 1), np.float32)
        c = (L | 1) // 2
        dx, dy = math.cos(sp['angle']) * c, math.sin(sp['angle']) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1,
                 cv2.LINE_AA)
        T = cv2.filter2D(T, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT)
    lo, hi = np.percentile(T, 2), np.percentile(T, 98)
    T = np.clip((T - lo) / max(1e-6, hi - lo), 0, 1)
    T = np.clip((T - 0.5) * sp['contrast'] + 0.5, 0, 1).astype(np.float32)
    _BRUSH[kind] = T
    return T


class Light:
    """Свет сцены: направление (x вправо, y вниз, z к зрителю), ключевой и окружающий цвет."""

    def __init__(self, d=(-0.55, -0.6, 0.58), key=(1.0, 1.0, 1.0), amb=(0.35, 0.35, 0.38)):
        v = np.asarray(d, np.float32)
        self.d = v / np.linalg.norm(v)
        self.key = np.asarray(key, np.float32)
        self.amb = np.asarray(amb, np.float32)

    def flat(self):
        return self.amb + self.key * max(0.0, float(self.d[2]))

    def scaled(self, k_key=1.0, k_amb=1.0):
        L = Light(self.d, self.key * k_key, self.amb * k_amb)
        return L


class Cam:
    """Камера: мировая точка (cx, cy) в центре кадра, zoom — пикселей на мировую единицу."""

    def __init__(self, cx=960.0, cy=540.0, zoom=1.0, rot=0.0):
        self.cx, self.cy, self.zoom, self.rot = cx, cy, zoom, rot


class Painter:
    def __init__(self, W, H, cam=None, light=None, seed=0, res=1.0):
        """res — масштаб вывода относительно 1920×1080 (0.5 — превью)."""
        self.W, self.H = W, H
        self.cam = cam or Cam()
        self.res = res
        self.k = self.cam.zoom * res
        self.light = light or Light()
        self.seed = seed
        self.buf = layer(H, W)
        self.masks = {}
        self._n = 0

    # ---------------------------------------------------------- координаты
    def P(self, pts):
        p = np.asarray(pts, np.float64)
        x, y = p[:, 0] - self.cam.cx, p[:, 1] - self.cam.cy
        if self.cam.rot:
            c, s = math.cos(self.cam.rot), math.sin(self.cam.rot)
            x, y = c * x - s * y, s * x + c * y
        return np.c_[x * self.k + self.W / 2, y * self.k + self.H / 2]

    def S(self, v):
        return v * self.k

    # ---------------------------------------------------------- маски
    def _mask(self, polys, pad, even_odd=False):
        allp = np.vstack(polys)
        m = int(pad) + 2
        x0 = int(math.floor(allp[:, 0].min())) - m
        y0 = int(math.floor(allp[:, 1].min())) - m
        x1 = int(math.ceil(allp[:, 0].max())) + m
        y1 = int(math.ceil(allp[:, 1].max())) + m
        x0, y0 = max(x0, -m), max(y0, -m)
        x1, y1 = min(x1, self.W + m), min(y1, self.H + m)
        w, h = x1 - x0, y1 - y0
        if w <= 1 or h <= 1:
            return None
        surf = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
        cr = cairo.Context(surf)
        cr.set_antialias(cairo.ANTIALIAS_GOOD)
        cr.set_fill_rule(cairo.FILL_RULE_EVEN_ODD if even_odd else cairo.FILL_RULE_WINDING)
        for p in polys:
            if len(p) < 3:
                continue
            cr.move_to(p[0, 0] - x0, p[0, 1] - y0)
            for q in p[1:]:
                cr.line_to(q[0] - x0, q[1] - y0)
            cr.close_path()
        cr.fill()
        surf.flush()
        a = np.frombuffer(surf.get_data(), np.uint8).reshape(h, surf.get_stride())[:, :w].astype(np.float32) / 255.0
        return a, x0, y0

    def _region(self, x0, y0, h, w):
        """Пересечение прямоугольника маски с кадром: срезы для кадра и для маски."""
        ax, ay = max(0, x0), max(0, y0)
        bx, by = min(self.W, x0 + w), min(self.H, y0 + h)
        if bx <= ax or by <= ay:
            return None
        return (slice(ay, by), slice(ax, bx)), (slice(ay - y0, by - y0), slice(ax - x0, bx - x0))

    def mask_of(self, name):
        return self.masks.get(name)

    # ---------------------------------------------------------- освещение
    def _lightmap(self, m, puff_px, lit, light):
        L = light or self.light
        flat = L.flat()
        if lit <= 0 or puff_px <= 0.5:
            return np.broadcast_to(flat, m.shape + (3,)).astype(np.float32)
        B = blur(m, puff_px)
        gx = cv2.Sobel(B, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(B, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        S = puff_px * 2.4
        nx, ny = -gx * S, -gy * S
        nz = np.ones_like(nx)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        lam = np.clip((nx * L.d[0] + ny * L.d[1] + nz * L.d[2]) * inv, 0, 1)
        F = L.amb[None, None, :] + L.key[None, None, :] * lam[..., None]
        if lit < 1:
            F = flat * (1 - lit) + F * lit
        return F

    # ---------------------------------------------------------- формы
    def shape(self, pts, col, *, closed=True, smooth=True, per=10, holes=(), puff=0.0, lit=1.0, light=None,
              gran=0.0, gscale=5.0, var=0.0, vscale=40.0, edge=0.0, soft=0.0, alpha=1.0, clip=None, keep=None,
              mode='over', line=0.0, line_col=None, line_alpha=0.9, emissive=False, grad=None, anchor=None):
        """Залить контур.

        puff — радиус «надувания» в мировых единицах (0 — плоско); lit — сила объёмного света;
        gran/var — зерно и неравномерность цвета; edge — акварельное потемнение края (0..1);
        soft — размытие края; clip — имя сохранённой маски; keep — сохранить маску под именем;
        mode — over | multiply | add | screen; emissive — цвет не зависит от света (огонь, экран);
        grad — ((x0,y0),(x1,y1),col1): линейный переход цвета col → col1 по мировой оси;
        anchor — точка в пикселях, к которой приклеены зерно и неравномерность (персонаж); по умолчанию —
        начало мира: шум едет вместе с камерой и не «плывёт» по движущемуся персонажу.
        """
        polys = []
        for q in [pts] + list(holes):
            q = np.asarray(q, np.float64)
            if smooth and len(q) >= 3:
                q = catmull(q, closed=closed, per=per)
            polys.append(self.P(q))
        pad = max(self.S(puff) * 2.5, self.S(soft) * 3, 2)
        r = self._mask(polys, pad, even_odd=bool(holes))
        if r is None:
            return None
        m, x0, y0 = r
        if soft > 0:
            m = blur(m, self.S(soft))
        reg = self._region(x0, y0, *m.shape)
        if reg is None:
            return None
        (fy, fx), (my, mx) = reg
        a = m * alpha
        if clip is not None:
            cm = self.masks.get(clip)
            if cm is not None:
                a = a.copy()
                a[my, mx] *= cm[fy, fx]
        col = np.asarray(col, np.float32)
        h, w = m.shape
        if grad is not None:
            (gx0, gy0), (gx1, gy1), col1 = grad
            p0, p1 = self.P([(gx0, gy0)])[0], self.P([(gx1, gy1)])[0]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dx, dy = p1 - p0
            tt = ((xx + x0 - p0[0]) * dx + (yy + y0 - p0[1]) * dy) / max(1e-6, dx * dx + dy * dy)
            tt = np.clip(tt, 0, 1)[..., None]
            C = col[None, None, :] * (1 - tt) + np.asarray(col1, np.float32)[None, None, :] * tt
        else:
            C = np.broadcast_to(col, (h, w, 3)).astype(np.float32)
        ax, ay = (self.P([(0.0, 0.0)])[0] if anchor is None else anchor)
        nx, ny = x0 - int(round(ax)), y0 - int(round(ay))
        if var > 0:
            n1 = tile_noise(h, w, nx + 311, ny + 97, max(4, self.S(vscale)), self.seed + 5)
            n2 = tile_noise(h, w, nx + 53, ny + 541, max(4, self.S(vscale) * 0.7), self.seed + 6)
            C = C * (1 + var * np.stack([n1 - 0.5, (n1 + n2) * 0.5 - 0.5, n2 - 0.5], -1) * 0.9)
        if gran > 0:
            g = tile_noise(h, w, nx, ny, max(1.5, gscale * self.res), self.seed + 11)
            C = C * (1 - gran * (g[..., None] - 0.35) * 0.6)
        if edge > 0:
            e = np.clip(m - blur(m, max(1.0, self.S(6))), 0, 1)
            C = C * (1 - edge * np.clip(e * 3, 0, 1)[..., None] * 0.35)
        if not emissive and mode in ('over',):
            C = C * self._lightmap(m, self.S(puff), lit, light)
        C = np.clip(C, 0, 4)
        dst = self.buf[fy, fx]
        aa = a[my, mx][..., None]
        cc = C[my, mx]
        if mode == 'over':
            dst[..., :3] = dst[..., :3] * (1 - aa) + cc * aa
            dst[..., 3:4] = dst[..., 3:4] * (1 - aa) + aa
        elif mode == 'multiply':
            dst[..., :3] *= (1 - aa + aa * cc)
        elif mode == 'add':
            dst[..., :3] += cc * aa
            dst[..., 3:4] = np.maximum(dst[..., 3:4], np.clip(aa * cc.max(-1, keepdims=True), 0, 1))
        elif mode == 'screen':
            dst[..., :3] = 1 - (1 - dst[..., :3]) * (1 - cc * aa)
            dst[..., 3:4] = np.maximum(dst[..., 3:4], aa)
        if keep:
            M = self.masks.get(keep)
            if M is None:
                M = np.zeros((self.H, self.W), np.float32)
                self.masks[keep] = M
            np.maximum(M[fy, fx], a[my, mx], out=M[fy, fx])
        if line > 0:
            for q in polys:
                self._line_px(np.vstack([q, q[:1]]) if closed else q, self.S(line),
                              line_col if line_col is not None else col * 0.42, line_alpha, taper=0.0,
                              clip=clip, wn=0.35)
        return m

    # ---------------------------------------------------------- линии
    def _stroke_poly(self, q, wpx, taper=0.25, wn=0.3, seed=0):
        q = resample(q, max(1.0, wpx * 0.6))
        if len(q) < 2:
            return None
        n = normals(q)
        t = np.linspace(0, 1, len(q))
        if taper > 0:
            env = np.clip(np.minimum(t, 1 - t) / max(1e-3, taper), 0, 1) ** 0.7
            env = 0.15 + 0.85 * env
        else:
            env = np.ones_like(t)
        rs = np.random.default_rng(seed)
        ph = rs.uniform(0, 6.28, 2)
        noise = 1 + wn * (0.6 * np.sin(t * 9.1 + ph[0]) + 0.4 * np.sin(t * 23.7 + ph[1]))
        w = wpx * env * noise / 2
        left = q + n * w[:, None]
        right = q - n * w[:, None]
        return np.vstack([left, right[::-1]])

    def _line_px(self, q, wpx, col, alpha, taper=0.25, clip=None, wn=0.3):
        poly = self._stroke_poly(q, wpx, taper, wn, seed=self._n)
        self._n += 1
        if poly is None:
            return
        self._fill_px([poly], col, alpha, clip)

    def _tex(self, tex, fy, fx):
        """Фактура мазка 0..1 под областью: tex = (вид, сила 0..1, якорь в пикселях)."""
        kind, st, (ax, ay) = tex
        T = brush_tex(kind)
        xs = (np.arange(fx.start, fx.stop, dtype=np.float32) - ax) / self.k + TEX_OFF
        ys = (np.arange(fy.start, fy.stop, dtype=np.float32) - ay) / self.k + TEX_OFF
        X, Y = np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))
        v = cv2.remap(T, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return v

    @staticmethod
    def _brush(a, v, st, soft_px):
        """Кисть по маске a. Чёткая форма (растушёвка до 6 px): край рвётся сухой кистью, внутри краска ложится
        чуть неровно. Мягкий тон (растушёвка шире): пигмент только неровно редеет — край не рвётся,
        иначе широкая растушёвка покрывается пятнами."""
        if soft_px <= 6:
            edge = 4 * a * (1 - a)
            return np.clip(a * (1 - 0.2 * st * (1 - v)) + st * (v - 0.5) * 1.2 * edge, 0, 1)
        return a * (1 - 0.5 * st * (1 - v))

    def _fill_px(self, polys, col, alpha, clip=None, soft_px=0.0, mode='over', tex=None):
        r = self._mask(polys, max(2, soft_px * 3))
        if r is None:
            return
        m, x0, y0 = r
        if soft_px > 0:
            m = blur(m, soft_px)
        reg = self._region(x0, y0, *m.shape)
        if reg is None:
            return
        (fy, fx), (my, mx) = reg
        a = m[my, mx] * alpha
        if clip is not None and clip in self.masks:
            a = a * self.masks[clip][fy, fx]
        if tex is not None:
            a = self._brush(a, self._tex(tex, fy, fx), tex[1], soft_px)
        col = np.asarray(col, np.float32)
        dst = self.buf[fy, fx]
        aa = a[..., None]
        if mode == 'over':
            dst[..., :3] = dst[..., :3] * (1 - aa) + col * aa
            dst[..., 3:4] = dst[..., 3:4] * (1 - aa) + aa
        elif mode == 'add':
            dst[..., :3] += col * aa
            dst[..., 3:4] = np.maximum(dst[..., 3:4], aa * float(col.max()))
        elif mode == 'multiply':
            dst[..., :3] *= (1 - aa + aa * col)

    def fill(self, polys, col, *, alpha=1.0, soft=0.0, mode='over', clip=None, lit=False, light=None, tex=None):
        """Несколько многоугольников (мир) одной маской — без двойного наложения на пересечениях."""
        q = [self.P(np.asarray(pp, np.float64)) for pp in polys if len(pp) >= 3]
        if not q:
            return
        col = np.asarray(col, np.float32)
        if lit:
            col = col * (light or self.light).flat()
        self._fill_px(q, col, alpha, clip, soft_px=self.S(soft), mode=mode, tex=tex)

    def line(self, pts, w, col, *, alpha=0.9, taper=0.25, smooth=True, closed=False, clip=None, wn=0.3,
             lit=True, light=None):
        """Живая линия переменной толщины (мировые единицы). Цвет учитывает плоский свет сцены."""
        q = np.asarray(pts, np.float64)
        if smooth and len(q) >= 3:
            q = catmull(q, closed=closed)
        q = self.P(q)
        if closed:
            q = np.vstack([q, q[:1]])
        col = np.asarray(col, np.float32)
        if lit:
            col = col * (light or self.light).flat()
        self._line_px(q, self.S(w), col, alpha, taper, clip, wn)

    def strokes(self, lines, w, col, *, alpha=0.9, taper=0.45, clip=None, lit=True, light=None, mode='over',
                soft=0.0):
        """Пачка мазков одного цвета (шерсть, волосы, трава) одной маской — быстро."""
        polys = []
        for i, q in enumerate(lines):
            q = self.P(np.asarray(q, np.float64))
            ww = self.S(w[i] if hasattr(w, '__len__') else w)
            p = self._stroke_poly(q, ww, taper, 0.2, seed=self._n + i)
            if p is not None:
                polys.append(p)
        self._n += len(lines)
        if not polys:
            return
        col = np.asarray(col, np.float32)
        if lit:
            col = col * (light or self.light).flat()
        self._fill_px(polys, col, alpha, clip, soft_px=self.S(soft), mode=mode)

    def dots(self, xy, r, col, *, alpha=0.9, clip=None, lit=True, light=None, mode='over', soft=0.0, n=8):
        """Много кружков одного цвета (щетина, иней, звёзды, снег)."""
        xy = np.asarray(xy, np.float64)
        if len(xy) == 0:
            return
        rr = np.broadcast_to(np.asarray(r, np.float64), (len(xy),))
        P = self.P(xy)
        R = rr * self.k
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        polys = [np.c_[p[0] + max(0.35, s) * np.cos(a), p[1] + max(0.35, s) * np.sin(a)] for p, s in zip(P, R)
                 if -20 < p[0] < self.W + 20 and -20 < p[1] < self.H + 20]
        if not polys:
            return
        col = np.asarray(col, np.float32)
        if lit:
            col = col * (light or self.light).flat()
        self._fill_px(polys, col, alpha, clip, soft_px=self.S(soft), mode=mode)

    def stamp(self, text, xy, width, col, *, alpha=0.6, rot=0.0, clip=None, font='Caveat[wght].ttf', lit=True,
              mode='over', blur_px=0.0):
        """Надпись шириной width (мир) с центром в xy, поворот rot по часовой: подписи, граффити, водяные знаки."""
        from .post import text_mask
        wpx = self.S(width)
        if wpx < 3:
            return
        m = text_mask(text, max(12, int(wpx * 0.5)), font)
        h0, w0 = m.shape
        sc = wpx / w0
        if sc < 0.9:
            m = blur(m, 0.45 / sc)
        diag = int(math.hypot(w0, h0) * sc) + 4
        M = cv2.getRotationMatrix2D((w0 / 2, h0 / 2), -math.degrees(rot), sc)
        M[0, 2] += diag / 2 - w0 / 2
        M[1, 2] += diag / 2 - h0 / 2
        a = cv2.warpAffine(m, M, (diag, diag), flags=cv2.INTER_LINEAR)
        if blur_px > 0:
            a = blur(a, blur_px)
        P = self.P([xy])[0]
        x0, y0 = int(round(P[0] - diag / 2)), int(round(P[1] - diag / 2))
        reg = self._region(x0, y0, diag, diag)
        if reg is None:
            return
        (fy, fx), (my, mx) = reg
        aa = a[my, mx] * alpha
        if clip is not None and clip in self.masks:
            aa = aa * self.masks[clip][fy, fx]
        c = np.asarray(col, np.float32)
        if lit:
            c = c * self.light.flat()
        dst = self.buf[fy, fx]
        aa = aa[..., None]
        if mode == 'over':
            dst[..., :3] = dst[..., :3] * (1 - aa) + c * aa
            dst[..., 3:4] = dst[..., 3:4] * (1 - aa) + aa
        elif mode == 'multiply':
            dst[..., :3] *= (1 - aa + aa * c)

    # ---------------------------------------------------------- свет и фон
    def radial(self, x, y, r, col, alpha=1.0, mode='add', power=2.0, clip=None):
        """Мягкое радиальное свечение (мировые координаты)."""
        p = self.P([(x, y)])[0]
        R = self.S(r)
        x0, y0 = int(p[0] - R), int(p[1] - R)
        n = int(2 * R) + 1
        reg = self._region(x0, y0, n, n)
        if reg is None:
            return
        (fy, fx), (my, mx) = reg
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        d = np.sqrt((xx + x0 - p[0]) ** 2 + (yy + y0 - p[1]) ** 2) / max(1e-6, R)
        a = (np.clip(1 - d, 0, 1) ** power)[my, mx] * alpha
        if clip is not None and clip in self.masks:
            a = a * self.masks[clip][fy, fx]
        col = np.asarray(col, np.float32)
        dst = self.buf[fy, fx]
        aa = a[..., None]
        if mode == 'add':
            dst[..., :3] += col * aa
            dst[..., 3:4] = np.maximum(dst[..., 3:4], np.clip(aa * float(col.max()), 0, 1))
        elif mode == 'over':
            dst[..., :3] = dst[..., :3] * (1 - aa) + col * aa
            dst[..., 3:4] = dst[..., 3:4] * (1 - aa) + aa
        elif mode == 'multiply':
            dst[..., :3] *= (1 - aa + aa * col)

    def vgrad(self, stops):
        """Залить весь слой вертикальным градиентом: [(y_мир, цвет), ...]."""
        ys = self.P(np.c_[np.zeros(len(stops)), [s[0] for s in stops]])[:, 1]
        yy = np.arange(self.H, dtype=np.float32)
        cols = np.array([s[1] for s in stops], np.float32)
        img = np.stack([np.interp(yy, ys, cols[:, c]) for c in range(3)], -1)
        self.buf[..., :3] = img[:, None, :]
        self.buf[..., 3] = 1.0
