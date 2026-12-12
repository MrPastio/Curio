"""Гравюра (линогравюра / ксилография) из тоновой картины: тон → ширина резаной линии.

Как работает гравёр: штрих идёт по форме, а светлее/темнее делается не густотой, а шириной штриха.
В свету штрих истончается и рвётся на «отщепы», в тени сливается в чёрное, между ними остаётся тонкая
белая линия. Здесь у каждой области своё поле фазы Φ (линии — изолинии Φ, шаг pitch) и координата вдоль
линии Ψ. Ширина чёрной линии = 1 − тон, плюс шум «своей» линии вдоль Ψ: каждая линия кончается по-своему,
как у резчика, а не ровной кромкой.

Мир — 1920×1080 единиц, res — масштаб вывода.

Анимация без ряби. Тонкие резаные линии при любом
подёргивании дают рябь и муар, поэтому:
- один рез на сцену: доска режется один раз, неподвижное от кадра к кадру не меняется ни на пиксель
  (никакой «перепечатки» каждого рисунка: sheet в ролике постоянный);
- штрих приклеен к своему предмету: если предмет едет, его линии едут вместе с ним (hatch(at=…)),
  а не стоят в мире под движущейся маской; неподвижное (небо) не «течёт»;
- движение — вдоль штриха, не поперёк: облако с горизонтальным штрихом плывёт по горизонтали. Волна и наклон
  у быстро едущего предмета — тоже движение поперёк: при сдвиге на v px/кадр линия с наклоном k смещается
  на k·v px поперёк себя, а около полушага штриха за кадр это мерцание «колеса телеги» (замер curio.qc:
  облако, 6–12 px/кадр, wave(0.04, 3, 120) — дрожь в его полосе ~20%, прямой штрих — ~2,5%);
- свет меняет ширину линий на месте, медленно (переход не короче секунды-двух), сами линии не двигаются;
- всё, что движется, — на единицах (24 к/с): на двойках тонкие линии дёргаются;
- мелкое движущееся (снег, искры) не мельче ~1,3 px радиусом, иначе мерцает при сглаживании.
"""
import math

import numpy as np
import cv2
import cairocffi as cairo

from .core import fbm, blur, rgb
from .paint import Painter, Cam
from . import post

TEX = 1024
_TEX = {}


def line_tex(seed):
    """Шум вдоль линии: строка текстуры — одна линия. Деталь ~8 текселей."""
    if seed not in _TEX:
        _TEX[seed] = fbm(TEX, TEX, 8.0, octaves=3, seed=1000 + seed, cache=False)
    return _TEX[seed]


# ---------------------------------------------------------------- маски
def _blur_radius(sigma):
    """Радиус ядра core.blur в пикселях (0 — размытия нет)."""
    return 0 if sigma <= 0.3 else int(sigma * 3) + 1


def raster(polys, res, W, H, soft=0.0, even_odd=False):
    """Многоугольники (мир) → маска 0..1 кадра.

    Рисуется и размывается только рамка вокруг фигуры с запасом на ядро размытия: вне её маска
    нулевая, поэтому результат тот же, что у растра во весь кадр, до бита (проверено тестом),
    а мелкая фигура обходится в доли миллисекунды вместо полного кадра."""
    ps = [np.asarray(p, np.float64) for p in polys]
    ps = [p for p in ps if len(p) >= 3]
    out = np.zeros((H, W), np.float32)
    if not ps:
        return out
    allp = np.vstack(ps) * res
    sig = soft * res if soft > 0 else 0.0
    pad = 2 + 2 * _blur_radius(sig)
    x0 = max(0, int(math.floor(allp[:, 0].min())) - pad)
    y0 = max(0, int(math.floor(allp[:, 1].min())) - pad)
    x1 = min(W, int(math.ceil(allp[:, 0].max())) + pad + 1)
    y1 = min(H, int(math.ceil(allp[:, 1].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return out
    w, h = x1 - x0, y1 - y0
    surf = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    cr = cairo.Context(surf)
    cr.set_antialias(cairo.ANTIALIAS_GOOD)
    cr.set_fill_rule(cairo.FILL_RULE_EVEN_ODD if even_odd else cairo.FILL_RULE_WINDING)
    cr.translate(-x0, -y0)
    cr.scale(res, res)
    for p in ps:
        cr.move_to(*p[0])
        for q in p[1:]:
            cr.line_to(*q)
        cr.close_path()
    cr.fill()
    surf.flush()
    a = np.frombuffer(surf.get_data(), np.uint8).reshape(h, surf.get_stride())[:, :w].astype(np.float32) / 255.
    if sig > 0:
        a = blur(a, sig)
    out[y0:y1, x0:x1] = a
    return out


def shift(M, dx, dy):
    S = np.zeros_like(M)
    H, W = M.shape[:2]
    S[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)] = \
        M[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]
    return S


# ---------------------------------------------------------------- поля штриха: (X, Y) → (Φ, Ψ)
def lines(theta, x0=0.0, y0=0.0):
    """Прямые линии с направлением theta (рад, 0 — вправо, по часовой вниз)."""
    c, s = math.cos(theta), math.sin(theta)
    return lambda X, Y: (-(X - x0) * s + (Y - y0) * c, (X - x0) * c + (Y - y0) * s)


def wave(theta, amp, wl, x0=0.0, y0=0.0, ph=0.0):
    """Линии с волной: сугробы, рябь снега."""
    base = lines(theta, x0, y0)

    def f(X, Y):
        p, q = base(X, Y)
        return p + amp * np.sin(q * (2 * math.pi / wl) + ph), q
    return f


def rings(cx, cy, ax=1.0, ay=1.0, rot=0.0, seam=math.pi, grow=0.0):
    """Кольца вокруг точки (эллипсы ax:ay, поворот rot). grow — шаг колец растёт с радиусом (r^(1-grow))."""
    c, s = math.cos(-rot), math.sin(-rot)

    def f(X, Y):
        dx, dy = X - cx, Y - cy
        u, v = (c * dx - s * dy) / ax, (s * dx + c * dy) / ay
        r = np.sqrt(u * u + v * v) + 1e-3
        a = (np.arctan2(v, u) - seam) % (2 * math.pi)
        if grow:
            r = r ** (1 - grow) * 300 ** grow
        return r, a * np.maximum(r, 30.0)
    return f


def rays(cx, cy, R):
    """Лучи из точки (волосы от макушки, мех от лица). R — радиус, на котором шаг лучей = pitch."""
    def f(X, Y):
        dx, dy = X - cx, Y - cy
        return np.arctan2(dy, dx) * R, np.sqrt(dx * dx + dy * dy)
    return f


def bend(x0, y0, k, theta=0.0):
    """Почти горизонтальные линии, выгнутые параболой (обхват цилиндра — грудь, рукав)."""
    def f(X, Y):
        return (Y - y0) - k * (X - x0) ** 2, X
    return f


# ---------------------------------------------------------------- тоновая картина
class Tone:
    """Тоновая картина 0 (чёрный) … 1 (бумага) — эскиз светотени, из которого режется гравюра."""

    def __init__(self, res, base=0.5):
        self.res = res
        self.W, self.H = int(round(1920 * res)), int(round(1080 * res))
        self.T = np.full((self.H, self.W), base, np.float32)
        xs = (np.arange(self.W, dtype=np.float32) + 0.5) / res
        ys = (np.arange(self.H, dtype=np.float32) + 0.5) / res
        self.X, self.Y = np.meshgrid(xs, ys)

    def m(self, polys, soft=0.0, even_odd=False):
        return raster(polys, self.res, self.W, self.H, soft, even_odd)

    def fill(self, polys, v, soft=0.0, alpha=1.0, clip=None):
        a = self.m(polys, soft) * alpha
        if clip is not None:
            a = a * clip
        self.T = self.T * (1 - a) + np.asarray(v, np.float32) * a
        return a

    def mul(self, polys, k, soft=0.0, clip=None):
        a = self.m(polys, soft)
        if clip is not None:
            a = a * clip
        self.T = self.T * (1 - a + a * k)

    def field(self, v, mask):
        """Залить полем значений v (H×W) по маске."""
        self.T = self.T * (1 - mask) + v * mask


# ---------------------------------------------------------------- доска
class Plate:
    """Доска: чёрный ключ 0..1. Области режутся по порядку снизу вверх (поздняя закрывает раннюю)."""

    def __init__(self, res, seed=0, sheet=0):
        self.res = res
        self.W, self.H = int(round(1920 * res)), int(round(1080 * res))
        xs = (np.arange(self.W, dtype=np.float32) + 0.5) / res
        ys = (np.arange(self.H, dtype=np.float32) + 0.5) / res
        self.X, self.Y = np.meshgrid(xs, ys)
        self.ink = np.zeros((self.H, self.W), np.float32)
        self.seed, self.sheet = seed, sheet
        # дрожь руки: крупная (линия гуляет) и мелкая (край штриха неровный)
        self.wob = fbm(self.H, self.W, 70 * res + 1, octaves=3, seed=seed + 1) - 0.5
        self.wob2 = fbm(self.H, self.W, 6 * res + 1, octaves=2, seed=seed + 2 + sheet) - 0.5
        self.pen = None

    def m(self, polys, soft=0.0, even_odd=False):
        return raster(polys, self.res, self.W, self.H, soft, even_odd)

    def _wob_at(self, sl, at):
        """Дрожь руки резчика под областью; at — сдвиг предмета (мир): дрожь едет вместе с ним."""
        if not at[0] and not at[1]:
            return self.wob[sl], self.wob2[sl]
        xs = np.arange(sl[1].start, sl[1].stop, dtype=np.float32) - np.float32(at[0] * self.res)
        ys = np.arange(sl[0].start, sl[0].stop, dtype=np.float32) - np.float32(at[1] * self.res)
        MX, MY = np.meshgrid(xs, ys)
        return tuple(cv2.remap(w, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                     for w in (self.wob, self.wob2))

    def hatch(self, cover, tone, flow, pitch, *, wob=0.22, rough=0.05, brk=0.24, brk_len=60.0, seed=0, lo=0.0,
              hi=1.0, gamma=1.0, at=(0.0, 0.0)):
        """Нарезать область. cover — доля пикселя (H×W), tone — тон (H×W), flow — поле (Φ, Ψ),
        pitch — шаг линий (мир). brk — сила разрыва линий шумом вдоль линии, brk_len — длина «отщепа».
        at — сдвиг предмета от места, где задано поле (мир): линии, разрывы и дрожь едут вместе с ним."""
        ys, xs = np.nonzero(cover > 0.003)
        if len(ys) == 0:
            return
        sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        X, Y = self.X[sl] - np.float32(at[0]), self.Y[sl] - np.float32(at[1])
        phi, psi = flow(X, Y)
        wb, wb2 = self._wob_at(sl, at)
        u = phi / pitch + wob * wb + rough * wb2 * (pitch * self.res / 6)
        k = np.floor(u)
        f = u - k
        d = np.abs(f - 0.5) * 2
        T = line_tex(seed % 7)
        mx = (psi * (8.0 / brk_len) + k * 61.7 + self.sheet * 23.3 + seed * 131) % TEX
        my = (k * 17.3 + seed * 7.1) % TEX
        n = cv2.remap(T, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_WRAP)
        t = tone[sl] if isinstance(tone, np.ndarray) else np.float32(tone)
        tt = np.clip(t + brk * (n - 0.5), 0, 1)
        w = np.clip(1 - tt, lo, hi)
        if gamma != 1.0:
            w = w ** gamma
        px = pitch * self.res / 2
        # покрытие пикселя линией полуширины w·px: у тонкой (<1 px) линии не больше её ширины —
        # иначе в свету остаётся серая дымка вместо бумаги
        a = np.clip(np.minimum((w - d) * px + 0.5, 2 * w * px), 0, 1)
        c = cover[sl]
        self.ink[sl] = self.ink[sl] * (1 - c) + a * c

    # --- штрихи пером: чёрные (ключ) и белые (прорези)
    def _pen(self):
        return Painter(self.W, self.H, Cam(960, 540, 1.0), res=self.res)

    def black(self, draw, clip=None):
        """draw(P) рисует штрихи на Painter; результат — чёрным поверх (clip — только внутри маски)."""
        P = self._pen()
        draw(P)
        a = P.buf[..., 3] if clip is None else P.buf[..., 3] * clip
        self.ink = np.maximum(self.ink, a)

    def white(self, draw):
        P = self._pen()
        draw(P)
        self.ink = self.ink * (1 - np.clip(P.buf[..., 3], 0, 1))

    def solid(self, mask, v=1.0):
        self.ink = self.ink * (1 - mask) + v * mask


# ---------------------------------------------------------------- оттиск
def print_sheet(ink, blocks, res, *, paper='#ECE2CA', ink_col='#141519', margin=30, seed=0, sheet=0,
                sign=None, reg=1.0):
    """Оттиск: бумага → цветные доски (умножение, сдвиг приводки) → чёрный ключ с крапом.
    blocks: [(маска H×W, цвет, (dx, dy) в мире)]. sign — подпись карандашом под изображением."""
    H, W = ink.shape
    k = W / 1920.0
    tooth = fbm(H, W, 2.2 * k + 1, octaves=2, seed=seed + 11)
    mott = fbm(H, W, 160 * k + 1, octaves=4, seed=seed + 12)
    pap = 1 + (tooth - 0.5) * 0.05 + (mott - 0.5) * 0.06
    img = np.ones((H, W, 3), np.float32) * rgb(paper) * pap[..., None]
    # поле листа: доска чуть меньше кадра, кромка неровная
    m = margin * k
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    en = (fbm(H, W, 40 * k + 1, octaves=2, seed=seed + 13) - 0.5) * 2.2 * k
    edge = np.minimum.reduce([xx - m, W - 1 - m - xx, yy - m, H - 1 - m - yy]) + en
    inner = np.clip(edge + 0.5, 0, 1)
    wood = cv2.resize(fbm(H, max(8, W // 12), 3 * k + 1, octaves=3, seed=seed + 14), (W, H))   # волокно доски — вдоль
    for i, (mask, col, (dx, dy)) in enumerate(blocks):
        j = np.random.default_rng(seed * 31 + sheet * 7 + i)
        ox = int(round((dx + reg * j.uniform(-0.6, 0.6)) * k))
        oy = int(round((dy + reg * j.uniform(-0.6, 0.6)) * k))
        a = shift(mask, ox, oy) * inner
        cover = np.clip(0.78 + 0.45 * (wood - 0.5) + 0.35 * (tooth - 0.5), 0, 1)
        a = a * cover
        img *= 1 - a[..., None] * (1 - rgb(col))
    # ключ: краска ложится не идеально — в чёрном белые крапины по зубу бумаги
    spk = np.clip((tooth - 0.80) / 0.12, 0, 1) * np.clip((mott - 0.3) * 2, 0, 1)
    kk = np.clip(ink * inner * (1 - 0.55 * spk), 0, 1)
    kk = np.clip(kk * (0.94 + 0.1 * (wood - 0.5)), 0, 1)
    img = img * (1 - kk[..., None]) + rgb(ink_col) * kk[..., None]
    if sign:
        for text, (fx, fy), size, fontname in sign:
            tm = post.text_mask(text, max(10, int(size * k)), fontname, pad=1)
            h, w = tm.shape
            x0 = int(np.clip(fx * W - w / 2, 0, W - w))
            y0 = int(np.clip(fy * H - h / 2, 0, H - h))
            sl = img[y0:y0 + h, x0:x0 + w]
            g = tm[..., None] * 0.62 * (0.8 + 0.4 * tooth[y0:y0 + h, x0:x0 + w, None])
            sl[:] = sl * (1 - g) + rgb('#55565C') * g
    return np.clip(img, 0, 1)
