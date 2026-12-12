"""Постобработка кадра: цвет, виньетка, свечение, зерно, бумага с водяным знаком автора."""
import os
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from .core import fbm, blur

_HERE = os.path.dirname(os.path.realpath(__file__))
# шрифты движка лежат в curio/fonts; свои шрифты проекта — в <проект>/fonts или в папке из CURIO_FONTS
FONT_DIRS = [d for d in (os.environ.get('CURIO_FONTS'), os.path.join(os.getcwd(), 'fonts'),
                         os.path.join(_HERE, 'fonts')) if d]
_PAPER = {}


def font(name='Caveat[wght].ttf', size=40):
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    raise FileNotFoundError(f'шрифт {name} не найден в {FONT_DIRS}')


def text_mask(s, size, fontname='Caveat[wght].ttf', pad=10):
    """Маска текста 0..1 нужного кегля (для водяного знака, титров, звёздных букв)."""
    f = font(fontname, size)
    x0, y0, x1, y1 = f.getbbox(s)
    im = Image.new('L', (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
    ImageDraw.Draw(im).text((pad - x0, pad - y0), s, fill=255, font=f)
    return np.asarray(im, np.float32) / 255.0


def paper(H, W, seed=7):
    """Множитель бумаги ~1.0: зубчатость, волокна и почти невидимый водяной знак MrPastio."""
    key = (H, W, seed)
    if key in _PAPER:
        return _PAPER[key]
    k = W / 1920.0
    tooth = fbm(H, W, 3.0 * k + 1, octaves=2, seed=seed)
    mottle = fbm(H, W, 160 * k, octaves=4, seed=seed + 1)
    m = 1 + (tooth - 0.5) * 0.05 + (mottle - 0.5) * 0.05
    rs = np.random.default_rng(seed + 2)
    fib = np.zeros((H, W), np.float32)
    for _ in range(int(W * H / 7000)):
        x, y = rs.uniform(0, W), rs.uniform(0, H)
        a = rs.uniform(0, math.pi)
        L = rs.uniform(4, 18) * k
        cv2.line(fib, (int(x), int(y)), (int(x + L * math.cos(a)), int(y + L * math.sin(a))), 1.0, 1, cv2.LINE_AA)
    m *= 1 - 0.03 * fib
    # водяной знак: как филигрань в листе, заметен только если всмотреться в светлый кадр
    wm = text_mask('MrPastio', max(12, int(30 * k)))
    wm = blur(wm, 0.6 * k + 0.3)
    h, w = wm.shape
    for (fx, fy, amt) in ((0.865, 0.905, 0.045), (0.06, 0.07, 0.025)):
        x, y = int(W * fx), int(H * fy)
        if y + h < H and x + w < W:
            m[y:y + h, x:x + w] *= 1 - amt * wm
    _PAPER[key] = m.astype(np.float32)
    return _PAPER[key]


def grade(img, exposure=1.0, lift=(0, 0, 0), gamma=1.0, gain=(1, 1, 1), sat=1.0, tint=None):
    x = img * exposure
    x = x * np.asarray(gain, np.float32) + np.asarray(lift, np.float32) * (1 - x)
    x = np.clip(x, 0, None)
    if gamma != 1.0:
        x = x ** (1.0 / gamma)
    if sat != 1.0:
        g = x.mean(-1, keepdims=True)
        x = g + (x - g) * sat
    if tint is not None:
        x = x * np.asarray(tint, np.float32)
    return x


def vignette(img, amount=0.35, power=2.2, cx=0.5, cy=0.5):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx / W - cx) * 1.6) ** 2 + ((yy / H - cy) * 1.0) ** 2) / 0.95
    v = 1 - amount * np.clip(d, 0, 1.4) ** power
    return img * np.clip(v, 0, 1)[..., None]


def bloom(img, thresh=0.7, sigma=18.0, amount=0.5):
    b = np.clip(img - thresh, 0, None)
    k = img.shape[1] / 1920.0
    return img + amount * (blur(b, sigma * k) * 0.6 + blur(b, sigma * k * 3) * 0.4)


def grain(img, amount=0.02, seed=0):
    rs = np.random.default_rng(seed)
    n = rs.standard_normal(img.shape[:2]).astype(np.float32)
    n = cv2.GaussianBlur(n, (3, 3), 0.6)
    return img + amount * n[..., None] * (0.35 + img.mean(-1, keepdims=True))


def finish(img, paper_amt=1.0, seed=0, grain_amt=0.018):
    H, W = img.shape[:2]
    if paper_amt > 0:
        img = img * (1 + (paper(H, W) - 1) * paper_amt)[..., None]
    img = grain(img, grain_amt, seed)
    return np.clip(img, 0, 1)


def to_bgr8(img):
    x = np.clip(img, 0, 1)
    x = (x * 255 + np.random.default_rng(1).random(x.shape[:2])[..., None] - 0.5)  # дизеринг от полос в тёмном
    return np.clip(x, 0, 255).astype(np.uint8)[..., ::-1]
