"""Постобработка кадра: цвет, виньетка, свечение, зерно, бумага с водяным знаком автора."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import _native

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
    if key not in _PAPER:
        wm = text_mask('MrPastio', max(12, int(30 * W / 1920.0)))
        m = _native.paper(H, W, seed, wm)
        m.flags.writeable = False
        _PAPER[key] = m
    return _PAPER[key]


def grade(img, exposure=1.0, lift=(0, 0, 0), gamma=1.0, gain=(1, 1, 1), sat=1.0, tint=None):
    return _native.grade(img, exposure, list(lift), gamma, list(gain), sat, None if tint is None else list(tint))


def vignette(img, amount=0.35, power=2.2, cx=0.5, cy=0.5):
    return _native.vignette(img, amount, power, cx, cy)


def bloom(img, thresh=0.7, sigma=18.0, amount=0.5):
    return _native.bloom(img, thresh, sigma, amount)


def grain(img, amount=0.02, seed=0):
    return _native.grain(img, amount, seed)


def finish(img, paper_amt=1.0, seed=0, grain_amt=0.018):
    H, W = img.shape[:2]
    return _native.finish(img, paper(H, W) if paper_amt > 0 else None, paper_amt, seed, grain_amt)


def to_bgr8(img):
    """RGB 0..1 → BGR uint8 с дизерингом от полос в тёмном."""
    return _native.to_bgr8(img)
