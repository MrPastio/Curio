"""Рисованный лист (cel) в два прохода: «на свету» и «в темноте».

Так работают в освещённой 2D-анимации: персонажа красят дважды — в цветах под ключевым светом
(с нарисованными тенями формы, бликами, контровым светом) и в цветах полной тени. Потом аниматор
света рисует маску, где свет падает на героя, и проходы смешиваются по ней. Тени формы — не
вычисленные, а нарисованные фигуры: так рисует художник, и лицо не превращается в «пластик».

Материал (Mat) — цвета одной краски: lit (на свету), shade (тень формы на свету), dark (в темноте),
линия на свету и в темноте. Лист (Cel) — список операций; render() проигрывает их в оба Painter.
"""
import numpy as np

from .core import rgb
from .ink import stroke_poly, boil


def C(x):
    return rgb(x) if isinstance(x, str) else np.asarray(x, np.float32)


class Mat:
    def __init__(self, lit, shade, dark, line=None, line_dark=None, var=0.06, gran=0.25, edge=0.25):
        self.lit, self.shade, self.dark = C(lit), C(shade), C(dark)
        self.line = C(line) if line is not None else self.shade * 0.45
        self.line_dark = C(line_dark) if line_dark is not None else self.dark * 0.55
        self.var, self.gran, self.edge = var, gran, edge


class Cel:
    """Операции одного листа. Координаты — мировые (уже переведённые из системы персонажа)."""

    def __init__(self, sheet=0, boil_amp=0.0, light_dir=(-0.7, -0.6), anchor=(0.0, 0.0), shade_tex=None,
                 line_tex=None):
        """anchor — мировая точка, к которой «приклеены» фактуры мазка (обычно центр головы);
        shade_tex / line_tex — фактура по умолчанию для теней формы и линий: (вид, сила), см. paint.BRUSHES."""
        self.ops = []
        self.sheet = sheet          # номер листа: от него зависит кипение линии
        self.boil_amp = boil_amp
        self.light_dir = light_dir
        self.anchor = tuple(anchor)
        self.shade_tex, self.line_tex = shade_tex, line_tex
        self._k = 0

    def _b(self, q, closed=False, amp=None):
        """Кипение: каждая кривая дрожит по-своему, но одинаково в обоих проходах."""
        self._k += 1
        a = self.boil_amp if amp is None else amp
        if a <= 0:
            return np.asarray(q, np.float64)
        return boil(q, a, self.sheet * 7919 + self._k * 31, closed=closed)

    # ---- заливки
    def fill(self, polys, mat, *, keep=None, clip=None, soft=0.0, alpha=1.0, holes=(), boil_=True):
        polys = [self._b(p, True) if boil_ else np.asarray(p) for p in polys]
        self.ops.append(('fill', polys, mat, keep, clip, soft, alpha, holes))

    def shade(self, polys, mat, *, clip=None, soft=1.2, alpha=1.0, col=None, tex='auto'):
        """Нарисованная тень формы: на свету краска mat.shade, в темноте ничего не меняет.
        tex — фактура мазка (вид, сила); 'auto' — фактура теней листа, только у тени с краем (soft ≤ 16):
        широкая мягкая растушёвка — это воздух и свет, по ней кистью не мажут."""
        polys = [self._b(p, True) for p in polys]
        if tex == 'auto':
            tex = self.shade_tex if soft <= 16 else None
        self.ops.append(('shade', polys, mat, clip, soft, alpha, col, tex))

    def tone(self, polys, lit, dark=None, *, clip=None, soft=0.0, alpha=1.0, mode='over', keep=None, tex=None):
        """Краска своего цвета в обоих проходах (румянец, щетина, внутренность рта)."""
        polys = [self._b(p, True) for p in polys]
        self.ops.append(('tone', polys, C(lit), None if dark is None else C(dark), clip, soft, alpha, mode, keep,
                         tex))

    def glow(self, polys, col, *, clip=None, soft=0.0, alpha=1.0, mode='add', dark_k=0.0, tex=None):
        """Блик или контровой свет: только на свету (в темноте — с силой dark_k)."""
        polys = [self._b(p, True) for p in polys]
        self.ops.append(('glow', polys, C(col), clip, soft, alpha, mode, dark_k, tex))

    def dots(self, xy, r, lit, dark=None, *, clip=None, alpha=1.0, soft=0.0, mode='over'):
        self.ops.append(('dots', np.asarray(xy, np.float64), r, C(lit), None if dark is None else C(dark), clip,
                         alpha, soft, mode))

    def stamp(self, text, xy, width, lit, dark=None, *, alpha=0.6, rot=0.0, clip=None, font='Caveat[wght].ttf'):
        """Надпись (подпись автора, бирки): xy — центр, width — ширина в мировых единицах."""
        self.ops.append(('stamp', text, tuple(xy), width, C(lit), None if dark is None else C(dark), alpha, rot,
                         clip, font))

    # ---- линии
    def line(self, q, w, mat=None, *, lit=None, dark=None, tin=0.18, tout=0.3, wmin=0.08, prof=None, lk=0.0,
             wn=0.15, alpha=1.0, clip=None, closed=False, cap=True, boil_=True, tex='auto'):
        """Линия тушью с нажимом. w — ширина в мировых единицах; lk — утяжеление со стороны тени."""
        q = self._b(q, closed) if boil_ else np.asarray(q, np.float64)
        lc = C(lit) if lit is not None else mat.line
        dc = C(dark) if dark is not None else (mat.line_dark if mat is not None else lc * 0.3)
        self.ops.append(('line', q, w, lc, dc, dict(tin=tin, tout=tout, wmin=wmin, prof=prof, lk=lk, wn=wn,
                                                    seed=self.sheet * 13 + self._k, cap=cap, closed=closed),
                         alpha, clip, self.line_tex if tex == 'auto' else tex))

    def strokes(self, qs, w, lit, dark=None, *, tin=0.1, tout=0.6, wmin=0.05, alpha=1.0, clip=None, mode='over',
                tex=None):
        """Пачка мазков одним цветом (мех, волосы, щетина): одна маска, без двойного наложения."""
        qs = [self._b(q, amp=self.boil_amp * 0.6) for q in qs]
        ws = np.broadcast_to(np.asarray(w, np.float64), (len(qs),))
        self.ops.append(('strokes', qs, ws, C(lit), None if dark is None else C(dark),
                         dict(tin=tin, tout=tout, wmin=wmin), alpha, clip, mode, tex))

    # ---- рендер
    def render(self, P, which):
        """which: 'lit' или 'dark'."""
        L = which == 'lit'
        apx = tuple(P.P([self.anchor])[0])

        def T(t):
            return None if t is None else (t[0], t[1], apx)

        for op in self.ops:
            kind = op[0]
            if kind == 'fill':
                _, polys, m, keep, clip, soft, alpha, holes = op
                col = m.lit if L else m.dark
                if len(polys) == 1:
                    P.shape(polys[0], col, smooth=False, holes=holes, emissive=True, var=m.var, gran=m.gran, anchor=apx,
                            edge=m.edge if L else 0.0, soft=soft, alpha=alpha, clip=clip, keep=keep)
                else:
                    for p in polys:
                        P.shape(p, col, smooth=False, emissive=True, var=m.var, gran=m.gran, anchor=apx,
                                edge=m.edge if L else 0.0, soft=soft, alpha=alpha, clip=clip, keep=keep)
            elif kind == 'shade':
                _, polys, m, clip, soft, alpha, col, tex = op
                if not L:
                    continue
                c = m.shade if col is None else C(col)
                P.fill(polys, c, alpha=alpha, soft=soft, clip=clip, tex=T(tex))
            elif kind == 'tone':
                _, polys, lit, dark, clip, soft, alpha, mode, keep, tex = op
                c = lit if L else (dark if dark is not None else None)
                if c is None:
                    continue
                if keep:
                    for p in polys:
                        P.shape(p, c, smooth=False, emissive=True, soft=soft, alpha=alpha, clip=clip, keep=keep,
                                mode=mode)
                else:
                    P.fill(polys, c, alpha=alpha, soft=soft, clip=clip, mode=mode, tex=T(tex))
            elif kind == 'glow':
                _, polys, col, clip, soft, alpha, mode, dk, tex = op
                a = alpha if L else alpha * dk
                if a <= 0:
                    continue
                P.fill(polys, col, alpha=a, soft=soft, clip=clip, mode=mode, tex=T(tex))
            elif kind == 'dots':
                _, xy, r, lit, dark, clip, alpha, soft, mode = op
                c = lit if L else dark
                if c is None or len(xy) == 0:
                    continue
                P.dots(xy, r, c, alpha=alpha, clip=clip, lit=False, soft=soft, mode=mode)
            elif kind == 'stamp':
                _, text, xy, width, lit, dark, alpha, rot, clip, font = op
                c = lit if L else dark
                if c is not None:
                    P.stamp(text, xy, width, c, alpha=alpha, rot=rot, clip=clip, font=font, lit=False)
            elif kind == 'line':
                _, q, w, lc, dc, kw, alpha, clip, tex = op
                qp = P.P(q)
                lp = self.light_dir
                polys = stroke_poly(qp, P.S(w), light=lp, **kw)
                if polys:
                    P._fill_px(polys, lc if L else dc, alpha, clip, tex=T(tex))
            elif kind == 'strokes':
                _, qs, ws, lit, dark, kw, alpha, clip, mode, tex = op
                c = lit if L else dark
                if c is None:
                    continue
                polys = []
                for q, w in zip(qs, ws):
                    pp = stroke_poly(P.P(q), P.S(w), cap=False, **kw)
                    if pp:
                        polys += pp
                if polys:
                    P._fill_px(polys, c, alpha, clip, mode=mode, tex=T(tex))


def composite(dark_buf, lit_buf, M):
    """Смешать проходы по маске света M (H, W) 0..1. Буферы предумножены, альфа общая."""
    m = M[..., None]
    return dark_buf * (1 - m) + lit_buf * m
