"""Проверка ролика на рябь: где кадр меняется, хотя должен стоять.

Многие дефекты видны только в движении: перепечатка рисунка,
дрожь тонких линий, муар, шум, приклеенный к экрану. Глазом по стоп-кадрам этого не видно, поэтому
ролик проверяется числами и картой.

Что меряется (яркость 0..1, порог thr — изменение, которое уже видно глазом):
- change — доля пикселей, изменившихся между соседними кадрами. Тепловая карта change показывает,
  что «живёт»: в гравюре неподвижное (небо, дома) должно быть чёрным на карте;
- flicker — «туда-обратно» (A→B→A за три кадра): пиксель скачет и возвращается. Так выглядят дрожь
  линии, мерцание тонкого штриха, зерно по кадрам. У ровного движения flicker мал, у снега — редкие точки
  по всему кадру, у ряби — плотные пятна;
- held — переходы без изменений между живыми соседями: рисунок «на двойках» (в гравюре дёргается);
- static — зоны, которые обязаны стоять (рамки или маска): доля изменившихся пикселей в худшем переходе;
- cuts — склейки (меняется больше половины кадра и его крупный план): в статистику не входят.
  Дрожь во весь кадр (зерно по кадрам, перепечатка) склейкой не считается: в уменьшенном кадре её нет.

    python -m curio.qc ролик.mp4 [--heat карта.png] [--static x0,y0,x1,y1 ...] [--from 3 --to 6]
    from curio.qc import ripple; r = ripple('ролик.mp4', static=[(40, 40, 530, 200)]); print(r.summary())

Источник — путь к видео, папка с PNG/JPG или список кадров (uint8 BGR из cv2 или float RGB 0..1).
"""
import argparse
import os
import sys

import numpy as np
import cv2

THR = 8 / 255          # видимое изменение яркости; шум кодека h264 (crf ≤ 18) заметно ниже
CUT = 0.5              # склейка: меняется больше половины пикселей…
CUT_COARSE = 0.04      # …и меняется крупный план (кадр, уменьшенный в 32 раза): дрожь и рябь там исчезают


# ---------------------------------------------------------------- чтение
def luma(img):
    """Кадр → яркость float32 0..1. Порядок каналов не важен: берётся среднее."""
    a = np.asarray(img)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    elif a.dtype == np.uint16:
        a = a.astype(np.float32) / 65535.0
    else:
        a = a.astype(np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    return a


def frames(src, start=0.0, stop=None, fps=24.0, scale=1.0):
    """Кадры источника как яркость. start/stop — секунды (для папки и списка — по fps)."""
    def out(a):
        a = luma(a)
        if scale != 1.0:
            a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return a

    if isinstance(src, (str, os.PathLike)) and os.path.isdir(src):
        names = sorted(f for f in os.listdir(src) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')))
        i0, i1 = int(round(start * fps)), None if stop is None else int(round(stop * fps))
        for f in names[i0:i1]:
            img = cv2.imread(os.path.join(src, f), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise OSError(f'не читается кадр {f}')
            yield out(img)
    elif isinstance(src, (str, os.PathLike)):
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise OSError(f'не открывается видео {src}')
        vfps = cap.get(cv2.CAP_PROP_FPS) or fps
        i0, i1 = int(round(start * vfps)), None if stop is None else int(round(stop * vfps))
        i = 0
        try:
            while True:
                ok, img = cap.read()
                if not ok or (i1 is not None and i >= i1):
                    break
                if i >= i0:
                    yield out(img)
                i += 1
        finally:
            cap.release()
    else:
        seq = list(src)
        i0, i1 = int(round(start * fps)), None if stop is None else int(round(stop * fps))
        for img in seq[i0:i1]:
            yield out(img)


# ---------------------------------------------------------------- отчёт
class Report:
    def __init__(self, shape, thr, cell, zones):
        self.shape, self.thr, self.cell, self.zones = shape, thr, cell, zones
        self.n = 0
        self.change = []          # доля изменившихся пикселей по переходам
        self.flicker = []         # доля «туда-обратно» по тройкам кадров
        self.cuts = []            # номера переходов-склеек
        self.static = [[] for _ in zones]   # доля изменившихся в каждой обязательной зоне по переходам
        self.heat_change = np.zeros(shape, np.float32)
        self.heat_flicker = np.zeros(shape, np.float32)
        self._n_change = 0        # переходы, вошедшие в карту (без склеек)
        self._n_flicker = 0
        self.ref = None           # средний кадр — подложка карты

    # --- сводка
    @property
    def held(self):
        """Доля переходов «стоит, хотя соседи живут» — признак рисунка на двойках."""
        c = np.asarray(self.change)
        if len(c) < 3:
            return 0.0
        live = c > 1e-4
        hold = ~live[1:-1] & live[:-2] & live[2:]
        return float(hold.mean())

    def stat(self):
        c = np.asarray([x for i, x in enumerate(self.change) if i not in self.cuts] or [0.0])
        f = np.asarray(self.flicker or [0.0])
        hc = self.heat_change / max(1, self._n_change)
        hf = self.heat_flicker / max(1, self._n_flicker)
        st = []
        for (name, _, _), v in zip(self.zones, self.static):
            v = np.asarray(v or [0.0])
            st.append(dict(zone=name, worst=float(v.max()), worst_at=int(v.argmax()), mean=float(v.mean())))
        return dict(frames=self.n, change_mean=float(c.mean()), change_max=float(c.max()),
                    flicker_mean=float(f.mean()), flicker_max=float(f.max()), flicker_at=int(f.argmax()) + 1,
                    still_share=float((hc < 0.02).mean()), held=self.held, cuts=list(self.cuts),
                    hot=self.hot_cells(hf), static=st)

    def hot_cells(self, hf=None, top=5):
        """Клетки сетки с самой плотной дрожью: [(x0, y0, x1, y1, доля кадров×пикселей)]."""
        hf = self.heat_flicker / max(1, self._n_flicker) if hf is None else hf
        H, W = hf.shape
        c = self.cell
        gh, gw = H // c, W // c
        if gh == 0 or gw == 0:
            return []
        g = hf[:gh * c, :gw * c].reshape(gh, c, gw, c).mean((1, 3))
        idx = np.argsort(g, axis=None)[::-1][:top]
        out = []
        for k in idx:
            y, x = divmod(int(k), gw)
            if g[y, x] <= 0:
                break
            out.append((x * c, y * c, (x + 1) * c, (y + 1) * c, float(g[y, x])))
        return out

    def summary(self):
        s = self.stat()
        lines = [f'кадров {s["frames"]}, склеек {len(s["cuts"])}',
                 f'меняется за кадр: в среднем {s["change_mean"]:.2%}, максимум {s["change_max"]:.2%}',
                 f'«туда-обратно» за кадр: в среднем {s["flicker_mean"]:.3%}, максимум {s["flicker_max"]:.3%}'
                 f' (кадр {s["flicker_at"]})',
                 f'стоит весь ролик (меняется реже 2% переходов): {s["still_share"]:.1%} кадра',
                 f'на двойках: {s["held"]:.0%} переходов']
        for z in s['static']:
            lines.append(f'зона {z["zone"]}: в худшем переходе меняется {z["worst"]:.2%} (переход {z["worst_at"]}),'
                         f' в среднем {z["mean"]:.3%}')
        if s['hot']:
            lines.append('где дрожит сильнее всего (x0,y0–x1,y1: доля):')
            lines += [f'  {a},{b}–{c},{d}: {v:.2%}' for a, b, c, d, v in s['hot']]
        return '\n'.join(lines)

    def heat(self, gain=None):
        """Картинка BGR uint8: тусклый кадр, поверх — что меняется (синий) и что дрожит (красный)."""
        hc = self.heat_change / max(1, self._n_change)
        hf = self.heat_flicker / max(1, self._n_flicker)
        if gain is None:
            gain = 1.0 / max(1e-6, float(np.percentile(hf[hf > 0], 99)) if (hf > 0).any() else 1.0)
        base = (self.ref if self.ref is not None else np.zeros(self.shape, np.float32)) * 0.45
        img = np.repeat(base[..., None], 3, -1)
        blue = np.clip(np.sqrt(hc) * 1.2, 0, 1)
        red = np.clip(hf * gain, 0, 1)
        img[..., 0] = np.maximum(img[..., 0], blue * 0.9)
        img[..., 1] = np.maximum(img[..., 1], blue * 0.35)
        img = img * (1 - red[..., None]) + np.array([0.15, 0.25, 1.0], np.float32) * red[..., None]
        for _, _, rect in self.zones:
            if rect is not None:
                x0, y0, x1, y1 = rect
                cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0.2, 1.0, 0.2), 1)
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)

    def save_heat(self, path, gain=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not cv2.imwrite(str(path), self.heat(gain)):
            raise OSError(f'не записалась карта {path}')
        return path


# ---------------------------------------------------------------- проверка
def _zones(static, shape, scale):
    """static: список рамок (x0, y0, x1, y1) в пикселях исходного кадра или маска H×W (0..1)."""
    out = []
    if static is None:
        return out
    if isinstance(static, np.ndarray):
        m = static.astype(np.float32)
        if scale != 1.0:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        out.append(('маска', m > 0.5, None))
        return out
    for r in static:
        x0, y0, x1, y1 = [int(round(v * scale)) for v in r]
        m = np.zeros(shape, bool)
        m[max(0, y0):y1, max(0, x0):x1] = True
        out.append((f'{x0},{y0}–{x1},{y1}', m, (x0, y0, x1, y1)))
    return out


def ripple(src, *, thr=THR, static=None, start=0.0, stop=None, fps=24.0, scale=1.0, cell=64):
    """Прогнать ролик и вернуть Report. static — что обязано стоять (рамки в пикселях или маска)."""
    it = frames(src, start, stop, fps, scale)
    prev2 = prev = None
    coarse_prev = None
    rep = None
    acc = None
    for cur in it:
        if rep is None:
            rep = Report(cur.shape, thr, max(8, int(cell * scale)), _zones(static, cur.shape, scale))
            acc = np.zeros(cur.shape, np.float64)
        acc += cur
        rep.n += 1
        coarse = cv2.resize(cur, (max(1, cur.shape[1] // 32), max(1, cur.shape[0] // 32)), interpolation=cv2.INTER_AREA)
        if prev is not None:
            d1 = cur - prev
            moved = np.abs(d1) > thr
            frac = float(moved.mean())
            k = len(rep.change)
            rep.change.append(frac)
            cut = frac > CUT and float(np.abs(coarse - coarse_prev).mean()) > CUT_COARSE
            if cut:
                rep.cuts.append(k)
            else:
                rep.heat_change += moved
                rep._n_change += 1
            for (_, m, _), lst in zip(rep.zones, rep.static):
                lst.append(float(moved[m].mean()) if m.any() else 0.0)
            if prev2 is not None:
                d0 = prev - prev2
                if cut or (k - 1) in rep.cuts:
                    rep.flicker.append(0.0)
                else:
                    a0, a1 = np.abs(d0), np.abs(d1)
                    back = (a0 > thr) & (a1 > thr) & (d0 * d1 < 0) & (np.abs(cur - prev2) < 0.5 * np.minimum(a0, a1))
                    rep.flicker.append(float(back.mean()))
                    rep.heat_flicker += back
                    rep._n_flicker += 1
        prev2, prev, coarse_prev = prev, cur, coarse
    if rep is None:
        raise ValueError('в источнике нет кадров')
    rep.ref = (acc / rep.n).astype(np.float32)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m curio.qc', description='Проверка ролика на рябь.')
    ap.add_argument('src', help='видео, папка с кадрами')
    ap.add_argument('--heat', help='куда сохранить карту (PNG)')
    ap.add_argument('--static', nargs='*', default=None, help='рамки, которые обязаны стоять: x0,y0,x1,y1')
    ap.add_argument('--from', dest='start', type=float, default=0.0, help='с какой секунды')
    ap.add_argument('--to', dest='stop', type=float, default=None, help='по какую секунду')
    ap.add_argument('--fps', type=float, default=24.0, help='частота для папки кадров')
    ap.add_argument('--scale', type=float, default=1.0, help='масштаб анализа (0.5 — вдвое быстрее)')
    ap.add_argument('--thr', type=float, default=THR * 255, help='порог видимого изменения, уровни 0..255')
    ap.add_argument('--max-static', type=float, default=None,
                    help='провал (код 1), если в зоне static меняется больше этой доли пикселей')
    a = ap.parse_args(argv)
    static = [tuple(float(v) for v in s.split(',')) for s in a.static] if a.static else None
    r = ripple(a.src, thr=a.thr / 255, static=static, start=a.start, stop=a.stop, fps=a.fps, scale=a.scale)
    print(r.summary())
    if a.heat:
        print('карта:', r.save_heat(a.heat))
    if a.max_static is not None and any(z['worst'] > a.max_static for z in r.stat()['static']):
        print(f'ПРОВАЛ: неподвижная зона меняется больше {a.max_static:.2%}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
