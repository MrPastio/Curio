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

Источник — путь к видео, папка с PNG/JPG или список кадров (uint8 BGR или float RGB 0..1).
Считает ядро curio._native; видео декодирует ffmpeg. Та же проверка — команда `curio qc`.
"""
import argparse
from itertools import islice
import os
import sys

import numpy as np

from . import _native

THR = 8 / 255          # видимое изменение яркости; шум кодека h264 (crf ≤ 18) заметно ниже
CUT = 0.5              # склейка: меняется больше половины пикселей…
CUT_COARSE = 0.04      # …и меняется крупный план (кадр, уменьшенный в 32 раза): дрожь и рябь там исчезают

Report = _native.QcReport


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


def ripple(src, *, thr=THR, static=None, start=0.0, stop=None, fps=24.0, scale=1.0, cell=64):
    """Прогнать ролик и вернуть Report. static — что обязано стоять (рамки в пикселях или маска)."""
    rects = mask = None
    if isinstance(static, np.ndarray):
        mask = np.ascontiguousarray(static, np.float32)
    elif static is not None:
        rects = [tuple(float(v) for v in r) for r in static]
    if isinstance(src, (str, os.PathLike)):
        return _native.qc_ripple_path(os.fspath(src), thr, cell, scale, rects, mask, start, stop, fps)
    acc = _native.QcRipple(thr, cell, scale, rects, mask)
    i0, i1 = int(round(start * fps)), None if stop is None else int(round(stop * fps))
    for img in islice(src, i0, i1):
        acc.push(img)
    return acc.finish()


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m curio.qc', description='Проверка ролика на рябь.')
    ap.add_argument('src', help='видео, папка с кадрами')
    ap.add_argument('--heat', help='куда сохранить карту (PNG)')
    ap.add_argument('--static', nargs='+', default=None, help='рамки, которые обязаны стоять: x0,y0,x1,y1')
    ap.add_argument('--from', dest='start', type=float, default=0.0, help='с какой секунды')
    ap.add_argument('--to', dest='stop', type=float, default=None, help='по какую секунду')
    ap.add_argument('--fps', type=float, default=24.0, help='частота для папки кадров')
    ap.add_argument('--scale', type=float, default=1.0, help='масштаб анализа (0.5 — вдвое быстрее)')
    ap.add_argument('--thr', type=float, default=THR * 255, help='порог видимого изменения, уровни 0..255')
    ap.add_argument('--max-static', type=float, default=None,
                    help='провал (код 1), если в зоне static меняется больше этой доли пикселей')
    a = ap.parse_args(argv)
    if a.max_static is not None and (not a.static or not 0 <= a.max_static <= 1):
        ap.error('для --max-static нужны --static и предел от 0 до 1')
    try:
        static = [tuple(float(v) for v in s.split(',')) for s in a.static] if a.static else None
        r = ripple(a.src, thr=a.thr / 255, static=static, start=a.start, stop=a.stop, fps=a.fps, scale=a.scale)
    except (ValueError, TypeError, OSError) as exc:
        ap.error(str(exc))
    if a.max_static is not None and r.n < 2:
        ap.error('для --max-static нужны хотя бы два кадра')
    print(r.summary())
    if a.heat:
        print('карта:', r.save_heat(a.heat))
    if a.max_static is not None and any(z['worst'] > a.max_static for z in r.stat()['static']):
        print(f'ПРОВАЛ: неподвижная зона меняется больше {a.max_static:.2%}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
