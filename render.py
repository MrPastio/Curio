"""Рендер кадров в несколько процессов и сборка видео.

Кадр задаётся одним из двух способов:
- функция frame(t) → картинка: float RGB 0..1 (как у curio) или uint8 BGR (как у cv2);
- объект shot с полем dur (секунды) и методом frame(t, res) → float RGB (старый вид сцен).

    from curio.render import render
    render(frame, 'render/сцена.mp4', dur=20, audio='wind.wav')

Что render делает сам:
- первый кадр считает в главном процессе: прогревает кэши (шум, доски под lru_cache) — процессы
  получают их готовыми — и меряет память кадра; процессов столько (но не больше CURIO_WORKERS, по умолчанию 6),
  чтобы все влезли в свободную память и в потолок CURIO_MEM_GB (по умолчанию 14 ГБ — на случай, когда процессу
  задан предел памяти, которого изнутри не видно);
- докачка (resume=True): готовые кадры не считаются заново, если не изменились параметры и код
  (хэш .py-файлов пакета сцены и curio). Кадр пишется во временный файл и переименовывается —
  оборванный рендер не оставляет битых кадров;
- склеивает mp4 со звуком; mp4 тоже появляется целиком, через временный файл.

Если ffmpeg работает в песочнице (например, flatpak), папка кадров и mp4 должны лежать там,
где он их видит (домашняя папка), а не в /tmp.
"""
import hashlib
import inspect
import json
import os
import resource
import subprocess
import sys
import time
import multiprocessing as mp

import numpy as np
import cv2

from . import _native
from .post import to_bgr8

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT = os.path.join(ROOT, 'render')
_HERE = os.path.dirname(os.path.realpath(__file__))

_FN = None


# ---------------------------------------------------------------- кадр
def as_bgr8(img):
    """Картинка кадра → uint8 BGR для записи. float — это RGB 0..1 (curio), uint8 — уже BGR (cv2)."""
    a = np.asarray(img)
    if a.dtype == np.uint8:
        if a.ndim == 3 and a.shape[2] == 4:
            a = a[..., :3]
        return np.ascontiguousarray(a)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    return to_bgr8(a[..., :3])


def frame_fn(shot, res=1.0):
    """Привести shot к функции t → картинка."""
    if hasattr(shot, 'frame') and hasattr(shot, 'dur'):
        return lambda t: shot.frame(t, res)
    if callable(shot):
        return shot
    raise TypeError('shot: нужна функция frame(t) или объект с frame(t, res) и dur')


def _init(fn):
    global _FN
    _FN = fn
    cv2.setNumThreads(1)
    _native.set_threads(1)      # кадры и так считаются в нескольких процессах


def _write(path, img):
    _native.write_png(path, as_bgr8(img), fast=True)      # через .part.png и переименование


def _one(args):
    i, t, path = args
    _write(path, _FN(t))
    return i


# ---------------------------------------------------------------- память и код
def mem_budget():
    """Сколько байт можно занять рендером: меньшее из свободной памяти и потолка CURIO_MEM_GB."""
    cap = float(os.environ.get('CURIO_MEM_GB', '14')) * 2 ** 30
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return min(cap, int(line.split()[1]) * 1024)
    except OSError:
        pass
    return cap


def _rss():
    """Пик памяти процесса, байты."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def pick_workers(per_frame, want=None, budget=None):
    """Сколько процессов запустить: каждому — память кадра, всем вместе — 80% бюджета; не больше CURIO_WORKERS
    (по умолчанию 6: машина рабочая, на ней играют) и не больше ядер без двух."""
    budget = mem_budget() if budget is None else budget
    cpu = max(1, min((os.cpu_count() or 2) - 2, int(os.environ.get('CURIO_WORKERS', '6'))))
    by_mem = int(budget * 0.8 // max(per_frame, 256 * 2 ** 20))
    n = max(1, min(cpu, by_mem))
    return n if want is None else max(1, min(want, n))


def code_key(fn):
    """Хэш кода сцены: все .py пакета, где лежит функция кадра (film.city.scene → film/), и сам curio.
    Поменялся код (в том числе собранный curio._native) — кадры считаются заново."""
    files = {os.path.realpath(_native.__file__)}
    for directory in (_HERE, os.path.join(_HERE, 'figure')):
        files.update(os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.py'))
    obj = fn.__self__ if inspect.ismethod(fn) else fn
    modname = getattr(obj, '__module__', None) or type(obj).__module__
    mod = sys.modules.get(modname)
    try:
        src = inspect.getsourcefile(mod) if mod else None
    except TypeError:
        src = None
    if src:
        top = os.path.dirname(os.path.realpath(src))
        for _ in range(max(0, modname.count('.') - 1)):
            top = os.path.dirname(top)
        for dp, dn, fs in os.walk(top):
            dn[:] = [x for x in dn if not x.startswith(('.', '__pycache__'))]
            files.update(os.path.join(dp, f) for f in fs if f.endswith('.py'))
    h = hashlib.sha1()
    for p in sorted(files):
        h.update(p.encode())
        with open(p, 'rb') as f:
            h.update(f.read())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- рендер
def still(shot, t, path, res=0.5):
    fn = frame_fn(shot, res)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _native.write_png(path, as_bgr8(fn(t)))
    return path


def render(shot, name, fps=24, res=1.0, workers=None, t0=0.0, t1=None, encode=True, crf=16, *, dur=None,
           audio=None, resume=True, frames_dir=None, key=None, quiet=False):
    """Отрендерить кадры [t0, t1) и (encode=True) склеить mp4.

    shot — функция frame(t) или объект с frame(t, res) и dur; name — имя (→ render/<имя>.mp4 рядом с curio,
    кадры в render/<имя>/) или путь к .mp4 (кадры — в скрытой папке рядом: .<имя>/); dur — длина, если у shot
    нет поля dur; workers — потолок числа процессов (None — сколько позволяют ядра и память);
    audio — звук сцены от её начала: путь к wav, curio.audio.Track или массив (n, 2) с частотой 48 кГц; при t0 > 0
    берётся с t0; короткий звук дополняется тишиной, длинный обрезается по картинке;
    resume — не считать готовые кадры заново; key — своя метка версии вместо хэша кода.
    Возвращает путь к mp4 (при encode=False — к папке кадров)."""
    fn = frame_fn(shot, res)
    if name.lower().endswith('.mp4'):
        mp4 = os.path.abspath(name)
        stem = os.path.splitext(os.path.basename(mp4))[0]
        d = frames_dir or os.path.join(os.path.dirname(mp4), '.' + stem)
    else:
        mp4 = os.path.join(OUT, f'{name}.mp4')
        d = frames_dir or os.path.join(OUT, name)
    if t1 is None:
        t1 = getattr(shot, 'dur', None) if dur is None else dur
        if t1 is None:
            raise ValueError('render: неизвестна длина — задай dur= или t1=')
    os.makedirs(d, exist_ok=True)
    n = int(round((t1 - t0) * fps))
    if fps <= 0 or n < 1:
        raise ValueError('render: нужны положительная частота и хотя бы один кадр')
    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    title = os.path.basename(mp4)

    # докачка: кадры годятся, только если совпали частота, масштаб, начало и код
    man = dict(fps=fps, res=res, t0=t0, key=key or code_key(getattr(shot, 'frame', shot)))
    mpath = os.path.join(d, 'curio-render.json')
    same = False
    if resume and os.path.exists(mpath):
        try:
            with open(mpath) as f:
                same = json.load(f) == man
        except (OSError, ValueError):
            pass
    for f in os.listdir(d):
        stem = f.removesuffix('.part.png') if f.endswith('.part.png') else f.removesuffix('.png')
        if stem == f or len(stem) < 5 or not stem.isascii() or not stem.isdigit():
            continue
        if f.endswith('.part.png') or not same:
            os.remove(os.path.join(d, f))
    with open(mpath, 'w') as f:
        json.dump(man, f)

    paths = [os.path.join(d, f'{i:05d}.png') for i in range(n)]
    todo = [(i, t0 + i / fps, paths[i]) for i in range(n) if not os.path.exists(paths[i])]
    if len(todo) < n:
        log(f'{title}: готово {n - len(todo)} кадров из {n}, досчитываю {len(todo)}')
    if todo:
        st = time.time()
        # первый кадр — здесь: прогрев кэшей для процессов и замер памяти кадра
        r0 = _rss()
        cv2.setNumThreads(1)
        _write(todo[0][2], fn(todo[0][1]))
        # пик RSS растёт только сверх прежнего пика: если кэши уже были прогреты, прирост мал —
        # тогда берём четверть всего процесса (после fork общие страницы не копируются)
        per = max(_rss() - r0, _rss() // 4)
        nw = pick_workers(per * 1.3 + 300 * 2 ** 20, workers)
        rest = todo[1:]
        log(f'{title}: {len(todo)} кадров; первый за {time.time() - st:.1f} с, память кадра ~{per / 2 ** 30:.1f} ГБ, '
            f'процессов {nw}')
        if rest:
            # Подряд идущие кадры — одному процессу: кэши по времени (инерция ткани) переиспользуются.
            cs = int(np.clip(len(rest) // (nw * 3), 2, 16))
            with mp.get_context('fork').Pool(nw, initializer=_init, initargs=(fn,)) as pool:
                for k, _ in enumerate(pool.imap_unordered(_one, rest, chunksize=cs), 2):
                    if k % 24 == 0:
                        el = time.time() - st
                        log(f'  {k}/{len(todo)} кадров, {el:.0f} с, осталось ~{el / k * (len(todo) - k):.0f} с')
        el = time.time() - st
        log(f'{title}: {len(todo)} кадров за {el:.0f} с ({el / len(todo) * nw:.2f} с/кадр на процесс)')
    if encode:
        return encode_mp4(d, mp4, fps, crf, _audio_file(audio, d), t0, frames=n)
    return d


def _audio_file(audio, d):
    """Звук для склейки: путь как есть; Track или массив — записать в папку кадров (audio.wav)."""
    if audio is None or isinstance(audio, (str, os.PathLike)):
        return audio
    from . import audio as A
    tr = audio
    if not isinstance(audio, A.Track):
        x = np.asarray(audio, np.float64)
        tr = A.Track(len(x) / A.SR)
        tr.put(0, x)
    return tr.write(os.path.join(d, 'audio.wav'))


def encode_mp4(d, path, fps=24, crf=16, audio=None, audio_from=0.0, *, frames=None):
    """Склеить кадры 00000.png… в mp4 (H.264, yuv420p, faststart), со звуком, если задан (wav с audio_from
    секунды; длина звука подгоняется под картинку: тишина в конце или обрезка)."""
    tmp = os.path.splitext(path)[0] + '.part.mp4'
    cmd = ['ffmpeg', '-v', 'error', '-y', '-xerror', '-framerate', str(fps)]
    # При сокращении сцены в кэше могут оставаться кадры длинной версии.
    if frames is not None:
        cmd += ['-t', f'{frames / fps:.9f}']
    cmd += ['-i', os.path.join(d, '%05d.png')]
    if audio:
        if audio_from:
            cmd += ['-ss', f'{audio_from:.6f}']
        cmd += ['-i', os.path.abspath(os.fspath(audio)), '-map', '0:v', '-map', '1:a', '-af', 'apad',
                '-c:a', 'aac', '-b:a', '256k', '-shortest']
    cmd += ['-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', tmp]
    try:
        subprocess.run(cmd, check=True)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, path)
    return path
