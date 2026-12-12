"""Сборка фильма из сцен: одна громкость, переходы, главы, лист кадров.

Каждая сцена — свой mp4 со своим звуком. Склеить их подряд нельзя: громкость
разная (сцена на −24 LUFS рядом со сценой на −18 звучит вдвое тише), размер и частота
могут отличаться. Здесь каждая сцена приводится к общему виду и общей громкости, между ними —
склейка или наплыв, у файла — главы по сценам (видны в плеере), рядом — лист кадров для просмотра.

    python -m curio.film "render/фильм.mp4" "render/01 — пролог.mp4" "render/02 — дорога.mp4" \
        --fade 0.75 --fade-in 1 --fade-out 2
    from curio.film import assemble; assemble(['a.mp4', dict(path='b.mp4', title='Дорога', end=12.5)], 'film.mp4')

Громкость: у каждой сцены меряется интегральная громкость (EBU R128) и ставится постоянное усиление до
цели (по умолчанию −18 LUFS); пики режет общий ограничитель (−2 dBFS по отсчётам; после AAC истинный пик ~−1,5 dBTP). Динамика внутри
сцены не меняется — в отличие от loudnorm, который сжимает тихое и громкое.

Если ffmpeg работает в песочнице (например, flatpak), файлы держать там, где он их видит (домашняя папка).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import cv2

SR = 48000


# ---------------------------------------------------------------- сведения о файле
def _ff(cmd):
    """Вывод ffmpeg целиком: обёртка host-spawn сливает stderr в stdout, поэтому читаем оба."""
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    return r.stdout


def probe(path):
    """Длительность, частота, размер и есть ли звук. Видео читает cv2, звук — по выводу ffmpeg."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise OSError(f'не открывается видео {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    err = _ff(['ffmpeg', '-hide_banner', '-i', path])
    m = re.search(r'Duration: (\d+):(\d+):([\d.]+)', err)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else n / fps
    return dict(dur=min(dur, n / fps) if n else dur, fps=fps, w=w, h=h, frames=n,
                audio=bool(re.search(r'Stream #\S+.*Audio:', err)))


def loudness(path, start=None, end=None):
    """Интегральная громкость (LUFS) и истинный пик (dBTP) звука файла; None — звука нет или тишина."""
    cmd = ['ffmpeg', '-nostats', '-hide_banner']
    if start:
        cmd += ['-ss', f'{start:.3f}']
    if end is not None:
        cmd += ['-to', f'{end:.3f}']
    cmd += ['-i', os.fspath(path), '-vn', '-af', 'ebur128=peak=true', '-f', 'null', '-']
    err = _ff(cmd)
    tail = err[err.rfind('Summary:'):] if 'Summary:' in err else ''
    i = re.search(r'I:\s+(-?[\d.]+|-inf) LUFS', tail)
    p = re.search(r'Peak:\s+(-?[\d.]+|-inf) dBFS', tail)
    if not i or i[1] == '-inf' or float(i[1]) < -69:
        return None
    return float(i[1]), (float(p[1]) if p and p[1] != '-inf' else None)


# ---------------------------------------------------------------- сборка
def _part(p):
    if isinstance(p, (str, os.PathLike)):
        p = dict(path=os.fspath(p))
    p = dict(p)
    p['path'] = os.path.abspath(os.fspath(p['path']))
    p.setdefault('title', re.sub(r'^\d+\s*[—-]\s*', '', os.path.splitext(os.path.basename(p['path']))[0]))
    return p


def plan(parts, fade=0.0):
    """Где каждая сцена окажется в фильме: [(начало, конец, длительность)] с учётом наплывов."""
    out, t = [], 0.0
    for i, p in enumerate(parts):
        d = p['dur']
        out.append((t, t + d, d))
        t += d - (fade if i < len(parts) - 1 else 0.0)
    return out


def assemble(parts, out, *, fps=24, size=(1920, 1080), lufs=-18.0, tp=-2.0, fade=0.0, fade_in=0.0, fade_out=0.0,
             crf=16, chapters=True, sheet=True, title=None, quiet=False):
    """Собрать фильм из сцен. parts — пути к mp4 или dict(path, title, start, end). fade — наплыв между
    сценами (с, 0 — склейка встык); fade_in/fade_out — из чёрного в начале и в чёрное в конце.
    Возвращает dict: путь, длина, усиление каждой сцены, главы, лист кадров."""
    log = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    parts = [_part(p) for p in parts]
    if not parts:
        raise ValueError('assemble: нет сцен')
    W, H = size
    for p in parts:
        info = probe(p['path'])
        s, e = p.get('start') or 0.0, p.get('end')
        e = info['dur'] if e is None else min(e, info['dur'])
        if e <= s:
            raise ValueError(f'{p["path"]}: пустой отрезок {s}–{e}')
        p.update(start=s, end=e, dur=e - s, audio=info['audio'], src=info)
        L = loudness(p['path'], s or None, e if p.get('end') is not None else None) if info['audio'] else None
        p['lufs'] = L[0] if L else None
        p['gain'] = round(lufs - L[0], 2) if L else 0.0
        log(f'  {p["title"]}: {p["dur"]:.2f} с, {info["w"]}×{info["h"]} {info["fps"]:g} к/с, звук '
            + (f'{L[0]:.1f} LUFS → усиление {p["gain"]:+.1f} дБ' if L else 'нет — тишина'))
    if fade > 0 and any(p['dur'] <= fade for p in parts):
        raise ValueError('наплыв длиннее сцены')
    spans = plan(parts, fade)
    total = spans[-1][1]

    cmd = ['ffmpeg', '-v', 'error', '-y']
    for p in parts:
        cmd += ['-i', p['path']]
    fc, vs, as_ = [], [], []
    for i, p in enumerate(parts):
        s, e = p['start'], p['end']
        fc.append(f'[{i}:v]trim=start={s:.4f}:end={e:.4f},setpts=PTS-STARTPTS,fps={fps},'
                  f'scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,'
                  f'pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuv420p[v{i}]')
        if p['audio']:
            fc.append(f'[{i}:a]atrim=start={s:.4f}:end={e:.4f},asetpts=PTS-STARTPTS,aresample={SR},'
                      f'aformat=sample_fmts=fltp:channel_layouts=stereo,volume={p["gain"]:.2f}dB,'
                      f'apad=whole_dur={p["dur"]:.4f},atrim=end={p["dur"]:.4f}[a{i}]')
        else:
            fc.append(f'anullsrc=r={SR}:cl=stereo,atrim=end={p["dur"]:.4f},aformat=sample_fmts=fltp[a{i}]')
        vs.append(f'[v{i}]')
        as_.append(f'[a{i}]')
    if len(parts) == 1:
        v, a = 'v0', 'a0'
    elif fade > 0:
        v, a = 'v0', 'a0'
        for i in range(1, len(parts)):
            off = spans[i][0]
            fc.append(f'[{v}][v{i}]xfade=transition=fade:duration={fade:.4f}:offset={off:.4f}[vx{i}]')
            fc.append(f'[{a}][a{i}]acrossfade=d={fade:.4f}:c1=tri:c2=tri[ax{i}]')
            v, a = f'vx{i}', f'ax{i}'
    else:
        fc.append(''.join(f'{x}{y}' for x, y in zip(vs, as_)) + f'concat=n={len(parts)}:v=1:a=1[vc][ac]')
        v, a = 'vc', 'ac'
    vf = []
    if fade_in > 0:
        vf.append(f'fade=t=in:st=0:d={fade_in:.4f}')
    if fade_out > 0:
        vf.append(f'fade=t=out:st={total - fade_out:.4f}:d={fade_out:.4f}')
    fc.append(f'[{v}]' + (','.join(vf) if vf else 'null') + '[vo]')
    af = []
    if fade_in > 0:
        af.append(f'afade=t=in:st=0:d={fade_in:.4f}')
    if fade_out > 0:
        af.append(f'afade=t=out:st={total - fade_out:.4f}:d={fade_out:.4f}')
    af.append(f'alimiter=limit={10 ** (tp / 20):.4f}:level=disabled')
    fc.append(f'[{a}]' + ','.join(af) + '[ao]')

    out = os.path.abspath(os.fspath(out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    stem = os.path.splitext(out)[0]
    tmp = stem + '.part.mp4'
    meta = None
    cmd += ['-filter_complex', ';'.join(fc), '-map', '[vo]', '-map', '[ao]']
    if chapters or title:
        meta = stem + '.part.ffmeta'
        with open(meta, 'w') as f:
            f.write(';FFMETADATA1\n')
            if title:
                f.write(f'title={_esc(title)}\n')
            if chapters:
                for p, (t0, t1, _) in zip(parts, spans):
                    # глава начинается с середины наплыва: там сцена уже видна
                    a0 = t0 + (fade / 2 if t0 > 0 and fade else 0)
                    f.write(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a0 * 1000)}\nEND={int(t1 * 1000)}\n'
                            f'title={_esc(p["title"])}\n')
        cmd[cmd.index('-filter_complex'):cmd.index('-filter_complex')] = ['-i', meta]
        cmd += ['-map_metadata', str(len(parts)), '-map_chapters', str(len(parts))]
    cmd += ['-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-r', str(fps),
            '-c:a', 'aac', '-b:a', '256k', '-ar', str(SR), '-movflags', '+faststart', tmp]
    log(f'сборка: {len(parts)} сцен, {total:.2f} с → {out}')
    try:
        subprocess.run(cmd, check=True)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    finally:
        if meta and os.path.exists(meta):
            os.remove(meta)
    os.replace(tmp, out)
    res = dict(path=out, dur=total, parts=[dict(title=p['title'], path=p['path'], at=t0, dur=p['dur'],
                                                lufs=p['lufs'], gain=p['gain']) for p, (t0, _, _) in zip(parts, spans)])
    if sheet:
        res['sheet'] = contact_sheet(out, stem + ' — лист кадров.jpg',
                                     marks=[(s[0], p['title']) for p, s in zip(parts, spans)])
        log(f'лист кадров: {res["sheet"]}')
    return res


def with_subtitles(video, srt, out, *, language='und'):
    """Добавить в MP4 одну отключаемую дорожку из SRT, сохранив главы, видео и звук."""
    out = os.path.abspath(os.fspath(out))
    folder = os.path.dirname(out)
    os.makedirs(folder, exist_ok=True)
    # С mov_text автошкала ffmpeg достигала 192 млн тиков/с.
    # Уже у главы в 39 секунд длительность не помещалась в поле MP4. 48 кГц
    # точно представляют как миллисекунды субтитров, так и кадры фильма в 24 fps.
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        target = os.path.join(temp, 'subs.mp4')
        subprocess.run([
            'ffmpeg', '-v', 'error', '-xerror', '-y', '-i', os.path.abspath(video), '-i', os.path.abspath(srt),
            '-map', '0:v:0', '-map', '0:a?', '-map_chapters', '0', '-map', '1:s:0',
            '-c:v', 'copy', '-c:a', 'copy', '-c:s', 'mov_text',
            '-metadata:s:s:0', 'language=' + language, '-disposition:s:0', 'default',
            '-movie_timescale', str(SR), '-movflags', '+faststart', target,
        ], check=True)
        os.replace(target, out)
    return out


def _esc(s):
    return re.sub(r'([=;#\\\n])', r'\\\1', str(s))


# ---------------------------------------------------------------- лист кадров
def contact_sheet(video, out, cols=6, rows=None, width=320, marks=None, every=None):
    """Лист кадров для просмотра: сетка кадров с временем; marks [(время, подпись)] — начала сцен,
    по кадру на каждое начало плюс равномерно между. every — шаг в секундах вместо числа строк."""
    info = probe(video)
    dur = info['dur']
    if every:
        ts = list(np.arange(0, dur, every))
    else:
        n = cols * (rows or max(2, min(8, int(dur // 6) // cols + 1)))
        ts = list(np.linspace(0, dur, n, endpoint=False) + dur / n / 2)
    labels = {}
    for t, lab in marks or []:
        t = min(max(0.0, t + 0.5), dur - 0.05)      # полсекунды после начала: наплыв уже прошёл
        ts.append(t)
        labels[round(t, 3)] = lab
    ts = sorted(set(round(t, 3) for t in ts))
    cap = cv2.VideoCapture(os.fspath(video))
    h = int(round(width * info['h'] / max(1, info['w'])))
    tiles = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            continue
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        lab = f'{int(t // 60)}:{t % 60:05.2f}'
        if t in labels:
            lab += f'  {labels[t]}'
            cv2.rectangle(img, (0, 0), (width - 1, h - 1), (60, 200, 255), 3)
        cv2.rectangle(img, (0, h - 18), (width, h), (0, 0, 0), -1)
        cv2.putText(img, _ascii(lab), (4, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(img)
    cap.release()
    if not tiles:
        raise OSError(f'не читаются кадры {video}')
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    pad = 4
    rows_ = [np.hstack(sum([[t, np.zeros((h, pad, 3), np.uint8)] for t in tiles[r:r + cols]], [])[:-1])
             for r in range(0, len(tiles), cols)]
    sep = np.zeros((pad, rows_[0].shape[1], 3), np.uint8)
    img = np.vstack(sum([[r, sep] for r in rows_], [])[:-1])
    if not cv2.imwrite(os.fspath(out), img, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f'не записался лист {out}')
    return os.fspath(out)


_TR = dict(zip('абвгдеёжзийклмнопрстуфхцчшщъыьэюя', ['a', 'b', 'v', 'g', 'd', 'e', 'e', 'zh', 'z', 'i', 'y', 'k',
                                                     'l', 'm', 'n', 'o', 'p', 'r', 's', 't', 'u', 'f', 'h', 'ts',
                                                     'ch', 'sh', 'sch', '', 'y', '', 'e', 'yu', 'ya']))


def _ascii(s):
    """Шрифт cv2 — только латиница: подписи переводятся в транслит."""
    out = []
    for ch in s:
        lo = ch.lower()
        if lo in _TR:
            r = _TR[lo]
            out.append(r.capitalize() if ch != lo else r)
        elif ch in '—–':
            out.append('-')
        elif ord(ch) < 128:
            out.append(ch)
    return ''.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m curio.film', description='Собрать фильм из сцен.')
    ap.add_argument('out', help='итоговый mp4')
    ap.add_argument('parts', nargs='+', help='сцены по порядку: путь[:начало:конец] (секунды, можно пусто)')
    ap.add_argument('--fade', type=float, default=0.0, help='наплыв между сценами, с (0 — встык)')
    ap.add_argument('--fade-in', type=float, default=0.0)
    ap.add_argument('--fade-out', type=float, default=0.0)
    ap.add_argument('--lufs', type=float, default=-18.0, help='громкость фильма, LUFS')
    ap.add_argument('--fps', type=int, default=24)
    ap.add_argument('--size', default='1920x1080')
    ap.add_argument('--crf', type=int, default=16)
    ap.add_argument('--title')
    ap.add_argument('--no-sheet', action='store_true')
    a = ap.parse_args(argv)
    parts = []
    for s in a.parts:
        m = re.match(r'^(.*\.mp4)(?::([\d.]*):([\d.]*))?$', s, re.I)
        if not m:
            ap.error(f'не похоже на mp4: {s}')
        parts.append(dict(path=m[1], start=float(m[2]) if m[2] else None, end=float(m[3]) if m[3] else None))
    W, H = (int(v) for v in a.size.lower().split('x'))
    r = assemble(parts, a.out, fps=a.fps, size=(W, H), lufs=a.lufs, fade=a.fade, fade_in=a.fade_in,
                 fade_out=a.fade_out, crf=a.crf, title=a.title, sheet=not a.no_sheet)
    print(r['path'], f'{r["dur"]:.2f} с')
    return 0


if __name__ == '__main__':
    sys.exit(main())
