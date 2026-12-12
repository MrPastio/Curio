"""Звук фильма: синтез, сведение, громкость, привязка к картинке и проверки без слуха.

Сцены синтезируют звук сами, без записей (ветер, хруст снега, дыхание, дальние голоса). Если каждая
сцена делает это по-своему и нормирует по пику, сцены звучат по-разному громко. Здесь общее:

- сигналы: `clock`, `band` (шум в полосе), `noise`, `phase`/`tone`, огибающие `env`, `hit`, `adsr`, `grains`;
- обработка через FFT (scipy не нужен): `lowpass`, `highpass`, `bandpass`, `convolve`, `room` (реверберация
  шумовым откликом, отдельным для каждого канала), `saturate`;
- `Track` — стерео-дорожка сцены: `put(время, звук, pan)`, `bed`, `fade`, `loudness`, `master` (громкость
  по EBU R128 + ограничитель пиков), `write`;
- готовые звуки зимы (`wind`, `snow_step`, `breath`) — готовые рецепты;
- события картинки: `crossings` / `contacts` — моменты, когда величина анимации пересекает уровень
  (нога коснулась снега), чтобы звук ставился по анимации, а не по подогнанным вручную числам;
- проверки: `loudness`, `onsets` (удары), `sync` (совпадают ли удары с событиями), `spectrogram` (картинка),
  `check` (сводка) — звук проверяется числами и картинкой, без прослушивания;
- `load` (wav или звук из mp4), `mux` — заменить звук готового ролика без пересчёта картинки.

    from curio import audio as A
    tr = A.Track(20)
    tr.bed(A.wind(20, level=[(0, .6), (5, 1), (20, .4)], seed=3))
    for t in A.contacts(foot_height, 0, 6): tr.put(t, A.snow_step(seed=int(t * 100)), pan=-.3)
    tr.master(-18).write('scene.wav')
    python -m curio.audio check ролик.mp4 --events 0.58,1.16 --spec спектр.png
    python -m curio.audio mux ролик.mp4 звук.wav ролик_со_звуком.mp4

Если ffmpeg работает в песочнице (например, flatpak), файлы для load/mux держать в домашней папке.
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile
import wave

import numpy as np
import cv2

SR = 48000


# ---------------------------------------------------------------- время и сигналы
def clock(d, sr=SR):
    """Время отсчётов длительности d секунд."""
    return np.arange(int(round(d * sr))) / sr


def _rng(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def noise(n, seed=0, color='white'):
    """Шум длины n с RMS 1: white, pink (−3 дБ/окт), brown (−6 дБ/окт)."""
    x = _rng(seed).normal(size=n)
    if color == 'white':
        return x / (x.std() + 1e-12)
    X = np.fft.rfft(x)
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 10.0)
    X /= np.sqrt(f) if color == 'pink' else f
    y = np.fft.irfft(X, n)
    return y / (y.std() + 1e-12)


def band(n, lo, hi, seed=0, pink=False, soft=0.35, sr=SR):
    """Шум в полосе lo..hi Гц с мягкими спадами (soft — ширина спада в октавах), RMS 1.
    Нормирован по RMS, а не по пику: громкость полос складывается честно."""
    x = _rng(seed).normal(size=n)
    f = np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0)
    lf = np.log2(f)
    s = max(soft, 1e-3) / 4
    m = 1 / (1 + np.exp(-(lf - math.log2(lo)) / s)) / (1 + np.exp(-(math.log2(hi) - lf) / s))
    if pink:
        m = m / np.sqrt(np.maximum(f, 20))
    y = np.fft.irfft(np.fft.rfft(x) * m, n)
    return y / (y.std() + 1e-12)


def phase(freq, sr=SR):
    """Фаза (рад) из частоты по времени: тон с меняющейся высотой без щелчков."""
    return 2 * math.pi * np.cumsum(np.broadcast_to(np.asarray(freq, np.float64), np.shape(freq))) / sr


def tone(freq, d=None, harmonics=(1.0,), sr=SR):
    """Тон: freq — число или массив по времени; harmonics — веса гармоник 1, 2, 3…"""
    f = np.asarray(freq, np.float64)
    if f.ndim == 0:
        f = np.full(len(clock(d, sr)), float(f))
    ph = phase(f, sr)
    return sum(w * np.sin(ph * (k + 1)) for k, w in enumerate(harmonics))


def env(t, pts):
    """Огибающая по ключам [(время, значение), …] (линейно)."""
    a = np.asarray(pts, np.float64)
    return np.interp(t, a[:, 0], a[:, 1])


def hit(t, attack=0.004, decay=10.0):
    """Удар: быстрый подъём и экспоненциальный спад (decay — 1/с)."""
    return (1 - np.exp(-np.maximum(t, 0) / max(attack, 1e-5))) * np.exp(-decay * np.maximum(t, 0))


def adsr(n, a, d, s, r, sr=SR):
    """Атака, спад, удержание (уровень s), отпускание — длительности в секундах, всего n отсчётов."""
    A, D, R = (int(v * sr) for v in (a, d, r))
    S = max(0, n - A - D - R)
    e = np.concatenate([np.linspace(0, 1, A, endpoint=False), np.linspace(1, s, D, endpoint=False),
                        np.full(S, s), np.linspace(s, 0, R)])
    return np.pad(e, (0, max(0, n - len(e))))[:n]


def grains(d, count, width=(0.0015, 0.0085), seed=0, spread=1.6, at=0.23, sr=SR):
    """Россыпь коротких зёрен (огибающая 0..1): хруст снега, треск. Зёрна гуще к началу (spread),
    в первых at секундах."""
    rs = _rng(seed)
    n = int(round(d * sr))
    out = np.zeros(n)
    for _ in range(count):
        pos = int(rs.uniform(0, 1) ** spread * sr * at)
        w = int(sr * rs.uniform(*width))
        if w > 2 and pos + w < n:
            out[pos:pos + w] += np.hanning(w) * rs.uniform(0.24, 1.0)
    return out


# ---------------------------------------------------------------- обработка (FFT)
def _apply(x, resp, sr=SR, pad=0.25):
    """Умножить спектр на resp(f) (без сдвига фазы, если resp вещественный). x — (n,) или (n, ch)."""
    x = np.asarray(x, np.float64)
    n = x.shape[0]
    m = 1 << int(math.ceil(math.log2(n + int(pad * sr) + 1)))
    f = np.fft.rfftfreq(m, 1 / sr)
    H = resp(f)
    X = np.fft.rfft(x, m, axis=0)
    H = H[:, None] if x.ndim == 2 else H
    return np.fft.irfft(X * H, m, axis=0)[:n]


def lowpass(x, f0, order=2, sr=SR):
    return _apply(x, lambda f: 1 / np.sqrt(1 + (f / f0) ** (2 * order)), sr)


def highpass(x, f0, order=2, sr=SR):
    return _apply(x, lambda f: 1 / np.sqrt(1 + (f0 / np.maximum(f, 1e-3)) ** (2 * order)), sr)


def bandpass(x, lo, hi, order=2, sr=SR):
    return highpass(lowpass(x, hi, order, sr), lo, order, sr)


def convolve(x, ir):
    """Свёртка через FFT; длина результата — len(x) + len(ir) − 1. x и ir — моно или стерео."""
    x, ir = np.asarray(x, np.float64), np.asarray(ir, np.float64)
    n = x.shape[0] + ir.shape[0] - 1
    m = 1 << int(math.ceil(math.log2(n)))
    X = np.fft.rfft(x, m, axis=0)
    I = np.fft.rfft(ir, m, axis=0)
    if X.ndim != I.ndim:
        X = X[:, None] if X.ndim == 1 else X
        I = I[:, None] if I.ndim == 1 else I
    return np.fft.irfft(X * I, m, axis=0)[:n]


def room(x, rt60=1.8, mix=0.25, seed=0, lo=150, hi=4000, predelay=0.02, width=1.0, sr=SR):
    """Реверберация: шумовой отклик с экспоненциальным спадом (rt60 — время спада на 60 дБ), свой у каждого
    канала (стерео-ширина), полоса lo..hi — даль глушит верха. Возвращает стерео длины len(x) + хвост."""
    x = np.asarray(x, np.float64)
    mono = x if x.ndim == 1 else x.mean(1)
    L = int(rt60 * sr)
    t = np.arange(L) / sr
    decay = np.exp(-6.91 * t / rt60) * np.minimum(t / 0.01, 1)
    rs = _rng(seed)
    irs = []
    for k in range(2):
        ir = bandpass(rs.normal(size=L), lo, hi, sr=sr) * decay
        ir = np.concatenate([np.zeros(int(predelay * sr) + k * int(0.007 * sr * width)), ir])
        irs.append(ir / (np.linalg.norm(ir) + 1e-12))
    m = max(len(i) for i in irs)
    ir = np.stack([np.pad(i, (0, m - len(i))) for i in irs], 1)
    wet = convolve(mono, ir)
    dry = np.zeros_like(wet)
    dry[:x.shape[0]] = x[:, None] if x.ndim == 1 else x
    if width < 1:
        c = wet.mean(1, keepdims=True)
        wet = c + (wet - c) * width
    return dry * (1 - mix) + wet * mix * 3.0


def saturate(x, drive=2.0):
    """Мягкое насыщение (tanh) с сохранением уровня тихих мест."""
    return np.tanh(x * drive) / drive


# ---------------------------------------------------------------- громкость (EBU R128 / BS.1770-4)
def _kweight(sr):
    """Коэффициенты K-фильтра (полка + ФВЧ RLB) для частоты sr — как в libebur128."""
    K = math.tan(math.pi * 1681.974450955533 / sr)
    Q = 0.7071752369554196
    Vh = 10 ** (3.999843853973347 / 20)
    Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    shelf = ((Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0), \
        (1.0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0)
    K = math.tan(math.pi * 38.13547087602444 / sr)
    Q = 0.5003270373238773
    a0 = 1 + K / Q + K * K
    hp = (1.0, -2.0, 1.0), (1.0, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0)
    return shelf, hp


def _kfilter(x, sr):
    (b1, a1), (b2, a2) = _kweight(sr)

    def resp(f):
        z = np.exp(-2j * np.pi * f / sr)
        H = 1.0
        for b, a in ((b1, a1), (b2, a2)):
            H = H * (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)
        return H
    return _apply(x, resp, sr, pad=0.5)


def _stereo(x):
    x = np.asarray(x, np.float64)
    return x[:, None] if x.ndim == 1 else x


def _blocks(x, sr, win, hop):
    """Средний квадрат K-взвешенного сигнала по блокам, сумма по каналам."""
    y = _kfilter(_stereo(x), sr)
    p = (y ** 2).sum(1)
    c = np.concatenate([[0.0], np.cumsum(p)])
    W, Hp = int(win * sr), int(hop * sr)
    if len(p) < W:
        return np.array([c[-1] / max(1, len(p))]) if len(p) else np.array([0.0])
    starts = np.arange(0, len(p) - W + 1, Hp)
    return (c[starts + W] - c[starts]) / W


def _lufs(z):
    return -0.691 + 10 * np.log10(np.maximum(z, 1e-12))


def loudness(x, sr=SR):
    """Интегральная громкость, LUFS (BS.1770-4: блоки 400 мс, абсолютный порог −70, относительный −10).
    None — тишина."""
    z = _blocks(x, sr, 0.4, 0.1)
    g = z[_lufs(z) > -70]
    if not len(g):
        return None
    g = g[_lufs(g) > _lufs(g.mean()) - 10]
    return float(_lufs(g.mean()))


def loudness_curve(x, sr=SR, win=3.0, hop=0.1):
    """Кратковременная громкость (по умолчанию окно 3 с) по времени: (времена центров, LUFS)."""
    z = _blocks(x, sr, win, hop)
    return np.arange(len(z)) * hop + win / 2, _lufs(z)


def peak_db(x):
    a = float(np.max(np.abs(x))) if np.size(x) else 0.0
    return 20 * math.log10(a) if a > 0 else -np.inf


def limit(x, ceiling_db=-1.0, window=0.005, sr=SR):
    """Ограничитель пиков с упреждением: усиление не выше ceiling/|x| в окне ±window, сглажено так,
    что пик никогда не превышает потолок (минимум по окну, потом среднее по тому же окну)."""
    x = _stereo(x)
    c = 10 ** (ceiling_db / 20)
    a = np.abs(x).max(1)
    g = np.minimum(1.0, c / np.maximum(a, 1e-12))
    if g.min() >= 1.0:
        return x
    k = max(3, int(window * sr) | 1)
    gm = cv2.erode(g[None], np.ones((1, k), np.uint8), borderType=cv2.BORDER_REPLICATE)   # float64: без перелёта
    gs = cv2.blur(gm, (k, 1), borderType=cv2.BORDER_REPLICATE)[0]
    return x * np.minimum(gs, g)[:, None]


# ---------------------------------------------------------------- дорожка
class Track:
    """Стерео-дорожка сцены длиной dur секунд. Панорама — как в сценах: L = √(1−p), R = √(1+p)."""

    def __init__(self, dur, sr=SR):
        self.sr = sr
        self.dur = dur
        self.x = np.zeros((int(round(dur * sr)), 2))

    @property
    def t(self):
        return np.arange(len(self.x)) / self.sr

    def put(self, start, sig, pan=0.0, gain=1.0):
        """Положить звук (моно или стерео) с момента start (с). Начало до 0 и конец за дорожкой обрезаются."""
        s = np.asarray(sig, np.float64)
        if s.ndim == 1:
            s = s[:, None] * np.sqrt([1 - pan, 1 + pan])
        s = s * gain
        i = int(round(start * self.sr))
        if i < 0:
            s, i = s[-i:], 0
        n = min(len(s), len(self.x) - i)
        if n > 0:
            self.x[i:i + n] += s[:n]
        return self

    def bed(self, sig, gain=1.0):
        """Подложка на всю длину (ветер, гул): стерео или моно, короче — повторится, длиннее — обрежется."""
        s = _stereo(sig) * gain
        if s.shape[1] == 1:
            s = np.repeat(s, 2, 1)
        reps = int(math.ceil(len(self.x) / max(1, len(s))))
        self.x += np.tile(s, (reps, 1))[:len(self.x)]
        return self

    def fade(self, fin=0.0, fout=0.0):
        n = len(self.x)
        if fin > 0:
            k = min(n, int(fin * self.sr))
            self.x[:k] *= np.linspace(0, 1, k)[:, None]
        if fout > 0:
            k = min(n, int(fout * self.sr))
            self.x[n - k:] *= np.linspace(1, 0, k)[:, None]
        return self

    def loudness(self):
        return loudness(self.x, self.sr)

    def master(self, lufs=-18.0, ceiling=-1.5):
        """Громкость сцены к lufs (постоянное усиление: динамика та же), пики — под ceiling дБ.
        −18 LUFS — общая громкость фильма (curio.film приводит к ней же)."""
        L = self.loudness()
        if L is not None:
            self.x *= 10 ** ((lufs - L) / 20)
        self.x = limit(self.x, ceiling, sr=self.sr)
        return self

    def write(self, path, bits=16):
        """WAV 16 или 24 бит, с треугольным дизером на 16 битах."""
        x = np.clip(self.x, -1, 1)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
        with wave.open(os.fspath(path), 'wb') as w:
            w.setnchannels(2)
            w.setframerate(self.sr)
            if bits == 24:
                v = (x * 8388607).astype('<i4')
                w.setsampwidth(3)
                w.writeframes(v.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
            else:
                rs = np.random.default_rng(0)
                d = (rs.random(x.shape) - rs.random(x.shape))
                w.setsampwidth(2)
                w.writeframes(np.clip(np.round(x * 32767 + d), -32768, 32767).astype('<i2').tobytes())
        return os.fspath(path)


# ---------------------------------------------------------------- звуки зимы
def wind(d, level=1.0, seed=0, sr=SR):
    """Ветер над лесом, стерео: низ хвои, шипение, гулкое эхо; каждый канал дышит по-своему.
    level — число или ключи [(время, уровень)]."""
    rs = _rng(seed)
    t = clock(d, sr)
    lv = env(t, level) if isinstance(level, (list, tuple)) else np.full(len(t), float(level))
    out = np.zeros((len(t), 2))
    for k, side in enumerate((-1, 1)):
        flow = 0.97 + 0.18 * np.sin(1.47 * t + side) + 0.12 * np.sin(0.43 * t + k)
        s = (band(len(t), 49, 560, rs, pink=True, soft=0.85) * 0.195
             + band(len(t), 850, 4360, rs, pink=True) * 0.057
             + band(len(t), 295, 323, rs, soft=0.23) * 0.042)
        out[:, k] = s * lv * flow * 0.3
    return out


def snow_step(level=1.0, seed=0, weight=1.0, sr=SR):
    """Шаг по снегу (0,5 с, моно): глухой удар подошвы, хруст зёрен, шорох. weight — тяжесть шага.
    Рецепт сцен 1 и 2: удар в начале, поставить ровно на касание ноги."""
    rs = _rng(seed)
    u = clock(0.5, sr)
    g = grains(0.5, 84, seed=rs, sr=sr)
    crunch = band(len(u), 1160, 6170, rs, soft=0.71)
    body = band(len(u), 52, 235, rs, pink=True)
    scuff = band(len(u), 280, 1820, rs, pink=True)
    sole = body * np.minimum(u * 170, 1) * np.exp(-u * 21) * weight
    s = 0.7 * sole + 0.33 * crunch * g * np.exp(-u * 5) + 0.28 * scuff * np.exp(-(((u - 0.14) / 0.111) ** 2))
    return s * level * 0.25


def breath(d=1.5, level=1.0, seed=0, sr=SR):
    """Выдох на морозе (моно): горло и губы, быстрый подъём, медленный спад."""
    rs = _rng(seed)
    u = clock(d, sr)
    e = (1 - np.exp(-19 * u)) * np.exp(-u * 2.7) * (1 - 0.18 * np.cos(18 * u))
    s = 0.36 * band(len(u), 241, 670, rs, pink=True, soft=1) + 0.32 * band(len(u), 610, 2550, rs, pink=True,
                                                                           soft=1.14)
    return s * e * level * 0.2


# ---------------------------------------------------------------- события картинки
def crossings(f, t0, t1, level=0.0, rate=480.0, direction='down'):
    """Моменты, когда f(t) пересекает level на [t0, t1]: 'down' — сверху вниз (нога опустилась),
    'up' — снизу вверх, 'both'. Время уточняется линейно между отсчётами (rate в секунду)."""
    ts = np.arange(t0, t1, 1 / rate)
    v = np.array([float(f(t)) for t in ts]) - level
    out = []
    for i in range(1, len(v)):
        a, b = v[i - 1], v[i]
        down, up = a > 0 >= b, a < 0 <= b
        if (direction in ('down', 'both') and down) or (direction in ('up', 'both') and up):
            out.append(float(ts[i - 1] + (ts[i] - ts[i - 1]) * a / (a - b)) if a != b else float(ts[i]))
    return out


def contacts(height, t0, t1, ground=0.5, rate=480.0, min_gap=0.15):
    """Касания: height(t) — высота ноги (или другого предмета) над опорой в любых единицах; касание — когда
    она опускается ниже ground. Близкие касания (дрожь у земли) сливаются: не чаще min_gap."""
    out = []
    for t in crossings(height, t0, t1, ground, rate, 'down'):
        if not out or t - out[-1] >= min_gap:
            out.append(t)
    return out


# ---------------------------------------------------------------- проверки
def _mono(x):
    x = np.asarray(x, np.float64)
    return x if x.ndim == 1 else x.mean(1)


def _stft(x, win=1024, hop=256):
    x = np.pad(_mono(x), (win // 2, win))
    fr = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    return np.abs(np.fft.rfft(fr * np.hanning(win), axis=1))


def onsets(x, sr=SR, hop=256, sens=1.0, min_gap=0.05, mask=0.25):
    """Моменты ударов (начала звуков), секунды: спектральный поток с адаптивным порогом.
    sens > 1 — чувствительнее. Вторичные всплески внутри звука (хруст зёрен после удара шага) отбрасываются:
    пик в пределах mask секунд после вдвое более сильного не считается новым ударом."""
    S = np.log1p(_stft(x, 1024, hop) * 100)
    flux = np.maximum(S[1:] - S[:-1], 0).sum(1)
    flux = np.concatenate([[0.0], flux])
    if flux.max() <= 0:
        return []
    k = max(3, int(0.15 * sr / hop) | 1)
    med = cv2.medianBlur(np.clip(flux / flux.max() * 255, 0, 255).astype(np.uint8)[None], min(255, k))[0]
    thr = med.astype(np.float64) / 255 * flux.max() * 1.3 + flux.mean() * 1.2 / sens
    gap = int(min_gap * sr / hop)
    end = (len(_mono(x)) / sr) - 0.02
    peaks, last = [], -gap
    for i in range(1, len(flux) - 1):
        if flux[i] > thr[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and i - last >= gap:
            t = i * hop / sr
            if t < end:
                peaks.append((t, flux[i] - thr[i]))
            last = i
    out = []
    for t, s in peaks:
        if not any(t - t2 < mask and s2 >= 2 * s for t2, s2 in out):
            out.append((t, s))
    return [t for t, _ in out]


def sync(x, events, sr=SR, tol=0.04, **kw):
    """Сверка звука с картинкой: для каждого события — ближайший удар и сдвиг (с; плюс — звук опаздывает).
    Возвращает dict: offsets, missing (событие без удара в пределах tol), median."""
    on = np.asarray(onsets(x, sr, **kw))
    rows, missing = [], []
    for e in events:
        if len(on) == 0:
            missing.append(e)
            continue
        j = int(np.argmin(np.abs(on - e)))
        d = float(on[j] - e)
        rows.append((float(e), d))
        if abs(d) > tol:
            missing.append(e)
    offs = np.array([d for _, d in rows if abs(d) <= tol])
    return dict(offsets=rows, missing=missing, median=float(np.median(offs)) if len(offs) else None,
                onsets=on.tolist())


def check(x, sr=SR, events=None):
    """Сводка звука: громкость, пик, клиппинг, тишина, громкость по времени, совпадение с событиями."""
    x = _stereo(x)
    L = loudness(x, sr)
    tc, lc = loudness_curve(x, sr)
    rep = dict(dur=len(x) / sr, lufs=L, peak_db=peak_db(x), clipped=int((np.abs(x) >= 0.999).sum()),
               quiet=[float(t) for t, v in zip(tc, lc) if v < -50][:1],
               short_term=(float(np.nanmin(lc)) if len(lc) else None, float(np.nanmax(lc)) if len(lc) else None))
    if events is not None:
        rep['sync'] = sync(x, events, sr)
    return rep


def summary(rep):
    s = [f'длина {rep["dur"]:.2f} с, громкость {rep["lufs"]:.1f} LUFS' if rep['lufs'] is not None
         else f'длина {rep["dur"]:.2f} с, тишина',
         f'пик {rep["peak_db"]:.1f} дБ, клиппинг {rep["clipped"]} отсчётов']
    if rep['short_term'][0] is not None:
        s.append(f'кратковременная громкость (3 с): от {rep["short_term"][0]:.1f} до {rep["short_term"][1]:.1f} LUFS')
    if rep['quiet']:
        s.append(f'провал в тишину (ниже −50 LUFS) с {rep["quiet"][0]:.1f} с')
    if 'sync' in rep:
        y = rep['sync']
        n = len(y['offsets'])
        s.append(f'события: {n}, без удара рядом (±40 мс): {len(y["missing"])}'
                 + (f', медианный сдвиг {y["median"] * 1000:+.0f} мс' if y['median'] is not None else ''))
        if y['missing']:
            s.append('  без удара: ' + ', '.join(f'{t:.2f}' for t in y['missing'][:12]))
    return '\n'.join(s)


def spectrogram(x, path, sr=SR, marks=None, width=1600, height=420, fmin=30, fmax=16000):
    """Спектрограмма в PNG: частота по логарифму снизу вверх, яркость — дБ; белая линия — громкость (3 с);
    marks — [(время, подпись)] события картинки (жёлтые); короткие голубые засечки внизу — найденные удары."""
    x = _mono(x)
    hop = max(64, len(x) // width)
    S = _stft(x, 2048, hop)
    f = np.fft.rfftfreq(2048, 1 / sr)
    ys = np.geomspace(fmin, fmax, height)
    idx = np.clip(np.searchsorted(f, ys), 1, len(f) - 1)
    D = 20 * np.log10(S[:, idx] + 1e-9)
    D = np.clip((D - (D.max() - 80)) / 80, 0, 1)
    img = cv2.applyColorMap((D.T[::-1] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    dur = len(x) / sr
    X = lambda t: int(round(t / max(dur, 1e-9) * (width - 1)))     # noqa: E731
    tc, lc = loudness_curve(x, sr, 0.4, 0.05) if len(x) > 0.4 * sr else ([], [])
    pts = [(X(t), int(height - 1 - np.clip((v + 60) / 60, 0, 1) * (height - 1))) for t, v in zip(tc, lc)]
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
    for t in onsets(x, sr):
        cv2.line(img, (X(t), height - 12), (X(t), height - 1), (255, 220, 80), 1)
    from .film import _ascii
    for t, lab in marks or []:
        cv2.line(img, (X(t), 0), (X(t), height - 14), (60, 220, 255), 1)
        if lab:
            cv2.putText(img, _ascii(str(lab)), (X(t) + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 220, 255), 1,
                        cv2.LINE_AA)
    bar = np.zeros((18, width, 3), np.uint8)
    for s in range(0, int(dur) + 1):
        cv2.line(bar, (X(s), 0), (X(s), 5 if s % 5 else 9), (200, 200, 200), 1)
        if s % 5 == 0:
            cv2.putText(bar, f'{s}s', (X(s) + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
    out = np.vstack([img, bar])
    if not cv2.imwrite(os.fspath(path), out):
        raise OSError(f'не записалась спектрограмма {path}')
    return os.fspath(path)


# ---------------------------------------------------------------- файлы
def _tmpdir():
    d = os.path.expanduser('~/.cache/curio')
    os.makedirs(d, exist_ok=True)
    return d


def load(path, sr=SR):
    """Звук из wav (16/24/32 бит) или из видео (через ffmpeg) → (n, 2) float, частота sr."""
    path = os.fspath(path)
    if not path.lower().endswith('.wav'):
        fd, tmp = tempfile.mkstemp(suffix='.wav', dir=_tmpdir())
        os.close(fd)
        try:
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', os.path.abspath(path), '-vn', '-ac', '2',
                            '-ar', str(sr), '-c:a', 'pcm_s16le', tmp], check=True, stdout=subprocess.DEVNULL)
            return load(tmp, sr)
        finally:
            os.remove(tmp)
    with wave.open(path, 'rb') as w:
        ch, bw, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if bw == 2:
        x = np.frombuffer(raw, '<i2').astype(np.float64) / 32768
    elif bw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        x = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        x = np.where(x >= 1 << 23, x - (1 << 24), x).astype(np.float64) / (1 << 23)
    elif bw == 4:
        x = np.frombuffer(raw, '<i4').astype(np.float64) / 2 ** 31
    else:
        raise ValueError(f'{path}: {bw * 8} бит не поддерживается')
    x = x.reshape(-1, ch)
    if ch == 1:
        x = np.repeat(x, 2, 1)
    if rate != sr:
        n2 = int(round(len(x) * sr / rate))
        ti = np.arange(n2) * rate / sr
        x = np.stack([np.interp(ti, np.arange(len(x)), x[:, k]) for k in range(2)], 1)
    return x[:, :2]


def mux(video, audio, out):
    """Заменить звук ролика: картинка копируется без пересчёта, звук — AAC 256k. audio — путь или Track."""
    video, out = os.path.abspath(os.fspath(video)), os.path.abspath(os.fspath(out))
    tmpwav = None
    if isinstance(audio, Track):
        fd, tmpwav = tempfile.mkstemp(suffix='.wav', dir=_tmpdir())
        os.close(fd)
        audio = audio.write(tmpwav)
    tmp = os.path.splitext(out)[0] + '.part.mp4'
    try:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video, '-i', os.path.abspath(audio), '-map', '0:v:0',
                        '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-shortest',
                        '-movflags', '+faststart', tmp], check=True)
        os.replace(tmp, out)
    finally:
        for p in (tmp, tmpwav):
            if p and os.path.exists(p):
                os.remove(p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m curio.audio', description='Звук фильма: проверка и замена.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='сводка звука файла (wav или видео)')
    c.add_argument('src')
    c.add_argument('--events', help='времена событий картинки через запятую — сверить с ударами')
    c.add_argument('--spec', help='куда сохранить спектрограмму (PNG)')
    m = sub.add_parser('mux', help='заменить звук ролика без пересчёта картинки')
    m.add_argument('video')
    m.add_argument('audio')
    m.add_argument('out')
    a = ap.parse_args(argv)
    if a.cmd == 'mux':
        print(mux(a.video, a.audio, a.out))
        return 0
    x = load(a.src)
    ev = [float(v) for v in a.events.split(',') if v.strip()] if a.events else None
    print(summary(check(x, events=ev)))
    if a.spec:
        print('спектрограмма:', spectrogram(x, a.spec, marks=[(t, '') for t in ev or []]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
