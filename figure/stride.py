"""Шаг живого человека: усреднённые обороты ходьбы и бега из записей (figure/data/gait.npz).

Оборот — от касания пятки до следующего касания той же пяткой, фаза 0…1. Хранятся повороты всего
тела, ход таза и путь стопы; всё в долях длины ноги. Ходьба собрана из 314 оборотов 18 человек,
бег — из 32 оборотов четверых; колено в опоре сверено с нормой походки (Schwartz и др., 2008).
Как собрано — tools/cmu_moves.py.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .mocap import orthonormal

LEG = 0.829  # м, нога эталонного скелета
WALKING = ("slow", "walk", "brisk")
RUNNING = ("jog", "run")
BREAK = 2.05  # м/с: быстрее человек сам переходит на бег


@dataclass
class Cycle:
    v: float  # скорость, длин ноги в секунду
    T: float  # длительность оборота, с
    step: float  # длина шага, долей ноги
    lift: float  # доля оборота, которую стопа на полу
    lead: float  # таз отстаёт от следов, шагов
    track: float  # стопа от оси пути, долей ноги
    toe_out: float  # разворот носка (правая стопа), градусы
    R: np.ndarray  # (n, 13, 3, 3): повороты mocap.BODY, таз — относительно курса
    off: np.ndarray  # (n, 3): таз — вбок, вперёд от равномерного хода, высота
    pitch: np.ndarray
    toe: np.ndarray
    go: np.ndarray
    up: np.ndarray
    side: np.ndarray

    def __post_init__(self):
        self.mean = orthonormal(self.R.mean(0))  # средняя поза шага: от неё считается размах

    def _ij(self, ph):
        n = len(self.R)
        x = (ph % 1.0) * n
        i = int(x) % n
        return i, (i + 1) % n, x - int(x)

    def body(self, ph):
        i, j, w = self._ij(ph)
        return orthonormal(self.R[i] * (1 - w) + self.R[j] * w), self.off[i] * (1 - w) + self.off[j] * w

    def foot(self, ph):
        """Тангаж и сгиб пальцев в фазе ph (0 — касание этой стопы)."""
        i, j, w = self._ij(ph)
        return self.pitch[i] * (1 - w) + self.pitch[j] * w, self.toe[i] * (1 - w) + self.toe[j] * w

    def swing(self, ph):
        """Перенос: доля пути, подъём и вынос в сторону. За концом оборота стопа уже дошла."""
        n = len(self.go)
        x = min(ph, 1.0) * n
        i = min(int(x), n - 1)
        w = x - i
        nxt = (1.0, 0.0, 0.0) if i == n - 1 else (self.go[i + 1], self.up[i + 1], self.side[i + 1])
        return tuple(a * (1 - w) + b * w for a, b in zip((self.go[i], self.up[i], self.side[i]), nxt))


@lru_cache(None)
def table():
    d = np.load(Path(__file__).parent / "data" / "gait.npz")
    out = {}
    for nm in sorted({k.split(".")[0] for k in d.files}):
        g = {k.split(".")[1]: d[k] for k in d.files if k.startswith(nm + ".")}
        g["off"] = _heavy(g["off"].astype(float))
        ab = g.pop("R").reshape(len(g["pitch"]), 13, 3, 2) / 20000.0
        R = orthonormal(np.concatenate([ab, np.cross(ab[..., 0], ab[..., 1])[..., None]], -1))
        c = Cycle(R=R, **{k: float(v) if v.ndim == 0 else v.astype(float) for k, v in g.items()})
        out[nm] = c if nm in RUNNING else _pushed(c)
    return out


def _pushed(c):
    """Толчок задней ногой. Датчик на лодыжке считает стопу оторвавшейся рано, пока носок ещё давит в
    пол, и колено в записи прямое до самого отрыва, а потом прыгает. У людей пятка к этому моменту
    уже высоко, а колено согнуто на 30–35° (Schwartz и др., 2008) — докатываем стопу через носок."""
    x = np.arange(len(c.pitch)) / len(c.pitch)
    top = c.lift + 0.03
    e = np.clip((x - top + 0.18) / 0.18, 0, 1)
    f = np.clip(1 - (x - top) / 0.12, 0, 1)
    d = 22.0 * float(np.clip(c.step - 0.2, 0, 0.8)) * np.where(x < top, e * e * (3 - 2 * e), f * f * (3 - 2 * f))
    return replace(c, pitch=c.pitch - d, toe=c.toe + d)


def _heavy(off):
    """Ход таза по высоте без дрожи: у массы в десятки килограммов есть только два размаха за шаг.
    Всё, что чаще, — шум датчика: на одной-двух записях он давал ускорение больше земного."""
    f = np.fft.rfft(off[:, 2])
    f[5:] = 0
    return np.column_stack([off[:, :2], np.fft.irfft(f, len(off))])


STYLES = tuple(k for k in ("sad", "old", "heavy", "jaunty", "proud", "shy", "cool", "happy", "lady", "teen", "aching",
                           "hurried", "slack"))  # fmt: skip


def _mix(a, b, w):
    if w <= 0 or a is b:
        return a
    if w >= 1:
        return b
    f = lambda k: getattr(a, k) * (1 - w) + getattr(b, k) * w  # noqa: E731
    keys = ("v", "T", "step", "lift", "lead", "track", "toe_out", "off", "pitch", "toe", "go", "up", "side")
    return Cycle(R=orthonormal(f("R")), **{k: f(k) for k in keys})


@lru_cache(256)
def cycle(speed, style="", run=None):
    """Шаг для скорости speed (м/с в пересчёте на эталонный рост). style — характер из STYLES."""
    T = table()
    if style:
        if style not in T:
            raise ValueError(f"нет характера походки {style!r}; есть: {', '.join(STYLES)}")
        return T[style]
    names = RUNNING if (speed > BREAK if run is None else run) else WALKING
    v = [T[n].v * LEG for n in names]
    i = int(np.clip(np.searchsorted(v, speed) - 1, 0, len(v) - 2))
    w = float(np.clip((speed - v[i]) / (v[i + 1] - v[i]), 0, 1))
    return _mix(T[names[i]], T[names[i + 1]], w)


def retimed(c, lift):
    """Тот же шаг с другой долей опоры: касания и отрывы сдвигаются, остальное растягивается между ними."""
    n, at, maps = len(c.R), c.lift, []
    while abs(lift - at) > 1e-4:
        to = at + float(np.clip(lift - at, -0.04, 0.04))
        maps.append((at - to) / np.sin(2 * np.pi * (to - 0.5)) ** 2)
        at = to
    x = np.arange(n) / n
    for b in reversed(maps):
        x = x + b * np.sin(2 * np.pi * x) ** 2
    x = np.clip(x, 0, 1) * n

    def take(a, end=None):
        a = np.concatenate([a, a[:1] if end is None else np.full((1, *a.shape[1:]), end)])
        i = np.minimum(x.astype(int), n - 1)
        w = (x - i).reshape(-1, *[1] * (a.ndim - 1))
        return a[i] * (1 - w) + a[i + 1] * w

    return replace(c, lift=lift, R=orthonormal(take(c.R)), off=take(c.off), pitch=take(c.pitch), toe=take(c.toe), go=take(c.go, 1.0), up=take(c.up), side=take(c.side))


def fitted(c, step, plain):
    """Шаг c, сделанный длиной step (долей ноги). Шире, чем в записи, человек шагает иначе: раньше
    отрывает заднюю стопу и дальше выносит переднюю — это берётся из обычного шага plain. Таз ходит
    вверх-вниз как маятник: размах растёт с квадратом длины шага."""
    q = step / c.step
    if q > 1.02 and c is not plain:
        w = min(float(np.log2(q)), 1.0)
        w = w * w * (3 - 2 * w)
        c = retimed(c, c.lift * (1 - w) + plain.lift * w)
        p = retimed(plain, c.lift)
        k = w * min(step / plain.step, 1.0)
        mix = {m: getattr(c, m) * (1 - k) + getattr(p, m) * k for m in ("pitch", "toe", "go", "up", "side", "track")}
        c = replace(c, lead=c.lead * (1 - w) + plain.lead * w, **mix)
    off = c.off.copy()
    off[:, 2] = off[:, 2].mean() + (off[:, 2] - off[:, 2].mean()) * float(np.clip(q * q, 0.15, 1.4))
    return replace(c, off=off)


def scaled(c, arms=1.0, twist=1.0, drop=1.0):
    """Тот же шаг с другим размахом рук, скручиванием корпуса и перекосом таза."""
    if arms == twist == drop == 1.0:
        return c
    R = c.R.copy()
    for j, k in enumerate([(twist + drop) / 2, twist, twist, 1, 1] + [arms] * 8):
        if k != 1.0:
            D = c.mean[j].T @ c.R[:, j]
            R[:, j] = c.mean[j] @ _power(D, k)
    return replace(c, R=R)


def _power(D, k):
    """Поворот D (n, 3, 3), усиленный в k раз."""
    w = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1) / 2
    s = np.linalg.norm(w, axis=1)
    a = np.arctan2(s, (np.trace(D, axis1=1, axis2=2) - 1) / 2)
    return rotations(w / np.maximum(s, 1e-9)[:, None] * (a * k)[:, None])


def rotations(w):
    """Векторы поворота (n, 3), радианы → матрицы."""
    a = np.linalg.norm(w, axis=1)
    u = w / np.maximum(a, 1e-12)[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -u[:, 2], u[:, 1], -u[:, 0]
    K = K - np.swapaxes(K, 1, 2)
    s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * K @ K
