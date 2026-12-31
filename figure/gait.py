"""Походка фигуры: поза в момент t. Стопы ставятся IK (Plant) — опорная стоит на месте, пока не
оторвётся, поэтому ноги не скользят; переносная идёт дугой с подъёмом носка. Таз качается
вверх-вниз и к опорной ноге, плечи и руки — навстречу ногам.

Бесконечный шаг по прямой (как раньше):

    pose = walk(fig.rig, t, start=(0, 0), heading=0, g=Gait(cadence=1.8))

Проход по пути: с места, по кривой, с остановкой и разворотом в конце:

    w = go(fig.rig, [(0, 0), (150, 40), (260, 200)], t0=2.0, g=OLD, face=180)
    pose = w.pose(t)        # до t0 стоит, после w.t_end стоит лицом к face
    w.t_end                 # когда фигура встала

Разворот на месте: turn(fig.rig, at=(x, y), heading=0, to=120, t0=1.0).

Всё строится из следов: след k — (центр на пути, курс); чётные — правая стопа, нечётные — левая.
Шаг u = t·cadence: в целое u = k касается пола след k. Если след не сдвинулся с прошлого места этой
же стопы, стопа просто стоит (так получаются стойка, начало и конец шага). Таз, курс тела и
«размах» движения — гладкий кубический B-сплайн по следам: тело заранее начинает движение,
плавно входит в повороты и плавно останавливается, без рывков на стыках.

Gait задаёт характер: tired (сутулость, короткий шаг), old (мелкий шаг, руки почти не машут),
brisk (широкий шаг, бодрые руки) — пресеты внизу.
"""

from dataclasses import dataclass
from math import ceil, pi

import numpy as np

from .geom import X, Y, rx, rz, v3
from .rig import RELAXED, SIDES, Plant, Pose

STANCE = 1.2  # сколько шагов стопа на полу после касания: пятка → носок
LEAD = 0.45  # таз идёт за следами с этим отставанием (в шагах): над серединой между стопами
TURN_STEP = 40.0  # разворот на месте — не больше стольких градусов за шаг


@dataclass(frozen=True)
class Gait:
    stride: float = 0.38  # длина шага в ростах
    cadence: float = 1.8  # шагов в секунду
    lift: float = 0.045  # подъём стопы в переносе, доля роста
    bob: float = 0.012  # качание таза вверх-вниз, доля роста
    sway: float = 0.012  # к опорной ноге, доля роста
    turn: float = 6.0  # поворот таза за шаг, градусы
    arms: float = 22.0  # мах рук вперёд-назад, градусы
    lean: float = 4.0  # наклон корпуса вперёд, градусы
    width: float = 0.0  # шире/уже колея, см
    drop: float = 4.5  # таз опускается со стороны ноги в воздухе, градусы
    track: float = 0.55  # колея в долях ширины таза: человек ставит стопы почти в линию


def _ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def heading_of(d):
    """Курс, при котором фигура смотрит вдоль d (heading 0 — на +y, rz(90)·Y = −X)."""
    return float(np.degrees(np.arctan2(-d[0], d[1])))


def _fwd(h):
    return (rz(h) @ Y)[:2]


def _b3(t):
    """Кубический B-сплайн (опора |t| < 2) и его производная."""
    a = abs(t)
    if a < 1:
        return (4 - 6 * a * a + 3 * a**3) / 6, -2 * t + 1.5 * t * a
    if a < 2:
        return (2 - a) ** 3 / 6, -np.sign(t) * (2 - a) ** 2 / 2
    return 0.0, 0.0


# ── Следы ───────────────────────────────────────────────────────────────────────────────────


class Straight:
    """Бесконечный шаг по прямой: след k — start + fwd·k·stride."""

    def __init__(self, start, heading, stride):
        self.c0, self.h, self.stride = np.asarray(start[:2], float), float(heading), stride

    def __call__(self, k):
        return self.c0 + _fwd(self.h) * (k * self.stride), self.h


class Track:
    """Конечный список следов, первый — правая стопа с номером k0. За краями стопы стоят на
    своих крайних следах."""

    def __init__(self, steps, k0=-2):
        self.steps, self.k0 = [(np.asarray(c, float), float(h)) for c, h in steps], k0

    @property
    def k1(self):
        return self.k0 + len(self.steps) - 1

    def __call__(self, k):
        k0, k1 = self.k0, self.k1
        if k < k0:
            k = k0 + (k - k0) % 2
        elif k > k1:
            k = k1 - (k1 - k) % 2
        return self.steps[k - k0]


class Path:
    """Путь по полу через точки (см): центростремительный Catmull-Rom, параметр — длина."""

    def __init__(self, pts, per=24):
        P = np.asarray(pts, float)[:, :2]
        if len(P) < 2:
            raise ValueError("путь — хотя бы две точки")
        if len(P) == 2:
            D = P[0] + (P[1] - P[0]) * np.linspace(0, 1, per)[:, None]
        else:
            E = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
            seg = []
            for i in range(1, len(E) - 2):
                p0, p1, p2, p3 = E[i - 1 : i + 3]
                t0 = 0.0
                t1 = t0 + max(np.linalg.norm(p1 - p0) ** 0.5, 1e-6)
                t2 = t1 + max(np.linalg.norm(p2 - p1) ** 0.5, 1e-6)
                t3 = t2 + max(np.linalg.norm(p3 - p2) ** 0.5, 1e-6)
                for t in np.linspace(t1, t2, per, endpoint=i == len(E) - 3):
                    a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
                    a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
                    a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
                    b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
                    b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
                    seg.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
            D = np.array(seg)
        d = np.linalg.norm(np.diff(D, axis=0), axis=1)
        self.D = D[np.concatenate([[True], d > 1e-9])]
        self.s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.D, axis=0), axis=1))])
        T = np.gradient(self.D, self.s, axis=0)
        self.hs = np.degrees(np.unwrap(np.radians([heading_of(t) for t in T])))

    @property
    def length(self):
        return float(self.s[-1])

    def at(self, s):
        s = float(np.clip(s, 0, self.length))
        c = np.array([np.interp(s, self.s, self.D[:, 0]), np.interp(s, self.s, self.D[:, 1])])
        return c, float(np.interp(s, self.s, self.hs))


def _turn_steps(c, ha, hb, k_next):
    """Разворот на месте от курса ha к hb: стопы по очереди доворачивают, каждая следующая —
    дальше прошлой; последняя приставляется. Шагает первой стопа со стороны поворота; если по
    очереди выходит другая, её шаг вдвое меньше (иначе носки сходятся)."""
    d = _wrap(hb - ha)
    if abs(d) < 1e-6:
        return []
    wrong = (k_next % 2 == 0) == (d > 0)  # налево (d > 0) первой — левая (нечётная)
    w = [0.5] if wrong else []
    while sum(w) * TURN_STEP < abs(d) - 1e-6:
        w.append(1.0)
    acc, out = 0.0, []
    for x in w:
        acc += x
        out.append((c, ha + d * acc / sum(w)))
    return out + [out[-1]]


def path_steps(rig, path, g, face=None, start_heading=None):
    """Следы прохода по пути: с места (стопы рядом), короткий первый шаг, разгон, ровный шаг,
    короче перед остановкой, приставной шаг — стопы снова рядом; разворот к face на месте."""
    P = path if isinstance(path, Path) else Path(path)
    S = g.stride * rig.build.height
    c0, h0 = P.at(0)
    hs = h0 if start_heading is None else float(start_heading)
    steps = [(c0, hs), (c0, hs)]
    steps += _turn_steps(c0, hs, hs + _wrap(h0 - hs), len(steps) - 2)
    h_prev = steps[-1][1]
    Lt = P.length
    if Lt > 1e-6:
        # Профиль длин: 0.5 → 0.85 → 1 … 1 → 0.8 (от стопы, стоящей сзади), подгоняется под длину пути.
        n = 1
        while True:
            prof = [min(1.0, 0.5 + 0.35 * i, 0.8 + 0.3 * (n - 1 - i)) for i in range(n)]
            if sum(prof) * S * 1.12 >= Lt:
                break
            n += 1
        k = Lt / (sum(prof) * S)
        s = 0.0
        for p in prof:
            s += p * k * S
            c, h = P.at(s)
            h = h_prev + _wrap(h - h_prev)
            steps.append((c, h))
            h_prev = h
        steps.append(steps[-1])  # приставной: вторая стопа встаёт рядом
    if face is not None:
        c, h = steps[-1]
        steps += _turn_steps(c, h, h + _wrap(float(face) - h), len(steps) - 2)
    return Track(steps, k0=-2)


# ── Движение ────────────────────────────────────────────────────────────────────────────────


def _same(a, b):
    return np.linalg.norm(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6


class Walk:
    """Фигура идёт по следам: pose(t). u0 — шаг в момент t0."""

    def __init__(self, rig, track, g: Gait = Gait(), t0=0.0, u0=0.0):
        self.rig, self.track, self.g, self.t0, self.u0 = rig, track, g, t0, u0

    def u(self, t):
        return (t - self.t0) * self.g.cadence + self.u0

    @property
    def t_end(self):
        """Когда фигура встала окончательно (таз и стопы замерли)."""
        tr = self.track
        if not isinstance(tr, Track):
            return float("inf")
        # Таз — B-сплайн по следам: замирает, когда все следы в его окне (x−2, x+2) одинаковы.
        m = max((j for j in range(tr.k0, tr.k1) if not _same(tr(j), tr(j + 1))), default=tr.k0 - 2)
        u = max(m + 2 + LEAD, tr.k1 + 0.18)  # 0.18 — стопа после касания ложится на пол
        return self.t0 + (u - self.u0) / self.g.cadence

    # — следы и стопы —

    def _spot(self, k, n):
        c, h = self.track(k)
        ax = self.rig.rest[f"ankle.{n}"][0]
        # На ходу колея узкая, у стоящего стопы под тазом: переходит вместе с длиной шага.
        near = [np.linalg.norm(self.track(k + d)[0] - self.track(k + d - 1)[0]) for d in (0, 1)]
        go = _ease(min(near) / (0.5 * self.g.stride * self.rig.build.height))
        ax = ax * (1 - go * (1 - self.g.track)) + SIDES[n] * self.g.width / 2
        return v3(c[0], c[1], 0) + rz(h) @ X * ax, h - SIDES[n] * 5

    def _move(self, k, n):
        """Насколько стопа шла на след k с прошлого следа: 0 — стояла, 1 — полный шаг."""
        a, b = self.track(k - 2), self.track(k)
        if _same(a, b):
            return 0.0
        pa, ha = self._spot(k - 2, n)
        pb, hb = self._spot(k, n)
        S = self.g.stride * self.rig.build.height
        return float(np.clip(np.linalg.norm(pb - pa) / (0.6 * S) + abs(_wrap(hb - ha)) / 60, 0, 1))

    def foot(self, u, n):
        par = 0 if n == "r" else 1
        L = par + 2 * int(np.floor((u - par) / 2))  # последнее касание
        return self._plant(L, u - L, n)

    def _plant(self, L, ph, n):
        """Plant стопы n: последнее касание на шаге L, ph — шагов с него (0…2)."""
        b = self.rig.build
        H = b.height
        mi, mo = self._move(L, n), self._move(L + 2, n)
        if ph <= STANCE or mo == 0:
            at, hd = self._spot(L, n)
            pitch = 14 * mi * (1 - _ease(ph / 0.18))  # пятка касается с поднятым носком, стопа ложится
            heel = 40 * mo * _ease((ph - 0.75) / (STANCE - 0.75))  # перекат на носок перед отрывом
            if heel > 0:
                pitch = 0.0
            elif pitch > 0:
                # Стопа ложится вращением вокруг пятки, а не вокруг точки под лодыжкой: пятка стоит.
                hb = 0.2 * b.foot * H
                Rf = rz(hd)
                at = at - Rf @ v3(0, hb, 0) + Rf @ rx(pitch) @ v3(0, hb, 0)
            return Plant(tuple(at), hd, pitch, heel)
        # Перенос: лодыжка идёт от положения отрыва (стопа на носке) к положению касания (носок
        # поднят) — оба конца берутся из опорной фазы, поэтому на стыках нет скачка.
        s = (ph - STANCE) / (2 - STANCE)
        e = _ease((s - 0.07) / 0.93)  # сначала носок отрывается от пола, потом стопа идёт вперёд
        P0, P1 = self._plant(L, STANCE, n), self._plant(L + 2, 0.0, n)
        A0, A1 = _ankle_target(self.rig, P0, n), _ankle_target(self.rig, P1, n)
        ang0, ang1 = P0.pitch - P0.heel, P1.pitch
        ang = ang0 + (ang1 - ang0) * _ease((s - 0.15) / 0.85)
        hd = P0.heading + _wrap(P1.heading - P0.heading) * e
        lift = max(self.g.lift, 0.035) * H * (0.35 + 0.65 * mo)
        A = A0 + (A1 - A0) * e + v3(0, 0, lift * np.sin(pi * s))
        at = A - rz(hd) @ rx(ang) @ v3(0, 0, self.rig.rest[f"ankle.{n}"][2])
        return Plant(tuple(at), hd, ang, 0.0)

    # — тело —

    def body(self, u):
        """Центр таза на полу, курс тела и размах (0 — стоит, 1 — идёт полным шагом) в шаге u:
        B-сплайн по следам с отставанием LEAD."""
        x = u - LEAD
        f = int(np.floor(x))
        c, dc, h, dh = np.zeros(2), np.zeros(2), 0.0, 0.0
        href = self.track(f)[1]
        for j in range(f - 1, f + 3):
            w, dw = _b3(x - j)
            cj, hj = self.track(j)
            hj = href + _wrap(hj - href)
            c, dc, h, dh = c + w * cj, dc + dw * cj, h + w * hj, dh + dw * hj
        S = self.g.stride * self.rig.build.height
        act = float(np.clip(max(np.linalg.norm(dc) / S, 0.5 * abs(dh) / TURN_STEP), 0, 1))
        return c, h, act

    def _pose(self, u):
        """Поза в шаге u с естественной высотой таза (без проверки, достают ли ноги)."""
        rig, g = self.rig, self.g
        H = rig.build.height
        c, h, a = self.body(u)
        side = rz(h) @ X
        z_top = rig.rest["pelvis"][2] - 0.012 * H
        # Ниже всего сразу после касания: колено опорной ноги принимает вес.
        z = z_top - a * g.bob * H * (0.5 + 0.5 * np.cos(2 * pi * (u - 0.1)))
        # К опорной ноге: середина одиночной опоры правой — u ≈ 0.6, левой — 1.6.
        lat = -a * g.sway * H * np.cos(pi * (u + 0.4))
        p = v3(c[0], c[1], 0) + side * lat
        pose = Pose(root=(float(p[0]), float(p[1]), float(z)), heading=float(h))
        for j, ang in RELAXED.items():
            pose.set(j, **ang)
        sw = a * np.cos(pi * u)
        # Опорная — правая при u ≈ 0.6: таз повисает влево, поясница и грудь возвращают плечи в горизонт.
        tip = -a * g.drop * np.cos(pi * (u + 0.4))
        pose.set("pelvis", turn=g.turn * sw, bend=g.lean * 0.4, side=-tip)
        pose.set("spine", bend=g.lean * 0.6, side=0.75 * tip)
        pose.set("chest", turn=-g.turn * 1.9 * sw, bend=g.lean * 0.3, side=0.45 * tip)
        # Голова смотрит вперёд: шея гасит поворот и наклон плеч.
        pose.set("neck", turn=g.turn * 0.6 * sw, side=-0.2 * tip)
        for n in SIDES:
            arm = -g.arms * sw * (1 if n == "r" else -1)  # рука вперёд с противоположной ногой
            arm = arm if arm > 0 else 0.78 * arm  # назад плечо идёт меньше, чем вперёд
            pose.set(f"shoulder.{n}", forward=3 + arm, out=5)
            pose.set(f"elbow.{n}", bend=14 + max(0.0, arm) * 0.8)
            pose.plant[n] = self.foot(u, n)
        return pose

    def pose(self, t):
        """Поза в момент t. Высота таза — естественное качание, но не выше, чем позволяют ноги.
        Ограничение берётся нижней огибающей с параболами по соседним моментам: таз заранее
        и плавно опускается перед широкой двойной опорой, а не проваливается за кадр."""
        u = self.u(t)
        pose = self._pose(u)
        z = pose.root[2]
        for du in np.linspace(-0.3, 0.3, 13):
            zr = _reach_z(self.rig, pose if du == 0 else self._pose(u + du))
            z = min(z, zr + CURV * du * du)
        pose.root = (pose.root[0], pose.root[1], float(z))
        return pose


REACH = 0.985  # нога не бывает «в струну»: колено чуть согнуто даже в крайней точке


def _reach_z(rig, pose):
    """Самая высокая высота таза, при которой обе стопы достают до своих Plant. Бёдра опускаются
    вместе с тазом ровно на столько же, поэтому хватает одного решения скелета."""
    sk = rig.solve(pose)
    need = 0.0
    for n in SIDES:
        Hj = sk.p[f"hip.{n}"]
        L = (rig.thigh(n) + rig.shin(n)) * REACH
        d = _ankle_target(rig, pose.plant[n], n) - Hj
        horiz = float(np.linalg.norm(d[:2]))
        ok = np.sqrt(max(0.0, L * L - horiz * horiz))
        need = max(need, -d[2] - ok)
    return pose.root[2] - need


CURV = 230.0  # см на шаг²: сколько таз может прогнуть свою траекторию — ускорение ≈ 2·CURV·cadence²
START = LEAD - 2  # в этом шаге B-сплайн таза ещё не задевает первый сдвинутый след


def walk(rig, t, start=(0.0, 0.0), heading=0.0, g: Gait = Gait(), t0=0.0):
    """Поза фигуры, бесконечно идущей по прямой, в момент t (в t0 касается правая пятка)."""
    return Walk(rig, Straight(start, heading, g.stride * rig.build.height), g, t0).pose(t)


def go(rig, path, t0=0.0, g: Gait = Gait(), face=None, start_heading=None):
    """Проход по пути с места и до остановки. До t0 фигура стоит у начала пути (лицом по пути или
    к start_heading — тогда сначала развернётся на месте), после w.t_end стоит в конце (лицом
    к face, если задан). Первым шагает правая стопа."""
    return Walk(rig, path_steps(rig, path, g, face, start_heading), g, t0, u0=START)


def turn(rig, at, heading, to, t0=0.0, g: Gait = Gait()):
    """Разворот на месте от heading к to; закончится к w.t_end."""
    c = np.asarray(at[:2], float)
    h = float(heading)
    steps = [(c, h), (c, h)]
    steps += _turn_steps(c, h, h + _wrap(to - h), 0)
    return Walk(rig, Track(steps, k0=-2), g, t0, u0=START)


def _ankle_target(rig, pl, n):
    """Куда IK поставит лодыжку для Plant (как Rig._plant)."""
    ankle_h = rig.rest[f"ankle.{n}"][2]
    heading = rz(pl.heading)
    foot_R = heading @ rx(pl.pitch - pl.heel)
    if pl.heel:
        dy = rig.rest[f"toe.{n}"][1] - rig.rest[f"ankle.{n}"][1]
        toe = v3(pl.at) + heading @ v3(0, dy, 0)
        return toe + foot_R @ (v3(0, 0, ankle_h) - v3(0, dy, 0))
    return v3(pl.at) + foot_R @ v3(0, 0, ankle_h)


BRISK = Gait(stride=0.42, cadence=2.0, arms=30, lean=3)
TIRED = Gait(stride=0.3, cadence=1.5, lift=0.03, bob=0.008, arms=10, lean=10)
OLD = Gait(stride=0.26, cadence=1.7, lift=0.025, bob=0.006, sway=0.016, turn=3, arms=6, lean=9, width=6)
