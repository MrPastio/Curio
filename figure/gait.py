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

import numpy as np

from .geom import X, Y, rx, rz, v3
from .mocap import ANKLE, BODY, orthonormal
from .rig import RELAXED, SIDES, Plant, Pose, angles_of, local_matrix
from .stride import LEG, cycle, fitted, scaled

TURN_STEP = 40.0  # разворот на месте — не больше стольких градусов за шаг


@dataclass(frozen=True)
class Gait:
    stride: float = 0.385  # длина шага в ростах
    cadence: float = 1.78  # шагов в секунду
    lift: float = 0.045  # подъём стопы в переносе, доля роста
    bob: float = 0.012  # качание таза вверх-вниз, доля роста
    sway: float = 0.012  # к опорной ноге, доля роста
    turn: float = 6.0  # поворот таза за шаг, градусы
    arms: float = 22.0  # мах рук вперёд-назад, градусы
    lean: float = 4.0  # наклон корпуса вперёд, градусы
    width: float = 0.0  # шире/уже колея, см
    drop: float = 4.5  # таз опускается со стороны ноги в воздухе, градусы
    track: float = 1.0  # колея: 1 — как у живого человека при этой скорости
    style: str = ""  # характер: sad, old, heavy, proud… (stride.STYLES)
    run: bool = None  # бег; None — решает скорость, как у человека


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
        self.rig, self.track, self.g, self.t0 = rig, track, g, t0
        self.leg = rig.thigh("r") + rig.shin("r")
        # Та же скорость для ребёнка быстрее, чем для взрослого: сравниваем по числу Фруда.
        speed = g.stride * rig.build.height * g.cadence / self.leg * LEG * (self.leg / 100 / LEG) ** 0.5
        speed = round(speed, 3)
        self.step = g.stride * rig.build.height / self.leg
        c = fitted(cycle(speed, g.style, g.run), self.step, cycle(speed, "", g.run))
        self.c = scaled(c, g.arms / 22.0, g.turn / 6.0, g.drop / 4.5)
        self._need = {}
        self.u0 = self.c.lead - 2 if u0 is None else u0  # отсюда таз ещё не задет первым следом
        self.still = np.stack([local_matrix(j, RELAXED.get(j, {})) for j in BODY])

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
        u = max(m + 2 + self.c.lead, tr.k1 + 0.18)  # 0.18 — стопа после касания ложится на пол
        return self.t0 + (u - self.u0) / self.g.cadence

    # — следы и стопы —

    def _spot(self, k, n):
        c, h = self.track(k)
        ax = self.rig.rest[f"ankle.{n}"][0]
        # На ходу колея узкая, у стоящего стопы под тазом: переходит вместе с длиной шага.
        near = [np.linalg.norm(self.track(k + d)[0] - self.track(k + d - 1)[0]) for d in (0, 1)]
        go = _ease(min(near) / (0.5 * self.g.stride * self.rig.build.height))
        out = SIDES[n] * self.c.track * self.leg * self.g.track
        ax = ax * (1 - go) + out * go + SIDES[n] * self.g.width / 2
        toe = SIDES[n] * (6 * (1 - go) - self.c.toe_out * go)
        return v3(c[0], c[1], 0) + rz(h) @ X * ax, h - toe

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

    @property
    def stance(self):
        """Сколько шагов стопа на полу после касания: при ходьбе больше одного, на бегу меньше."""
        return 2 * self.c.lift

    def _plant(self, L, ph, n):
        """Стопа n: последнее касание на шаге L, ph — шагов с него (0…2) → (Plant, сгиб пальцев).

        В опоре подошва крутится вокруг точки, которая на полу: сначала вокруг пятки, потом вокруг
        носка. В переносе стопа идёт путём, снятым с живых людей: быстро поднимает пятку, проносит
        носок над самым полом и заранее вытягивается к касанию."""
        c, leg = self.c, self.leg
        mi, mo = self._move(L, n), self._move(L + 2, n)
        if ph <= self.stance or mo == 0:
            at, hd = self._spot(L, n)
            pitch, toe = c.foot(min(ph, self.stance) / 2)
            late = _ease((ph / self.stance - 0.35) / 0.4)  # начало опоры — от прихода, конец — от ухода
            k = mi * (1 - late) + mo * late
            return self._stand(at, hd, pitch * k, toe * k, n)
        P0, t0 = self._plant(L, self.stance, n)
        P1, t1 = self._plant(L + 2, 0.0, n)
        go, up, side = c.swing(ph / 2)
        s = (ph - self.stance) / (2 - self.stance)
        A = _ankle_target(self.rig, P0, n) * (1 - go) + _ankle_target(self.rig, P1, n) * go
        hd = P0.heading + _wrap(P1.heading - P0.heading) * _ease(s)
        pitch, toe = c.foot(ph / 2)
        a0, _ = c.foot(self.stance / 2)
        a1, _ = c.foot(0.0)
        # Тангаж записи — между своими краями; у короткого шага края меньше, форма та же.
        base = a0 + (a1 - a0) * _ease(s)
        pitch = P0.pitch + (P1.pitch - P0.pitch) * _ease(s) + (pitch - base) * mo
        k = self.g.lift / 0.045
        A = A + v3(0, 0, up * leg * mo * k) + rz(hd) @ X * (side * leg * mo * SIDES[n])
        # Пальцы распрямляются не в миг отрыва, а за первую треть переноса.
        toe = toe * mo + (t0 - c.foot(self.stance / 2)[1] * mo) * (1 - s) ** 6 + (t1 - c.foot(0.0)[1] * mo) * s**6
        P = self._from_ankle(A, hd, pitch)
        # Подошва сначала отрывается, потом едет: чем дальше от следа, тем выше, до просвета живого
        # человека (полтора сантиметра). Ложится стопа полого, а не падает на пол в последнем кадре.
        need = 0.0
        for q, a, b in zip(self._sole(P, n), self._sole(P0, n), self._sole(P1, n)):
            off, to = (float(np.linalg.norm(q[:2] - e[:2])) for e in (a, b))
            need = max(need, 1.4 * np.tanh(off / 1.5) * np.tanh(to / 4.0) - q[2])
        if need > 0:
            P = Plant((P.at[0], P.at[1], P.at[2] + need), P.heading, P.pitch)
        return P, float(toe)

    def _from_ankle(self, A, hd, pitch):
        at = A - rz(hd) @ rx(pitch) @ v3(0, 0, self.rig.rest["ankle.r"][2])
        return Plant(tuple(at), float(hd), float(pitch), 0.0)

    def _stand(self, at, hd, pitch, toe, n):
        """Подошва на полу: пятка (pitch > 0) или носок (pitch < 0) стоит, стопа вращается вокруг."""
        rig = self.rig
        Rh = rz(hd)
        if pitch > 0:
            y = -0.22 * rig.build.foot * rig.build.height
            at = v3(at) + Rh @ v3(0, y, 0) - Rh @ rx(pitch) @ v3(0, y, 0)
        else:  # подушечка под пальцами круглая: стопа перекатывается через неё, а не через ребро
            y, r = rig.rest[f"toe.{n}"][1] - rig.rest[f"ankle.{n}"][1], rig.rest[f"toe.{n}"][2]
            at = v3(at) + Rh @ v3(0, y - r * np.radians(pitch), r) - Rh @ rx(pitch) @ v3(0, y, r)
        return Plant(tuple(at), float(hd), float(pitch), 0.0), float(max(toe, -pitch if pitch < 0 else 0.0))

    def _sole(self, P, n):
        """Точки пятки и носка, которыми подошва касается пола."""
        rig, R = self.rig, rz(P.heading) @ rx(P.pitch)
        y, r = rig.rest[f"toe.{n}"][1] - rig.rest[f"ankle.{n}"][1], rig.rest[f"toe.{n}"][2]
        ball = v3(P.at) + R @ v3(0, y, r) + rz(P.heading) @ v3(0, r * np.radians(min(P.pitch, 0.0)), -r)
        return [v3(P.at) + R @ v3(0, -0.22 * rig.build.foot * rig.build.height, 0), ball]

    # — тело —

    def body(self, u):
        """Центр таза на полу, курс тела и размах (0 — стоит, 1 — идёт полным шагом) в шаге u:
        B-сплайн по следам с отставанием LEAD."""
        x = u - self.c.lead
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
        rig, g, leg = self.rig, self.g, self.leg
        c, h, a = self.body(u)
        R, off = self.c.body(u / 2)
        ankle = rig.rest["ankle.r"][2]
        mean = self.c.off[:, 2].mean()
        z_go = (mean + (off[2] - mean) * g.bob / 0.012) * leg + ankle - ANKLE * leg
        z_top = rig.rest["pelvis"][2] - 0.3
        p = v3(c[0], c[1], 0) + rz(h) @ v3(off[0] * leg * g.sway / 0.012, off[1] * leg, 0) * a
        pose = Pose(root=(float(p[0]), float(p[1]), float(z_top + (z_go - z_top) * a)), heading=float(h), girdle=False)
        R = orthonormal(self.still * (1 - a) + R * a) if a < 1 else R
        for j, L in zip(BODY, R):
            q = angles_of(j, L)
            q.pop("off", None)
            if j.startswith("wrist"):
                q.pop("twist", None)
            pose.angles[j] = q
        for j, k in (("pelvis", 0.3), ("spine", 0.45), ("chest", 0.25)):
            pose.angles[j]["bend"] += (g.lean - 4.0) * k * a
        pose.angles["neck"]["bend"] -= (g.lean - 4.0) * 0.6 * a  # смотрит всё равно вперёд
        for n in SIDES:
            pose.plant[n], toe = self.foot(u, n)
            pose.set(f"toe.{n}", bend=toe)
        return pose

    def pose(self, t):
        """Поза в момент t. Таз идёт плавно, как у живого человека; если ноге не хватает длины, её
        добирает стопа — задняя раньше поднимает пятку, передняя выше тянет носок (stretch). Для
        очень широкого шага таз идёт ниже, но весь шаг одинаково, а не проваливается за кадр."""
        u = self.u(t)
        pose = self._pose(u)
        pose.root = (pose.root[0], pose.root[1], float(pose.root[2] - self._dip(u)))
        return stretch(self.rig, pose)

    def _dip(self, u):
        """На сколько таз ниже своего обычного пути: гладкий B-сплайн по шагам."""
        f = int(np.floor(u))
        return sum(_b3(u - j)[0] * max(self._lack(j + d) for d in (-1, 0, 1)) for j in range(f - 1, f + 3))

    def _lack(self, k):
        """Сколько сантиметров высоты не хватает ногам около шага k сверх того, что доберёт стопа."""
        if isinstance(self.track, Straight):
            k %= 2
        if k not in self._need:
            need = 0.0
            for u in k + np.linspace(-0.45, 0.45, 9):
                pose = self._pose(u)
                on = [n for n in SIDES if (u - (n == "l")) % 2 <= self.stance + 1e-9 or not self._move(self._last(u, n) + 2, n)]
                need = max(need, lack(self.rig, pose, on))
            self._need[k] = need
        return self._need[k]

    @staticmethod
    def _last(u, n):
        par = 0 if n == "r" else 1
        return par + 2 * int(np.floor((u - par) / 2))


REACH = 0.997  # нога не бывает «в струну»: колено чуть согнуто даже в крайней точке
SOFT = 0.0012  # предел мягкий: колено подходит к нему плавно, без щелчка


def _gives(pl):
    """Сколько см может добрать стопа: уже перекатывается — много, стоит плашмя — почти ничего."""
    return 0.3 + 1.3 * _ease((abs(pl.pitch) - 2) / 9)


def lack(rig, pose, on=tuple(SIDES), sk=None):
    """На сколько см надо опустить таз, чтобы стопы on достали до пола даже с подъёмом пятки."""
    sk = sk or rig.solve(pose)
    need = 0.0
    for n in on:
        L = (rig.thigh(n) + rig.shin(n)) * REACH + _gives(pose.plant[n])
        d = _ankle_target(rig, pose.plant[n], n) - sk.p[f"hip.{n}"]
        need = max(need, -d[2] - float(np.sqrt(max(0.0, L * L - d[0] ** 2 - d[1] ** 2))))
    return need


def stretch(rig, pose, sk=None):
    """Ноге не хватает длины — её добирает стопа, как у человека: сзади пятка поднимается раньше
    (стопа катится через носок), спереди носок тянется вверх (стопа стоит на пятке). Меняет pose."""
    sk = sk or rig.solve(pose)
    for n, pl in pose.plant.items():
        L = rig.thigh(n) + rig.shin(n)
        A, H, Rh = _ankle_target(rig, pl, n), sk.p[f"hip.{n}"], rz(pl.heading)
        r, s = float(np.linalg.norm(A - H)), SOFT * L
        x = (REACH * L - r) / s
        if x > 7:
            continue
        extra = r - (REACH * L - s * float(np.logaddexp(0, x)))
        ahead = float((Rh.T @ (A - H))[1]) / L
        goal = r - extra * _ease(abs(ahead) / 0.1)
        if pl.heel or goal > r - 1e-4:
            continue
        up = rig.rest[f"ankle.{n}"][2]
        if ahead > 0:
            y, q, sign, most = -0.22 * rig.build.foot * rig.build.height, 0.0, 1, 14.0
        else:
            y, q, sign, most = rig.rest[f"toe.{n}"][1] - rig.rest[f"ankle.{n}"][1], rig.rest[f"toe.{n}"][2], -1, 40.0
        spot = lambda a: v3(0, -q * np.radians(a), 0) - rx(a) @ v3(0, y, q)  # noqa: E731 — где подошва при тангаже a
        base = spot(pl.pitch)
        foot = lambda a: v3(pl.at) + Rh @ (spot(a) - base)  # noqa: E731
        far = lambda a: float(np.linalg.norm(foot(a) + Rh @ rx(a) @ v3(0, 0, up) - H))  # noqa: E731
        lo, hi, f0, f1 = 0.0, most, r - goal, far(pl.pitch + sign * most) - goal
        a = most
        if f1 < 0:
            for _ in range(12):
                a = lo + (hi - lo) * float(np.clip(f0 / (f0 - f1), 0.05, 0.95))
                f = far(pl.pitch + sign * a) - goal
                if abs(f) < 1e-3:
                    break
                lo, hi, f0, f1 = (a, hi, f, f1) if f > 0 else (lo, a, f0, f)
        to = pl.pitch + sign * a
        pose.plant[n] = Plant(tuple(foot(to)), pl.heading, float(to), pl.heel, pl.pole)
        if sign < 0:
            pose.set(f"toe.{n}", bend=float(pose.angles.get(f"toe.{n}", {}).get("bend", 0.0) + a))
    return pose


def _reach_z(rig, pose, on=tuple(SIDES)):
    """Самая высокая высота таза, при которой стопы достают до своих Plant без подъёма пятки. Бёдра
    опускаются вместе с тазом ровно на столько же, поэтому хватает одного решения скелета."""
    sk = rig.solve(pose)
    need = 0.0
    for n in on:
        L = (rig.thigh(n) + rig.shin(n)) * REACH
        d = _ankle_target(rig, pose.plant[n], n) - sk.p[f"hip.{n}"]
        need = max(need, -d[2] - np.sqrt(max(0.0, L * L - d[0] ** 2 - d[1] ** 2)))
    return pose.root[2] - need


def walk(rig, t, start=(0.0, 0.0), heading=0.0, g: Gait = Gait(), t0=0.0):
    """Поза фигуры, бесконечно идущей по прямой, в момент t (в t0 касается правая пятка)."""
    return Walk(rig, Straight(start, heading, g.stride * rig.build.height), g, t0).pose(t)


def go(rig, path, t0=0.0, g: Gait = Gait(), face=None, start_heading=None):
    """Проход по пути с места и до остановки. До t0 фигура стоит у начала пути (лицом по пути или
    к start_heading — тогда сначала развернётся на месте), после w.t_end стоит в конце (лицом
    к face, если задан). Первым шагает правая стопа."""
    return Walk(rig, path_steps(rig, path, g, face, start_heading), g, t0, u0=None)


def turn(rig, at, heading, to, t0=0.0, g: Gait = Gait()):
    """Разворот на месте от heading к to; закончится к w.t_end."""
    c = np.asarray(at[:2], float)
    h = float(heading)
    steps = [(c, h), (c, h)]
    steps += _turn_steps(c, h, h + _wrap(to - h), 0)
    return Walk(rig, Track(steps, k0=-2), g, t0, u0=None)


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


def styled(name, **kw):
    """Походка с характером живого человека (stride.STYLES): его шаг и темп, если не заданы свои."""
    c = cycle(1.0, name)
    ref = 0.471  # нога эталона в долях роста
    base = dict(stride=c.step * ref, cadence=2 / c.T, style=name)
    return Gait(**{**base, **kw})


BRISK = Gait(stride=0.45, cadence=1.95)
RUN = Gait(stride=0.7, cadence=2.68)
JOG = Gait(stride=0.6, cadence=2.58)
TIRED = Gait(stride=0.31, cadence=1.4, arms=16, lean=6, style="slack")
OLD = Gait(stride=0.2, cadence=1.75, style="old")
