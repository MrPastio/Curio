"""Физика тела: масса и равновесие, запаздывание рук и головы, прыжок.

Каждый кадр Curio — функция времени, поэтому и физика здесь без накопленного состояния: колебания
считаются от позы минус секунда-полторы, прыжок — формулой. Кадры можно рендерить в любом порядке
и в разных процессах, результат тот же.

Равновесие. Центр масс тела — сумма масс звеньев (доли по de Leva, 1996). Стоящий человек держит его над
опорой, иначе поза читается как «сейчас упадёт»:

    pose = lean_on(fig.rig, stand(fig.rig), "r")     # вес на правой ноге: таз ушёл, плечи навстречу
    pose = balance(fig.rig, pose)                    # подвинуть таз так, чтобы центр масс был над стопами
    offset(sk)                                       # насколько центр масс вышел за опору, см (< 0 — внутри)

Инерция. `Follow` берёт любое движение (функция t → Pose) и даёт рукам и голове массу: плечо — маятник,
локоть и кисть отстают от плеча, голова догоняет корпус. Руки, которые тянутся к цели (reach), не трогает.

    walk = go(fig.rig, path)
    move = Follow(fig.rig, walk.pose)
    pose = move(t)

Прыжок: `leap(rig, a, b, height)` — присед, толчок, полёт центра масс по параболе с g = 981 см/с²,
приземление на пружину ног.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from shapely.geometry import MultiPoint, Point

from .geom import Y, Z, rz, v3
from .rig import LIMITS, SIDES, Plant, stand

G = 981.0  # см/с²

# Доли массы тела и место центра массы от верхнего сустава звена (de Leva, 1996): мужчина, женщина.
MASS = {
    "m": {"head": 0.0694, "trunk": 0.4346, "arm": 0.0271, "fore": 0.0162, "hand": 0.0061, "thigh": 0.1416, "shin": 0.0433, "foot": 0.0137},
    "f": {"head": 0.0668, "trunk": 0.4257, "arm": 0.0255, "fore": 0.0138, "hand": 0.0056, "thigh": 0.1478, "shin": 0.0481, "foot": 0.0129},
}
ALONG = {"arm": 0.577, "fore": 0.457, "thigh": 0.41, "shin": 0.446}


# ------------------------------------------------------------------ масса и опора
def center_of_mass(sk):
    """Центр масс тела в мире, см."""
    m, p, R = MASS[sk.build.sex], sk.p, sk.R
    hh = sk.build.head_h
    # Торс тяжёлый внизу: таз с животом и клетка — два звена.
    belly = p["pelvis"] * 0.45 + p["chest"] * 0.55 - R["spine"] @ Z * 0.35 * hh
    ribs = p["chest"] + R["chest"] @ v3(0, 0, 0.18) * hh
    out = m["trunk"] * (0.51 * belly + 0.49 * ribs) + m["head"] * (p["head"] + R["head"] @ v3(0, 0.03, 0.18) * hh)
    total = m["trunk"] + m["head"]
    for n in SIDES:
        for name, a, b in (("arm", "shoulder", "elbow"), ("fore", "elbow", "wrist"), ("thigh", "hip", "knee"), ("shin", "knee", "ankle")):
            k = ALONG[name]
            out = out + m[name] * (p[f"{a}.{n}"] * (1 - k) + p[f"{b}.{n}"] * k)
            total += m[name]
        out = out + m["hand"] * (p[f"wrist.{n}"] - R[f"wrist.{n}"] @ Z * 0.35 * sk.build.hand * sk.build.height)
        out = out + m["foot"] * (p[f"ankle.{n}"] * 0.55 + p[f"toe.{n}"] * 0.45)
        total += m["hand"] + m["foot"]
    return out / total


def soles(sk, reach=1.6):
    """Точки подошв, стоящие на полу (не выше reach см): пятка, оба края плюсны, носок."""
    b = sk.build
    F, a = b.foot * b.height, 0.039 * b.height
    out = []
    for n, s in SIDES.items():
        P, R = sk.p[f"ankle.{n}"], sk.R[f"ankle.{n}"]
        T, Q = sk.p[f"toe.{n}"], sk.R[f"toe.{n}"]
        pts = [P + R @ v3(s * x * F, y * F, -a) for x, y in ((-0.08, -0.20), (0.09, -0.20), (0.13, 0.36), (-0.12, 0.44))]
        pts += [T + Q @ v3(s * x * F, y * F, -0.013 * b.height) for x, y in ((-0.18, 0.22), (0.04, 0.14))]
        out += [q for q in pts if q[2] < reach]
    return np.array(out).reshape(-1, 3)


def offset(sk):
    """Насколько центр масс вышел за контур опоры, см: меньше нуля — запас внутри, None — тело в воздухе."""
    P = soles(sk)
    if len(P) < 3:
        return None
    area = MultiPoint(P[:, :2]).convex_hull
    c = Point(*center_of_mass(sk)[:2])
    d = area.exterior.distance(c) if area.geom_type == "Polygon" else area.distance(c)
    return -d if area.contains(c) else d


def balance(rig, pose, weight=0.5, steps=4, share=1.0):
    """Подвинуть таз по горизонтали так, чтобы центр масс встал над опорой. weight — доля веса на
    правой ноге (0…1); share < 1 — поправить только часть ошибки. Стопы и цели рук стоят на месте."""
    if set(pose.plant) != set(SIDES):
        return pose
    pose = pose.copy()
    mid = sum(np.array(_mid_foot(rig, pose.plant[n], n)) * w for n, w in (("r", weight), ("l", 1 - weight)))
    for _ in range(steps):
        sk = rig.solve(pose)
        err = (mid - center_of_mass(sk)[:2]) * share
        if np.linalg.norm(err) < 0.05:
            break
        r = pose.root
        pose.root = (r[0] + float(err[0]), r[1] + float(err[1]), r[2])
    return _lower(rig, pose)


def _mid_foot(rig, pl, n):
    F = rig.build.foot * rig.build.height
    return (v3(pl.at) + rz(pl.heading) @ v3(0, 0.16 * F, 0))[:2]


def _lower(rig, pose):
    """Опустить таз, если после сдвига нога не достаёт до своей стопы."""
    from .gait import _reach_z

    r = pose.root
    z = rig.rest["pelvis"][2] if r[2] is None else r[2]
    pose.root = (r[0], r[1], z)
    pose.root = (r[0], r[1], float(min(z, _reach_z(rig, pose))))
    return pose


def lean_on(rig, pose, side="r", amount=1.0):
    """Вес на одной ноге: таз сдвинут к ней и поднят с её стороны, свободное колено согнуто и смотрит
    наружу, плечи наклонены навстречу тазу, голова держит вертикаль. Так стоят люди, а не солдаты."""
    s, free = SIDES[side], "l" if side == "r" else "r"
    k = float(np.clip(amount, 0, 1.5))
    out = pose.copy()
    H = rig.build.height

    def bump(j, **a):
        old = out.angles.get(j, {})
        out.set(j, **{x: old.get(x, 0) + v for x, v in a.items()})

    # side > 0 — наклон вправо: таз опускается со свободной стороны.
    bump("pelvis", side=-s * 5.0 * k, turn=s * 4.0 * k)
    bump("spine", side=s * 5.5 * k)
    bump("chest", side=s * 3.5 * k, turn=-s * 5.0 * k)
    bump("neck", side=-s * 2.5 * k)
    bump("head", side=-s * 1.0 * k)
    if set(out.plant) == set(SIDES):
        pl = out.plant[free]
        Rh = rz(out.heading)
        at = v3(pl.at) + Rh @ v3(-s * 0.010 * H * k, 0.045 * H * k, 0)
        out.plant[free] = Plant(tuple(at), pl.heading + s * 9.0 * k, pl.pitch, pl.heel)
        r = out.root
        z = rig.rest["pelvis"][2] if r[2] is None else r[2]
        out.root = (r[0], r[1], z - 0.006 * H * k)
        out = balance(rig, out, 0.5 + s * 0.34 * min(k, 1.0))
    return out


# ------------------------------------------------------------------ инерция
@dataclass(frozen=True)
class Slack:
    """Насколько рука и голова отпущены: частота (рад/с) и затухание пружины сустава, доля разгона
    плеча, которая доходит до маятника. Меньше omega — тяжелее и ленивее."""

    omega: float = 9.0
    zeta: float = 0.42
    mass: float = 0.55
    elbow: float = 11.0
    wrist: float = 13.0
    head: float = 12.0


TENSE = Slack(omega=16, zeta=0.7, mass=0.25, elbow=18, wrist=20, head=18)
HEAVY = Slack(omega=6.5, zeta=0.34, mass=0.8, elbow=8, wrist=10, head=9)

_ANGLES = (("shoulder", "forward"), ("shoulder", "out"), ("elbow", "bend"), ("wrist", "flex"), ("wrist", "dev"))


@dataclass(eq=False)
class Follow:
    """Движение pose_fn с инерцией рук и головы. Поза в момент t — функция t: пружины считаются заново
    от t − window с одинаковой сетки моментов, соседние кадры делят её через кэш."""

    rig: object
    pose_fn: object
    slack: Slack = field(default_factory=Slack)
    step: float = 1 / 24
    window: float = 1.25
    t0: float = -1e9

    def __post_init__(self):
        self._key = lru_cache(256)(self._sample)

    def _sample(self, i):
        """Поза и опорные величины в узле i общей сетки времени."""
        t = max(i * self.step, self.t0)
        pose = self.pose_fn(t)
        sk = self.rig.solve(pose)
        a = np.array([[pose.angles.get(f"{j}.{n}", {}).get(x, 0.0) for j, x in _ANGLES] for n in SIDES], float)
        S = np.stack([sk.p[f"shoulder.{n}"] for n in SIDES])
        chest = sk.R["chest"]
        yaw = np.unwrap([0.0, np.arctan2(-chest[0, 1], chest[1, 1])])[1]
        pitch = np.arcsin(np.clip(chest[2, 1], -1, 1))
        return a, S, chest, yaw, pitch

    def __call__(self, t):
        pose = self.pose_fn(t)
        i1 = int(np.floor(t / self.step + 1e-9))
        i0 = i1 - int(np.ceil(self.window / self.step))
        ks = [self._key(i) for i in range(i0, i1 + 3)]
        A = np.stack([k[0] for k in ks])
        P = np.stack([k[1] for k in ks])
        C = np.stack([k[2] for k in ks])
        turn = np.unwrap([k[3] for k in ks])
        nod = np.array([k[4] for k in ks])
        h = self.step
        # Ускорение плеча в системе груди: вперёд и в сторону — то, что раскачивает руку.
        acc = np.zeros_like(P)
        acc[1:-1] = (P[2:] - 2 * P[1:-1] + P[:-2]) / h**2
        acc[1:-1] = (acc[:-2] + 2 * acc[1:-1] + acc[2:]) / 4
        acc = np.clip(np.einsum("tnk,tkj->tnj", acc, C), -2600, 2600)
        arm = 0.55 * (self.rig.upper("r") + self.rig.fore("r"))
        s = self.slack
        sub = 4
        dt = h / sub
        n_steps = int(round((t - i0 * h) / dt))
        x = np.zeros((2, 5))
        v = np.zeros((2, 5))
        head, dhead = np.zeros(2), np.zeros(2)
        om = np.array([s.omega, s.omega, s.elbow, s.wrist, s.wrist])
        prev = A[0]
        vel = np.zeros((2, 5))
        side = np.array([SIDES[n] for n in SIDES], float)
        for k in range(n_steps):
            u = (k + 1) / sub
            j = min(int(u), len(ks) - 2)
            w = u - j
            a = A[j] * (1 - w) + A[j + 1] * w
            nv = (a - prev) / dt
            drive = (nv - vel) / dt if k else np.zeros((2, 5))
            prev, vel = a, nv
            q = acc[j] * (1 - w) + acc[j + 1] * w
            f = np.zeros((2, 5))
            # Маятник: разгон плеча вперёд оставляет руку сзади; сама рука отстаёт от своей цели.
            f[:, 0] = -np.degrees(q[:, 1] / arm) * s.mass - 0.55 * drive[:, 0]
            f[:, 1] = -np.degrees(q[:, 0] * side / arm) * s.mass * 0.6 - 0.4 * drive[:, 1]
            f[:, 2] = -0.6 * drive[:, 2] + 0.35 * f[:, 0]
            f[:, 3] = -0.5 * drive[:, 3] - 0.20 * f[:, 1]
            f[:, 4] = 0.30 * f[:, 0]
            acc_x = f - om**2 * x - 2 * s.zeta * om * v
            v = v + acc_x * dt
            x = x + v * dt
            # Голова: корпус поворачивается и клюёт — голова чуть опаздывает.
            j2 = min(j + 1, len(ks) - 2)
            wh = np.array([turn[j2 + 1] - 2 * turn[j2] + turn[j2 - 1] if j2 > 0 else 0.0,
                           nod[j2 + 1] - 2 * nod[j2] + nod[j2 - 1] if j2 > 0 else 0.0]) / h**2
            dhead = dhead + (-0.45 * np.degrees(np.clip(wh, -40, 40)) - s.head**2 * head - 2 * 0.6 * s.head * dhead) * dt
            head = head + dhead * dt
        pose = pose.copy()
        lim = np.array([26.0, 14.0, 24.0, 22.0, 14.0])
        x = lim * np.tanh(x / lim)  # связки: дальше предела отставание не растёт
        for row, n in zip(x, SIDES):
            if n in pose.reach:
                continue
            for (j, name), d in zip(_ANGLES, row):
                lo, hi = LIMITS[j][name]
                # Локоть не щёлкает в прямую, а рука с размаху упирается в бок — сквозь бедро не проходит.
                lo = {"bend": 4.0, "out": 3.0}.get(name, lo)
                old = pose.angles.get(f"{j}.{n}", {}).get(name, 0.0)
                pose.set(f"{j}.{n}", **{name: float(np.clip(old + d, min(lo, old), max(hi, old)))})
        if pose.look is None:
            for j, share in (("neck", 0.6), ("head", 0.4)):
                old = pose.angles.get(j, {})
                pose.set(j, turn=old.get("turn", 0) + float(np.clip(head[0], -14, 14)) * share,
                         bend=old.get("bend", 0) - float(np.clip(head[1], -12, 12)) * share)
        return pose


# ------------------------------------------------------------------ прыжок
def _ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


@dataclass
class Leap:
    """Прыжок с места из a в b (точки пола) с подъёмом центра масс на height см.

    Полёт — свободное падение: время T = 2·√(2h/g), по горизонтали скорость постоянна. Скорость не
    берётся из воздуха: вверх и вперёд тело разгоняется в толчке, а на приземлении центр масс приходит
    позади стоп и накатывает на них, пока ноги гасят остаток."""

    rig: object
    a: tuple
    b: tuple
    height: float = 30.0
    t0: float = 0.0
    heading: float = None
    crouch: float = 0.17  # глубина приседа, доля роста
    feet: dict = None  # где стопы уже стоят (Pose.plant прошлого движения); None — поставить под таз

    def __post_init__(self):
        a, b = np.asarray(self.a[:2], float), np.asarray(self.b[:2], float)
        self._a, self._b = a, b
        d = b - a
        if self.heading is None:
            from .gait import heading_of

            self.heading = heading_of(d) if np.linalg.norm(d) > 1 else 0.0
        self.v0 = float(np.sqrt(2 * G * self.height))
        H = self.rig.build.height
        self.deep = self.crouch * H
        self.dip = 0.42
        self.brake = 0.46  # за сколько секунд гаснет скорость вперёд после касания
        fwd = (rz(self.heading) @ Y)[:2]
        self._rest = fwd * 0.16 * self.rig.build.foot * H  # центр масс стоящего — над серединой стопы
        # Таз при отрыве и касании — на той высоте, до которой достают ноги: на носках, а на
        # приземлении ещё и позади стоп, то есть ниже. От высот зависит время, от времени — наклон.
        self.up = self.up_on = 0.04 * H
        for _ in range(3):
            self._timing()
            self.up, self.up_on = (self._reach(t) - self._base_z() for t in (self.t_off, self.t_on))
        self._timing()

    def _base_z(self):
        return self.rig.rest["pelvis"][2] - 0.6

    def _reach(self, t):
        from .gait import _reach_z

        return _reach_z(self.rig, self._stance(t))

    def _timing(self):
        # Путь толчка от нижней точки до отрыва при разгоне до v0: s = v·t/2.
        self.push = 2.0 * (self.deep + self.up) / self.v0
        self.v1 = float(np.sqrt(max(self.v0**2 + 2 * G * (self.up - self.up_on), 1.0)))  # скорость касания
        self.air = (self.v0 + self.v1) / G
        self.t_off = self.t0 + self.dip + self.push
        self.t_on = self.t_off + self.air
        self.t_end = self.t_on + 1.1
        self._speed = (self._b - self._a) / (self.push / 2 + self.air + self.brake / 2)
        self._ends = None

    def _over(self, t):
        """Где по горизонтали центр масс: разгон в толчке, равномерный полёт, торможение."""
        a, v = self._a + self._rest, self._speed
        q = float(np.clip(t - (self.t_off - self.push), 0, self.push))
        x = a + v * q * q / (2 * self.push)
        x = x + v * float(np.clip(t - self.t_off, 0, self.air))
        q = float(np.clip(t - self.t_on, 0, self.brake))
        return x + v * (q - q * q / (2 * self.brake))

    def _legs(self):
        """Углы ног в момент отрыва и касания — полёт начинается и кончается ровно в них."""
        if self._ends is None:
            out = []
            for t in (self.t_off, self.t_on):
                sk = self.rig.solve(self.pose(t))
                out.append({f"{j}.{n}": {k: v for k, v in sk.angles(f"{j}.{n}").items() if k != "off"}
                            for j in ("hip", "knee", "ankle", "toe") for n in SIDES})
            self._ends = out
        return self._ends

    def _height(self, t):
        """Таз относительно стойки, см."""
        if t <= self.t0:
            return 0.0
        q = t - self.t0
        if q < self.dip:
            return -self.deep * _ease(q / self.dip)
        q -= self.dip
        if q < self.push:
            x = q / self.push
            return -self.deep + (self.deep + self.up) * x * x  # скорость растёт до v0
        q -= self.push
        if q < self.air:
            return self.up + self.v0 * q - G * q * q / 2
        # Приземление: пружина ног гасит −v0; затухание близко к критическому — без подпрыгивания.
        q -= self.air
        w, z = 9.5, 0.86
        wd = w * np.sqrt(1 - z * z)
        x0, v = self.up_on, -self.v1
        return float(np.exp(-z * w * q) * (x0 * np.cos(wd * q) + (v + z * w * x0) / wd * np.sin(wd * q)))

    def _fold(self, t):
        """Насколько сложен корпус (1 — как в глубоком приседе). На приземлении он складывается
        позже ног: сначала удар берут голень и бедро, потом догоняет торс."""
        ready = 0.3
        if t <= self.t_off:
            return float(np.clip(-self._height(t) / self.deep, 0, 1.0))
        q = (t - self.t_on) / 0.25
        if q <= 0:
            return ready * _ease((t - self.t_off) / self.air)
        return ready * (1 - _ease(q / 2.8)) + 0.85 * q * q * float(np.exp(2 * (1 - q)))

    def pose(self, t):
        pose = self._stance(t)
        if pose.plant:
            from .gait import _reach_z

            r = pose.root
            pose.root = (r[0], r[1], float(min(r[2], _reach_z(self.rig, pose))))
        return pose

    def _stance(self, t):
        """Поза в момент t; на полу — ещё без проверки, достают ли ноги."""
        rig, H = self.rig, self.rig.build.height
        z = self._height(t)
        fly = float(np.clip((t - self.t_off) / self.air, 0, 1))
        c = self._over(t)
        base = self._a if t <= self.t_off else self._b
        load = self._fold(t)
        pose = stand(rig, at=tuple(base), heading=self.heading, soft=0.6, stance=0.01 * H)
        air = self.t_off < t < self.t_on
        rise = np.sin(np.pi * fly) if air else 0.0
        pose.set("pelvis", bend=22 * load + 4 * rise)
        pose.set("spine", bend=16 * load + 3 * rise)
        pose.set("chest", bend=2 + 7 * load - 2 * rise)
        pose.set("neck", bend=6 - 14 * load)
        # Руки: назад в приседе, рывком вверх в толчке, в полёте раскрыты, на приземлении — вниз-вперёд.
        q = t - self.t0
        # Мах начинается ещё в приседе и доводится в полёте: руку не бросает, её разгоняет плечо.
        start, swing = 0.55 * self.dip, 0.45 * self.dip + self.push + 0.30
        back = _ease(q / (0.8 * self.dip)) * (1 - _ease((q - start) / swing))
        lift = _ease((q - start) / swing) * (1 - _ease((t - self.t_on + 0.06) / 0.95))
        for n in SIDES:
            pose.set(f"shoulder.{n}", forward=2 - 36 * back + 92 * lift, out=6 + 16 * lift + 6 * back)
            pose.set(f"elbow.{n}", bend=14 + 14 * back + 34 * lift)
        root_z = self._base_z() + z
        if air:
            # Ноги отпускают пол, подтягиваются и заранее вытягиваются вперёд, к приземлению.
            off, on = self._legs()
            pose.plant = {}
            land = _ease(fly)
            tuck = np.sin(np.pi * fly) ** 2
            mid = {"hip": {"flex": 42}, "knee": {"bend": 72}, "ankle": {"flex": -16}}
            for j in off:
                for k in off[j]:
                    a, b = off[j][k], on[j].get(k, 0.0)
                    m = mid.get(j.split(".")[0], {}).get(k)
                    x = a * (1 - land) + b * land
                    pose.set(j, **{k: x if m is None else x + (m - x) * tuck})
            pose.root = (float(c[0]), float(c[1]), float(root_z))
            return self._track(pose, c)
        pose.root = (float(c[0]), float(c[1]), float(root_z))
        if self.feet and t <= self.t_off:
            pose.plant = dict(self.feet)
        # Пятка уходит с пола с разгоном и приходит на него с торможением: у отрыва и касания
        # лодыжка уже движется вместе с телом, иначе стопу срывало бы с места одним кадром.
        toe = 0.0
        if self.t_off - 0.5 * self.push < t <= self.t_off:
            toe = 40 * ((t - self.t_off + 0.5 * self.push) / (0.5 * self.push)) ** 2
        elif self.t_on <= t < self.t_on + 0.15:
            toe = 34 * (1 - (t - self.t_on) / 0.15) ** 2
        if toe:
            pose.plant = {n: Plant(p.at, p.heading, 0.0, toe) for n, p in pose.plant.items()}
        return self._track(pose, c)

    def _track(self, pose, target):
        """Центр масс — над точкой target: в приседе таз уходит назад, в полёте тело летит центром масс."""
        for _ in range(3):
            c = center_of_mass(self.rig.solve(pose))
            r = pose.root
            pose.root = (r[0] + float(target[0] - c[0]), r[1] + float(target[1] - c[1]), r[2])
        return pose


def leap(rig, a, b, height=30.0, t0=0.0, **kw):
    return Leap(rig, a, b, height, t0, **kw)


__all__ = ["G", "HEAVY", "TENSE", "Follow", "Leap", "Slack", "balance", "center_of_mass", "lean_on", "leap", "offset", "soles"]
