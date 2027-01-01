"""Живое движение: масса каждой части тела, перенос центра масс, мышцы и волокна.

    m = Motion(rig, scene_pose, 0, 12)          # scene_pose(t) — любая поза: шаг, клип, ключи
    pose = m.pose(t)

Что происходит с исходным движением:

1. Опора. Считается, куда давит тело (точка давления — с учётом разгона и вращения звеньев). Если она
   выходит из-под стоп, меняется путь таза — и меняется заранее: человек переносит вес на опорную
   ногу до того, как поднимет другую, и отводит таз назад, прежде чем протянуть руку вперёд.
2. Силы. Корпус, голова и руки — звенья с массой и моментом инерции (de Leva, 1996). Мышцы ведут
   суставы к исходной позе, но конечной силой: тяжёлое разгоняется медленнее, отстаёт и докачивается.
3. Волокна (fibers.py) связывают суставы: рука тянет рёбра, рёбра — таз.
4. Жизнь (life.py): дыхание по нагрузке, покачивание стойки, напряжение каждой мышцы, качание
   мягкого; погода (climate.py) — озноб, съёжился, разморило.

Грузы и удары: Motion(…, loads=[Carry(12, "r")], hits=[Hit(300, "chest", 2.0)]).
Счёт детерминирован и делается один раз на весь отрезок; кадры потом берутся в любом порядке.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import _native
from . import life
from .fibers import LINES
from .gait import _ankle_target, lack, stretch
from .geom import rx, rz, v3
from .mocap import orthonormal, smooth
from .rig import LIMITS, MAN, ORDER, PARENT, SIDES, Plant, Pose, Rig, angles_of, local_matrix
from .stride import rotations

G = 981.0
IX = {j: i for i, j in enumerate(ORDER)}
UPPER = ("pelvis", "spine", "chest", "neck", "head", "clav.r", "shoulder.r", "elbow.r", "wrist.r",
         "clav.l", "shoulder.l", "elbow.l", "wrist.l")  # fmt: skip
LEGS = tuple(j for j in ORDER if j not in UPPER)


# ------------------------------------------------------------------ массы
# Доля массы, центр (доля длины от верхнего конца) и радиусы инерции вокруг x, y, z в долях длины —
# de Leva 1996, мужчины и женщины.
SEGMENTS = {
    "m": {"low": (0.1117, 0.6115, (0.551, 0.615, 0.587)), "mid": (0.1633, 0.4502, (0.383, 0.482, 0.468)),
          "top": (0.1596, 0.5066, (0.454, 0.716, 0.659)), "head": (0.0694, 0.5002, (0.315, 0.303, 0.261)),
          "arm": (0.0271, 0.5772, (0.269, 0.285, 0.158)), "fore": (0.0162, 0.4574, (0.265, 0.276, 0.121)),
          "hand": (0.0061, 0.3624, (0.235, 0.288, 0.184)), "thigh": (0.1416, 0.4095, (0.329, 0.329, 0.149)),
          "shin": (0.0433, 0.4459, (0.249, 0.255, 0.103)), "foot": (0.0137, 0.4415, (0.245, 0.124, 0.257))},
    "f": {"low": (0.1247, 0.4920, (0.402, 0.433, 0.444)), "mid": (0.1465, 0.4512, (0.354, 0.433, 0.415)),
          "top": (0.1545, 0.5050, (0.502, 0.746, 0.718)), "head": (0.0668, 0.4841, (0.271, 0.295, 0.261)),
          "arm": (0.0255, 0.5754, (0.260, 0.278, 0.148)), "fore": (0.0138, 0.4559, (0.257, 0.261, 0.094)),
          "hand": (0.0056, 0.3427, (0.208, 0.244, 0.154)), "thigh": (0.1478, 0.3612, (0.364, 0.369, 0.162)),
          "shin": (0.0481, 0.4416, (0.267, 0.271, 0.093)), "foot": (0.0129, 0.4014, (0.279, 0.139, 0.299))},
}  # fmt: skip


def weight(b):
    """Масса тела, кг: по росту, мышцам и жиру."""
    bmi = 21.8 + 3.2 * (b.muscle - 1) + 9.0 * (b.fat - 0.15) - 3.5 * (1 - b.grown)
    return float(bmi * (b.height / 100) ** 2)


@lru_cache(64)
def segments(b):
    """Звено на каждый сустав: (кг, центр масс, тензор инерции) в осях сустава, порядок — ORDER."""
    T, M, H = SEGMENTS[b.sex], weight(b), b.height
    rig = Rig(b)
    h = H / 176.0
    # Жир и мышцы ложатся неравномерно: живот и таз тяжелеют быстрее головы и кистей.
    more = {"low": 1 + 0.9 * (b.fat - 0.15), "mid": 1 + 1.3 * (b.fat - 0.15), "top": 1 + 0.25 * (b.muscle - 1),
            "thigh": 1 + 0.35 * (b.fat - 0.15), "arm": 1 + 0.3 * (b.muscle - 1), "head": 1 + 0.9 * (1 - b.grown)}  # fmt: skip
    share = {k: v[0] * more.get(k, 1.0) for k, v in T.items()}
    total = sum(share[k] * (1 if k in ("low", "mid", "top", "head") else 2) for k in share)
    out = {}

    def put(j, key, com, length):
        m = share[key] / total * M
        r = np.array(T[key][2]) * length
        out[j] = (float(m), tuple(float(x) for x in com), np.diag(m * r * r).tolist())

    put("pelvis", "low", (0, -0.6 * h, 5.6 * h), 14.6 * h)
    put("spine", "mid", (0, 0.6 * h, 0.5 * (rig.rest["chest"][2] - rig.rest["spine"][2]) + 2.0 * h), 21.6 * h)
    put("chest", "top", (0, -0.4 * h, 0.46 * (rig.rest["neck"][2] - rig.rest["chest"][2])), 17.1 * h)
    put("head", "head", (0, 0.03 * b.head_h, 0.18 * b.head_h), 1.03 * b.head_h)
    for n in SIDES:
        for j, key, L in (("shoulder", "arm", rig.upper(n)), ("elbow", "fore", rig.fore(n)), ("hip", "thigh", rig.thigh(n)), ("knee", "shin", rig.shin(n))):
            put(f"{j}.{n}", key, (0, 0, -T[key][1] * L), L)
        L = b.hand * H
        put(f"wrist.{n}", "hand", (0, 0, -T["hand"][1] * L), L)
        L = b.foot * H
        put(f"ankle.{n}", "foot", (0, (T["foot"][1] - 0.22) * L, -0.45 * rig.rest[f"ankle.{n}"][2]), L)
    zero = (0.0, (0.0, 0.0, 0.0), [[0.0] * 3] * 3)
    return tuple(out.get(j, zero) for j in ORDER)


# ------------------------------------------------------------------ мышцы суставов
@dataclass(frozen=True)
class Tone:
    """Как тело напряжено. stiff — жёсткость мышц (1 — обычная), ahead — сколько усилия подаётся
    заранее (1 — движение без запаздывания), damp — затухание, strength — сила."""

    stiff: float = 1.0
    ahead: float = 1.0
    damp: float = 1.0
    strength: float = 1.0
    fibers: float = 1.0
    alive: float = 1.0


CALM = Tone()
LOOSE = Tone(stiff=0.75, ahead=0.8, damp=0.8)  # расслаблен, пьян, спит на ходу
TENSE = Tone(stiff=1.5, ahead=1.1, damp=1.2, alive=0.6)  # собран, боится, дерётся
WEAK = Tone(stiff=0.8, ahead=0.85, strength=0.55, alive=1.3)  # стар, болен, устал

# Частота (Гц), затухание, заранее, предел момента (Н·м; средние максимумы взрослого мужчины), своё,
# уступка волокнам (градусов на Н·м), прицел (доля направления, удержанная в мире).
# У корпуса предел с запасом: его держат ещё ноги и давление живота, а ронять от усилия положено руку.
DRIVES = {
    "pelvis": (5.0, 0.95, 0.97, 1800, 0.6, 0.10, 0), "spine": (4.4, 0.85, 0.93, 1300, 0.5, 0.22, 0), "chest": (3.8, 0.75, 0.90, 1000, 0.6, 0.17, 0),
    "neck": (3.4, 0.7, 0.85, 90, 0.8, 0.9, 0.55), "head": (3.8, 0.7, 0.85, 70, 0.9, 0.3, 0.6), "clav": (4.0, 0.8, 0.88, 400, 0.94, 0.06, 0),
    "shoulder": (2.3, 0.55, 0.80, 85, 0.93, 0, 0.8), "elbow": (2.6, 0.5, 0.78, 72, 0.95, 0, 0), "wrist": (3.0, 0.45, 0.72, 20, 0.8, 0, 0),
}  # fmt: skip


@dataclass(frozen=True)
class Carry:
    """Груз: масса (кг) в кисти «r», «l» или обеих «rl», с t0 до t1. aware — ждал ли человек такой вес."""

    mass: float
    hand: str = "r"
    t0: float = -1e3
    t1: float = 1e3
    aware: float = 0.85
    ramp: float = 0.35


@dataclass(frozen=True)
class Hit:
    """Удар или толчок: сила (Н) в сторону to (мир), в точку на звене joint, dur секунд."""

    force: float
    joint: str
    t: float
    to: tuple = (0.0, -1.0, 0.0)
    dur: float = 0.12
    at: tuple = (0.0, 0.0, 8.0)


@lru_cache(64)
def _lines(b):
    """Волокна для этого телосложения: точки в осях суставов и длина покоя."""
    ref, rig = Rig(MAN), Rig(b)
    out = []
    for ln in LINES:
        for n, s in SIDES.items():
            other = "l" if n == "r" else "r"
            pts = []
            for j, (x, y, z) in ln.points:
                jj = j.replace(".r", f".{n}").replace(".o", f".{other}")
                rj = j.replace(".o", ".l")
                d = v3(x, y, z) - ref.rest[rj]
                along = 1.0
                if rj in ("shoulder.r", "elbow.r", "hip.r", "hip.l", "knee.r", "knee.l", "spine", "chest", "pelvis"):
                    kid = {"shoulder": "elbow", "elbow": "wrist", "hip": "knee", "knee": "ankle", "spine": "chest", "chest": "neck", "pelvis": "spine"}[rj.split(".")[0]]
                    kid = kid + (rj[-2:] if "." in rj else "")
                    along = np.linalg.norm(rig.offset[kid]) / np.linalg.norm(ref.offset[kid])
                k = b.height / 176.0
                pts.append((IX[jj], (float(s * d[0] * k), float(d[1] * k), float(d[2] * along))))
            P = [rig.rest[ORDER[i]] + v3(o) for i, o in pts]
            rest = sum(np.linalg.norm(q - p) for p, q in zip(P, P[1:])) * (1 + ln.slack)
            out.append((f"{ln.name}.{n}", pts, float(rest), ln.force, ln.toe))
    return tuple(out)


def body(rig, tone=CALM):
    """Модель тела для счёта: _native.Body."""
    b = rig.build
    size = weight(b) / 68.0 * (b.height / 176.0)
    drives = []
    for j in ORDER:
        f, z, a, top, own, give, aim = DRIVES[j.split(".")[0]] if j in UPPER else (0,) * 7
        # Мелкое тело быстрее: частоты маятников растут как корень из обратной длины.
        f *= tone.stiff**0.5 * (176.0 / b.height) ** 0.5
        drives.append((f, z * tone.damp, min(a * tone.ahead, 1.0), top * size * tone.strength * (0.55 + 0.45 * b.muscle), own, give / size, aim))
    fibers = [(pts, rest, force * size * tone.fibers * (0.6 + 0.4 * b.muscle), toe, 0.4) for _, pts, rest, force, toe in _lines(b)] if tone.fibers > 0 else []
    return _native.Body([IX[PARENT[j]] if PARENT[j] else None for j in ORDER], [tuple(rig.offset[j]) for j in ORDER],
                        list(segments(b)), drives, fibers)  # fmt: skip


CALMLY, STRIDE = (0.004, 2e-4), (0.3, 2e-6)  # цена сдвига таза и цена его ускорения: стоя и на ходу


# ------------------------------------------------------------------ движение
def _hull(P):
    from shapely.geometry import MultiPoint

    h = MultiPoint(P).convex_hull
    if h.geom_type == "Polygon":
        q = h.buffer(-min(2.4, 0.3 * (4 * h.area / np.pi) ** 0.5 / 2))  # вес не ставят на самое ребро стопы
        h = q if q.geom_type == "Polygon" and not q.is_empty else h
        c = np.array(h.exterior.coords)[:-1]
        return c if h.exterior.is_ccw else c[::-1]
    return np.array(h.coords)


class Motion:
    """Исходное движение source(t) → Pose на отрезке [t0, t1], прожитое телом с массой.

    balance=False — опора не только на стопах (сидит, толкает стену, висит): путь таза не трогаем.
    То же на части отрезка — free(t) → bool.
    support(t) → точки (x, y) дополнительной опоры (сиденье, трость, поручень) или None.
    climate — climate.Climate; winded — запыхался к началу отрезка, 0…1."""

    FPS = 60.0

    def __init__(self, rig, source, t0, t1, tone=CALM, loads=(), hits=(), balance=True, support=None, free=None, climate=None, seed=0, winded=0.0):
        self.rig, self.source, self.t0, self.t1, self.tone = rig, source, float(t0), float(t1), tone
        self.loads, self.hits, self.balance, self.support = tuple(loads), tuple(hits), balance, support
        self.climate, self.seed, self.free, self.winded = climate, seed, free, float(winded)
        self._baked, self.short = None, {}

    # — счёт —
    def _bake(self):
        if self._baked is not None:
            return self._baked
        rig, fps = self.rig, self.FPS
        n = max(int(np.ceil((self.t1 - self.t0) * fps)) + 2, 8)
        self.ts = self.t0 + np.arange(n) / fps
        poses, L, P = [], np.zeros((n, len(ORDER), 3, 3)), np.zeros((n, 3))
        for i, t in enumerate(self.ts):
            pose = self.source(t)
            sk = rig.solve(pose)
            poses.append(pose)
            for j, q in IX.items():
                L[i, q] = sk.L[j]
            L[i, 0] = sk.R["pelvis"]
            P[i] = sk.p["pelvis"]
        self._breathe(P, L)
        L, P = self._mood(self._lean(self._slow(self._alive(L))), P)
        shift = np.zeros((n, 2))
        model = body(rig, self.tone)
        loads, pushes = self._outer()
        self.before = self._press(P, L, poses)
        if self.balance:
            home = self._home(self.before, poses)
            shift = self._plan(P, L, poses, self.before, home)
        Q = P + np.pad(shift, ((0, 0), (0, 1)))
        # Тело уже стоит под своим весом и натяжением, а не падает в позу в первом кадре.
        still = np.repeat(L[:1], 45, 0)
        rest = [q if q[3] < 0 else (*q[:2], 0.0, *q[3:]) for q in loads]
        rest = [(*q[:3], -10.0, *q[4:]) for q in rest]
        held = model.run(fps, np.repeat(Q[:1], 45, 0), still, rest, [], 8)[0][-1]
        out, torque, tension = model.run(fps, smooth(Q, fps, 12.0), L, loads, pushes, 8, held.tolist())
        out = self._turned(np.array(out), self.tremor)
        if self.balance:  # руки и корпус легли иначе, чем в исходной позе, — вес уточняется
            after = self._press(P, out, poses)
            shift = self._plan(P, out, poses, after, self._home(after, poses))
            self.shift1 = shift
            shift = shift + self._sway(P, out, poses)
        self.shift, self.torque, self.tension = shift, torque, tension
        self.L, self.P, self.poses = out, P, poses
        self._baked = self._finish()
        self._live()
        return self._baked

    # — жизнь —
    def _breathe(self, P, L):
        """Нагрузка и дыхание: чем больше работают мышцы, тем чаще и глубже вдох; отдышаться — не сразу."""
        fps, n = self.FPS, len(P)
        m, c, _ = self.masses(P, L)
        v = np.gradient(smooth(c, fps, 6.0), axis=0) * fps
        E = m * ((v**2).sum(-1) / 2 + G * c[..., 2]) * 1e-4  # Дж
        work = smooth(np.maximum(np.gradient(E, axis=0) * fps, 0).sum(1)[:, None], fps, 0.8)[:, 0]
        hold = sum(q.mass for q in self.loads) * 2.0
        goal = np.clip((work / m[:, : len(ORDER)].sum(1) * 68 + hold) / 420, 0, 1)
        e, self.exertion = self.winded, np.empty(n)
        for i in range(n):
            e += (goal[i] - e) / ((22.0 if goal[i] > e else 45.0) * fps)
            self.exertion[i] = e
        self.sky = [self.climate.at(t) for t in self.ts] if self.climate else None
        cold = np.array([q.shiver + 0.5 * q.huddle for q in self.sky]) if self.sky else np.zeros(n)
        heat = np.array([q.droop for q in self.sky]) if self.sky else np.zeros(n)
        rate = (13.5 + 25 * self.exertion**0.7 + 5 * cold + 6 * heat) / 60
        ph = np.cumsum(rate) / fps + 0.37 * self.seed
        u = ph % 1.0
        # Вдох короче выдоха, после выдоха — пауза; у запыхавшегося паузы нет.
        rest = 0.18 * (1 - self.exertion)
        inn, out = 0.40 * (1 - rest), 1 - rest
        w = np.where(u < inn, u / inn, np.where(u < out, 1 - (u - inn) / (out - inn), 0.0))
        self.breath = 2 * (w * w * (3 - 2 * w)) - 0.8
        self.depth = 0.75 + 1.5 * self.exertion + 0.3 * heat - 0.15 * cold
        self.phase = u

    def _mood(self, L, P):
        """Дыхание, озноб и поза от погоды — поворотами суставов до того, как ими займётся физика."""
        L, P, n, t = L.copy(), P.copy(), len(L), self.ts
        zero = np.zeros(n)
        turn, self.tremor = {}, {}

        def add(j, to=turn, **deg):
            for k, v in deg.items():
                to.setdefault(j, {}).setdefault(k, zero.copy())
                to[j][k] = to[j][k] + v

        b = self.breath * self.depth
        add("chest", bend=-0.55 * b)
        add("spine", bend=-0.25 * b)
        add("neck", bend=0.5 * b)
        for s in SIDES:
            add(f"clav.{s}", shrug=0.75 * b)
        if self.sky:
            cold, shiver, hot = (np.array([getattr(q, k) for q in self.sky]) for k in ("huddle", "shiver", "droop"))
            add("spine", bend=4.5 * cold + 3.0 * hot)
            add("chest", bend=6.0 * cold + 3.0 * hot)
            add("neck", bend=-3.0 * cold + 5.0 * hot)
            rng = np.random.default_rng(self.seed * 104729 + 5)
            for s, sg in SIDES.items():
                add(f"clav.{s}", shrug=10.0 * cold - 3.0 * hot, forward=7.0 * cold)
                # Руки прижимаются к бокам и сгибаются — но только свободные, не занятые делом.
                q = L[:, IX[f"shoulder.{s}"]]
                low = np.clip(1 - (np.degrees(np.arccos(np.clip(q[:, 2, 2], -1, 1))) - 18) / 25, 0, 1)
                busy = np.array([any(s in c.hand and c.t0 <= x <= c.t1 for c in self.loads) for x in t])
                k = smooth((cold * low * ~busy)[:, None], self.FPS, 1.0)[:, 0]
                out = np.degrees(np.arctan2(-q[:, 0, 2] * sg, q[:, 2, 2]))
                add(f"shoulder.{s}", out=-k * np.clip(out + 1.0, 0, 12), forward=7 * k, twist=-16 * k)
                add(f"elbow.{s}", bend=34 * k)
            # Озноб: мышцы дрожат на 8–11 Гц приступами, у каждой группы свой счёт. Дрожь — внутри мышц,
            # тело ею не разгоняют, поэтому она ложится поверх готового движения (_shake).
            if shiver.max() > 0.02:
                wave = lambda f: np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))  # noqa: E731
                fit = np.clip(0.55 + 0.5 * wave(0.41) + 0.35 * wave(0.93), 0.08, 1.3) * shiver
                f0 = 9.2 * (176 / self.rig.build.height) ** 0.5
                for j, amp in (("chest", 0.35), ("neck", 0.45), ("head", 0.35), ("clav.r", 0.6), ("clav.l", 0.6), ("shoulder.r", 0.8), ("shoulder.l", 0.8),
                               ("elbow.r", 1.5), ("elbow.l", 1.5), ("wrist.r", 1.6), ("wrist.l", 1.6)):  # fmt: skip
                    key = {"shoulder": "forward", "clav": "shrug", "wrist": "flex"}.get(j.split(".")[0], "bend")
                    f = f0 * rng.uniform(0.9, 1.12)
                    add(j, self.tremor, **{key: amp * fit * (wave(f) + 0.35 * wave(1.93 * f))})
                P[:, 0] += 0.045 * fit * wave(f0)
                P[:, 2] += 0.030 * fit * wave(f0 * 1.07)
        return self._turned(L, turn), P

    @staticmethod
    def _turned(L, turn):
        for j, a in turn.items():
            D = np.stack([local_matrix(j, {k: float(v[q]) for k, v in a.items()}) for q in range(len(L))])
            L[:, IX[j]] = D @ L[:, IX[j]]
        return L

    def _live(self):
        """Моменты во всех суставах, качание мягкого, хват: то, из чего кадр складывает life.Life."""
        rig, fps, n = self.rig, self.FPS, len(self.ts)
        b = rig.build
        p, R = np.zeros((n, len(ORDER), 3)), np.zeros((n, len(ORDER), 3, 3))
        for i, q in enumerate(self._baked):
            sk = rig.solve(q)
            for j, k in IX.items():
                p[i, k], R[i, k] = sk.p[j], sk.R[j]
        self.face = p[:, IX["head"]], R[:, IX["head"]]
        seg = segments(b)
        after = self._press(self.P + np.pad(self.shift, ((0, 0), (0, 1))), self.L, self.poses)
        F = after["mass"][:, None] * (after["A"] + (0, 0, G))
        acc = np.gradient(np.gradient(smooth(p, fps, 8.0), axis=0), axis=0) * fps**2
        down = np.array([[bool(self._support(self.poses)[i]) and p[i, IX[f"ankle.{s}"], 2] < 0.075 * b.height for s in SIDES] for i in range(n)])
        F = np.where(down.any(1)[:, None], np.maximum(F, (-1e9, -1e9, 0)), 0)
        tau = np.array(self.torque, float)
        if len(tau) < n:
            tau = np.concatenate([tau, np.repeat(tau[-1:], n - len(tau), 0)])
        legs = life.leg_torques(seg, p, R, after["press"], F, down, acc)
        for s in SIDES:
            for j in ("hip", "knee", "ankle"):
                tau[:, IX[f"{j}.{s}"]] = legs[:, IX[f"{j}.{s}"]]
        self.tau = smooth(tau.reshape(n, -1), fps, 5.0).reshape(n, -1, 3)
        # Мягкое: грузики на пружинах у точек тела. На холоде ткани жёстче — качаются меньше и чаще;
        # под трикотажем тоже: вещь прижимает их к телу.
        h, names, at, freq, damp, top = b.height / 176, [], [], [], [], []
        stiff = float(np.mean([q.stiff for q in self.sky])) if self.sky else 1.0
        for nm, (j, q, f, z, lim, fat, region) in life.SOFT.items():
            hold = life.held(rig.wear, region)
            for s, sg in SIDES.items():
                if nm == "живот" and s == "l":
                    continue
                i = IX[j if j in IX else f"{j}.{s}"]
                names.append((nm, s))
                at.append(p[:, i] + R[:, i] @ (v3(sg * q[0], q[1], q[2]) * h))
                soft = 1 + fat * (b.fat - 0.15) * 2.2
                freq.append(f * (stiff / max(soft, 0.4) / (1 - hold)) ** 0.5 * h**-0.5)
                damp.append(z * stiff**0.5 + 0.25 * hold)
                top.append(lim * h * max(soft, 0.35) / stiff * (1 - hold) * (1.0 if b.adult else 0.0) + 1e-6)
        out = np.asarray(_native.wobble(fps, np.stack(at, 1).tolist(), freq, damp, top))
        if b.sex == "f" and b.adult:
            c, Rc = p[:, IX["chest"]], smooth(R[:, IX["chest"]].reshape(n, 9), fps, 12.0).reshape(n, 3, 3)
            more = []
            for s, sg in SIDES.items():
                spot = smooth(c + Rc @ (v3(sg * life.BUST_AT[0], *life.BUST_AT[1:]) * h), fps, 12.0)
                names.append(("грудь", s))
                more.append(life.bust_motion(b, rig.wear, spot, Rc, life.arm_lift(Rc, R[:, IX[f"shoulder.{s}"]]), fps, stiff))
            out = np.concatenate([out, np.stack(more, 1)], 1)
        self.soft_names, self.soft = names, out

    def vapour(self, t):
        """Пар изо рта к моменту t: [(точка в мире, радиус см, плотность)…] — рисует climate.fog."""
        self._bake()
        if not self.sky:
            return []
        out, hh, step = [], self.rig.build.head_h, 1 / 14
        for k in range(int(np.ceil((t - 3.0 - self.ts[0]) / step)), int((t - self.ts[0]) / step) + 1):
            s = k * step
            i = int(round(s * self.FPS))
            if i < 0 or i >= len(self.ts):
                continue
            u, rest = self.phase[i], 0.18 * (1 - self.exertion[i])
            inn, end = 0.40 * (1 - rest), 1 - rest
            sky = self.sky[i]
            if not inn < u < end or sky.vapour < 0.02:
                continue
            age = t - self.ts[0] - s
            blow = np.sin(np.pi * (u - inn) / (end - inn)) ** 0.6
            rng = np.random.default_rng(self.seed * 31 + k)
            P, R = self.face[0][i], self.face[1][i]
            d = R @ v3(rng.normal(0, 0.09), 1.0, -0.36 + rng.normal(0, 0.07))
            far = 105 * (0.7 + 0.3 * self.depth[i]) * blow / 2.7 * (1 - np.exp(-2.7 * age))
            at = P + R @ v3(0, 0.44, -0.13) * hh + d * far + v3(0.0, 0.0, 7.0 * age) + rng.normal(0, 1.6, 3) * age**0.5
            out.append((at, 1.6 + 8.5 * age**0.75, float(0.20 * sky.vapour * blow * min(age / 0.10, 1) * np.exp(-age / (0.75 + 0.35 * sky.vapour)))))
        return out

    def life(self, t, i, w):
        mix = lambda a: a[i] * (1 - w) + a[i + 1] * w  # noqa: E731
        tau, soft = mix(self.tau), mix(self.soft)
        sky = self.climate.at(t) if self.climate else None
        grip = {}
        for s in SIDES:
            g = 0.0
            for c in self.loads:
                if s in c.hand:
                    e = np.clip((t - c.t0) / c.ramp, 0, 1) * np.clip((c.t1 - t) / c.ramp, 0, 1)
                    g = max(g, float(e) * min(1.0, c.mass / len(c.hand) / 14))
            grip[s] = g
        tense = float(np.clip(0.3 * (self.tone.stiff - 1) + (0.35 * sky.shiver + 0.1 * sky.huddle if sky else 0), 0, 0.6))
        return life.Life(torque={j: tau[k] for j, k in IX.items()}, soft={k: soft[q] for q, k in enumerate(self.soft_names)}, breath=float(mix(self.breath)),
                         depth=float(mix(self.depth)), tense=tense, grip=grip, exertion=float(mix(self.exertion)), climate=sky, t=float(t), phase=float(self.phase[i]))  # fmt: skip

    def _alive(self, L):
        """Покачивание живой стойки: медленный дрейф корпуса и головы, у каждого свой."""
        k = self.tone.alive
        if k <= 0:
            return L
        rng = np.random.default_rng(self.seed * 7919 + 13)
        t = self.ts
        L = L.copy()
        for j, amp in (("pelvis", 0.35), ("spine", 0.45), ("chest", 0.4), ("neck", 0.7), ("head", 0.9),
                       ("shoulder.r", 0.8), ("shoulder.l", 0.8), ("elbow.r", 1.2), ("elbow.l", 1.2), ("wrist.r", 1.5), ("wrist.l", 1.5)):  # fmt: skip
            w = np.zeros((len(t), 3))
            for f in (0.11, 0.19, 0.31, 0.53):
                a, p = rng.normal(0, 1, 3) * (0.11 / f) ** 0.5, rng.uniform(0, 2 * np.pi, 3)
                w += a * np.sin(2 * np.pi * f * rng.uniform(0.85, 1.15) * t[:, None] + p)
            L[:, IX[j]] = rotations(np.radians(amp * k * 0.6) * w) @ L[:, IX[j]]
        return L

    def _outer(self):
        loads, pushes = [], []
        L = self.rig.build.hand * self.rig.build.height
        for c in self.loads:
            for h in c.hand:
                loads.append((IX[f"wrist.{h}"], (0.0, 0.0, -0.55 * L), c.mass / len(c.hand), c.t0 - self.ts[0], c.t1 - self.ts[0], c.ramp, c.aware))
        for h in self.hits:
            f = v3(h.to) / max(np.linalg.norm(h.to), 1e-9) * h.force
            pushes.append((IX[h.joint], tuple(map(float, h.at)), tuple(map(float, f)), h.t - self.ts[0], h.t + h.dur - self.ts[0]))
        return loads, pushes

    def _chain(self, P, L):
        """Положения и мировые повороты всех суставов по всем кадрам сразу."""
        p, R = np.zeros((len(P), len(ORDER), 3)), np.zeros_like(L)
        for j, i in IX.items():
            q = PARENT[j]
            if q is None:
                p[:, i], R[:, i] = P, L[:, i]
            else:
                q = IX[q]
                p[:, i] = p[:, q] + R[:, q] @ self.rig.offset[j]
                R[:, i] = R[:, q] @ L[:, i]
        return p, R

    def masses(self, P, L):
        """→ массы (N, S), центры (N, S, 3), моменты вращения (N, S, 3): звенья и грузы."""
        fps = self.FPS
        p, R = self._chain(P, L)
        seg = segments(self.rig.build)
        m = np.tile([s[0] for s in seg], (len(P), 1))
        c = p + np.einsum("nsij,sj->nsi", R, np.array([s[1] for s in seg]))
        dR = np.gradient(R, axis=0) * fps
        W = dR @ np.swapaxes(R, 2, 3)
        w = np.stack([W[..., 2, 1] - W[..., 1, 2], W[..., 0, 2] - W[..., 2, 0], W[..., 1, 0] - W[..., 0, 1]], -1) / 2
        I = R @ np.array([s[2] for s in seg]) @ np.swapaxes(R, 2, 3)
        spin = (I @ w[..., None])[..., 0]
        for q in self._outer()[0]:
            t = self.ts - self.ts[0]
            e = np.clip((t - q[3]) / q[5], 0, 1) * np.clip((q[4] - t) / q[5], 0, 1)
            m = np.column_stack([m, q[2] * e * e * (3 - 2 * e)])
            c = np.concatenate([c, (p[:, q[0]] + R[:, q[0]] @ v3(q[1]))[:, None]], 1)
            spin = np.concatenate([spin, np.zeros((len(P), 1, 3))], 1)
        return m, c, spin

    def _press(self, P, L, poses):
        """Точка давления тела на пол, центр масс и опора по кадрам."""
        fps = self.FPS
        m, c, spin = self.masses(P, L)
        M = m.sum(1, keepdims=True)
        C = smooth((m[..., None] * c).sum(1) / M, fps, 5.0)
        A = np.gradient(np.gradient(C, axis=0), axis=0) * fps**2
        v = np.gradient(c, axis=0) * fps
        vC = np.gradient(C, axis=0) * fps
        H = (np.cross(c - C[:, None], m[..., None] * (v - vC[:, None])) + spin).sum(1)
        dH = np.gradient(smooth(H, fps, 5.0), axis=0) * fps
        up = np.maximum(G + A[:, 2], 0.25 * G)
        off = -C[:, 2:3] / up[:, None] * A[:, :2]
        off[:, 0] -= dH[:, 1] / (M[:, 0] * up)
        off[:, 1] += dH[:, 0] / (M[:, 0] * up)
        far = np.linalg.norm(off, axis=1, keepdims=True)
        press = C[:, :2] + off * np.minimum(1, 70 / np.maximum(far, 1e-6))
        return {"C": C, "A": A, "press": press, "arm": C[:, 2] / up, "force": M[:, 0] * (G + A[:, 2]) / 100, "mass": M[:, 0]}

    def _support(self, poses):
        """Контур опоры в каждом кадре: подошвы, которые на полу и не едут."""
        if getattr(self, "_sup", None) is not None:
            return self._sup
        rig, b = self.rig, self.rig.build
        F = b.foot * b.height
        ankle = rig.rest["ankle.r"][2]
        y1 = rig.rest["toe.r"][1] - rig.rest["ankle.r"][1]
        corners = {n: np.array([(s * -0.17 * F, -0.21 * F, -ankle), (s * 0.16 * F, -0.21 * F, -ankle), (s * 0.22 * F, y1, -ankle), (s * -0.2 * F, y1 + 0.02 * F, -ankle),
                                (s * -0.12 * F, y1 + 0.24 * F, -ankle)]) for n, s in SIDES.items()}  # fmt: skip
        at = {}
        for n in SIDES:
            Q = np.full((len(poses), 5, 3), 99.0)
            for i, pose in enumerate(poses):
                pl = pose.plant.get(n)
                if pl is None:
                    sk = rig.solve(pose)
                    A, R = sk.p[f"ankle.{n}"], sk.R[f"ankle.{n}"]
                else:
                    A, R = _ankle_target(rig, pl, n), rz(pl.heading) @ rx(pl.pitch - pl.heel)
                Q[i] = A + corners[n] @ R.T
                if (R[2, 1] < -0.05) and abs(Q[i, 2, 2]) < 2.6:  # на носках: пальцы лежат, пятка в воздухе
                    Q[i, 4, 2] = 0.0
            v = np.linalg.norm(np.gradient(Q[..., :2], axis=0), axis=-1) * self.FPS
            at[n] = (Q, (Q[..., 2] < 2.2) & (v < 70.0))
        out = []
        for i in range(len(poses)):
            pts = [q[:2] for n in SIDES for q, ok in zip(at[n][0][i], at[n][1][i]) if ok]
            extra = self.support(self.ts[i]) if self.support else None
            if extra is not None:
                pts += [np.asarray(e, float)[:2] for e in extra]
            out.append([tuple(map(float, c)) for c in _hull(np.array(pts))] if pts else [])
        # Мигание в один-два кадра — шум записи, а не прыжок.
        for i in range(2, len(out) - 2):
            if not out[i] and (out[i - 1] and (out[i + 1] or out[i + 2])):
                out[i] = out[i - 1]
        self._sup = out
        return out

    def _plan(self, P, L, poses, q, home):
        sup = list(self._support(poses))
        # Стопа едва коснулась или вот-вот оторвётся: веса на ней нет, и требовать с неё нечего.
        light = q["force"] < 0.45 * q["mass"] * G / 100
        held = np.array([bool(self.free and self.free(t)) for t in self.ts])
        for i in np.flatnonzero(light | held):
            if sup[i] or held[i]:
                x, y = q["press"][i]
                sup[i] = [(x - 99, y - 99), (x + 99, y - 99), (x + 99, y + 99), (x - 99, y + 99)]
        plan = lambda how: np.asarray(_native.plan_mass(self.FPS, (q["press"] + home).tolist(), q["A"][:, :2].tolist(), q["arm"].tolist(), sup, *how, 160)) + home  # noqa: E731
        d = plan(CALMLY)
        # Стоя вес переносят плавно и заранее. На ходу иначе: таз держится над шагом и чуть разгоняется
        # и тормозит внутри него — иначе всё тело отъезжает назад и человек идёт, будто присев.
        go = np.linalg.norm(np.gradient(q["C"][:, :2], axis=0), axis=1) * self.FPS
        w = smooth(np.clip((go[:, None] - 25) / 35, 0, 1), self.FPS, 1.0)
        if w.max() > 0.02:
            d = d * (1 - w) + plan(STRIDE) * w
        # Больше, чем на полступни, человека не двигаем: дальше это уже другое движение.
        far = np.linalg.norm(d, axis=1, keepdims=True)
        top = 0.09 * self.rig.build.height
        return d * top * np.tanh(far / top) / np.maximum(far, 1e-9)

    def _slow(self, L):
        """Тяжёлым не машут: чем больше груз, тем плавнее человек ведёт руку, — рывков в замысле нет."""
        t = self.ts
        for s in SIDES:
            kg = np.zeros(len(t))
            for c in self.loads:
                if s in c.hand:
                    e = np.clip((t - c.t0) / c.ramp, 0, 1) * np.clip((c.t1 - t) / c.ramp, 0, 1)
                    kg = kg + c.mass / len(c.hand) * e
            if kg.max() < 1:
                continue
            L = L.copy()
            size = self.rig.build.muscle * (self.rig.build.height / 176) ** 2
            cut = float(np.clip(9.0 / (1 + kg.max() / (2.6 * size)), 0.9, 9.0))
            w = np.clip(kg / kg.max(), 0, 1)[:, None, None]
            for j in ("shoulder", "elbow", "wrist"):
                i = IX[f"{j}.{s}"]
                soft = smooth(L[:, i].reshape(len(t), 9), self.FPS, cut).reshape(-1, 3, 3)
                L[:, i] = orthonormal(L[:, i] * (1 - w) + soft * w)
        return L

    def _lean(self, L):
        """Навстречу грузу: корпус отклоняется от него, пока общий центр масс не вернётся почти на место."""
        if not self.loads:
            return L
        m, c, _ = self.masses(np.zeros((len(L), 3)), L)
        n = len(ORDER)
        up = [IX[j] for j in UPPER]
        extra = m[:, n:]
        if extra.max() < 0.3:
            return L
        lever = (extra[..., None] * c[:, n:])[..., :2].sum(1)  # кг·см от оси таза
        Mu = m[:, up].sum(1)
        high = (m[:, up] * c[:, up, 2]).sum(1) / Mu
        th = np.radians(16) * np.tanh(0.5 * lever / (Mu * high)[:, None] / np.radians(16))
        th = smooth(th, self.FPS, 1.6)  # человек начинает отклоняться ещё до того, как груз повис
        L = L.copy()
        ax = np.stack([th[:, 1], -th[:, 0], np.zeros(len(th))], 1)  # ось: чтобы верх ушёл от груза
        Rp = L[:, 0]
        for j, k in (("pelvis", 0.15), ("spine", 0.5), ("chest", 0.35), ("neck", -0.7)):
            i = IX[j]
            loc = ax if j == "pelvis" else (np.swapaxes(Rp, 1, 2) @ ax[..., None])[..., 0]
            L[:, i] = rotations(loc * k) @ L[:, i]
        return L

    def _home(self, q, poses):
        """Куда человеку удобно ставить вес: стоя — ближе к середине опоры, а не к её краю."""
        sup = self._support(poses)
        fps = self.FPS
        want = np.zeros((len(poses), 2))
        for i, s in enumerate(sup):
            if s:
                want[i] = np.mean(s, 0) - q["C"][i, :2]
            if self.free and self.free(self.ts[i]):
                want[i] = 0
        slow = np.linalg.norm(np.gradient(q["C"][:, :2], axis=0), axis=1) * fps
        w = 0.4 * np.clip(1 - slow / 35, 0, 1)
        return smooth(want * smooth(w[:, None], fps, 1.0), fps, 0.8)

    def _sway(self, P, L, poses):
        """После толчка тело — опрокинутый маятник. Сначала вес ловят стопы; если точка, куда тело
        падает, вышла за опору, человек шагает туда ногой, потом приставляет вторую. Поперёк
        толчка он держится взмахом рук и постановкой стоп — там маятник не рассматривается."""
        n = len(P)
        d, self.steps = np.zeros((n, 2)), {k: np.zeros((n, 3)) for k in SIDES}
        if not self.hits:
            return d
        H, dt = self.rig.build.height, 1 / self.FPS
        F = self.rig.build.foot * H
        leg = self.rig.thigh("r") + self.rig.shin("r")
        m, w0 = weight(self.rig.build), (G / self.before["C"][:, 2].mean()) ** 0.5
        own = self.before["C"][:, :2] + self.shift1  # где тело было бы без толчка
        busy = np.linalg.norm(smooth(np.gradient(own, axis=0) * self.FPS, self.FPS, 2.0), axis=1) > 32
        x, v = np.zeros(2), np.zeros(2)
        off = {k: np.zeros(2) for k in SIDES}
        swing, ready, way = None, 0.0, np.zeros(2)  # swing: (нога, начало, длительность, откуда, куда); way — куда толкнули
        for i in range(1, n):
            t = self.ts[i]
            f = np.zeros(2)
            for hit in self.hits:
                u = (t - hit.t) / hit.dur
                if 0 <= u < 1:
                    to = v3(hit.to)[:2] / np.linalg.norm(hit.to)
                    f += np.sin(np.pi * u) * hit.force * 100 * to / m
                    if swing is None:
                        way = to / max(np.linalg.norm(to), 1e-9)
                    ready = max(ready, hit.t + 0.13)  # раньше нога не отзывается
            sole = {}
            for k in SIDES:
                pl = poses[i].plant.get(k)
                if pl is not None and pl.at[2] < 1.5 and not (swing and swing[0] == k):
                    Rh = rz(pl.heading)
                    sole[k] = np.array([(v3(pl.at) + Rh @ v3(a * F, b * F, 0))[:2] + off[k] for a, b in ((-0.15, -0.18), (0.15, -0.18), (0.17, 0.6), (-0.15, 0.6))])
            mid = sum(off.values()) / 2
            walks = busy[i] or len(sole) + bool(swing) < 2 or bool(self.free and self.free(t))
            fall = own[i] + x + v / w0  # сюда тело придёт, если ничего не сделать
            press = fall + 0.55 * (fall - own[i] - mid)
            if walks:
                # На ходу лишних шагов нет: толчок гасится за шаг-другой, а стопы ложатся со сдвигом.
                swing, press = None, own[i] + x + (4.5 / w0**2) * v
                for k in SIDES:
                    if k not in sole:
                        off[k] = off[k] + (x + v / 4.5 - off[k]) * (1 - np.exp(-dt / 0.07))
            elif sole:
                A = np.concatenate(list(sole.values())) @ way
                lo, hi = min(float(A.min()), float(own[i] @ way)), max(float(A.max()), float(own[i] @ way))
                q, at = float(press @ way), float(fall @ way)
                press = press + way * (np.clip(q, lo, hi) - q)
                miss = max(at - hi, lo - at)
                if swing is None and t > ready and len(sole) == 2:
                    lead = {k: float(sole[k].mean(0) @ way) for k in SIDES}
                    far, near = max(SIDES, key=lead.get), min(SIDES, key=lead.get)
                    feet = [v3(poses[i].plant[k].at)[:2] for k in SIDES]
                    gap = {k: float(np.linalg.norm(own[i] + x - sole[k].mean(0))) for k in SIDES}
                    late = max(SIDES, key=gap.get)
                    aside = abs(float(way @ (feet[0] - feet[1]))) > 0.6 * np.linalg.norm(feet[0] - feet[1])
                    if at - hi > 0.5:
                        T = 0.30 * (H / 176) ** 0.5
                        # Шагает разгруженная нога — та, от которой падают; вбок она заходит перед опорной.
                        o = far
                        edge = float(np.max(sole[o] @ way))
                        land = edge + (at - edge) * float(np.exp(w0 * T)) + 0.05 * H
                        step = min(land - float(np.max((sole[near] - off[near]) @ way)), float(off[o] @ way) + 0.42 * H + (lead[far] - lead[near] if aside else 0))
                        step = max(step, float(off[near] @ way) + 0.10 * H)
                        front = (rz(poses[i].plant[near].heading) @ v3(0, 0.075 * H, 0))[:2] if aside else np.zeros(2)
                        swing = (near, t, T, off[near].copy(), off[near] * 1.0 + way * (step - float(off[near] @ way)) + front)
                    elif not aside and gap[late] > 0.34 * leg and np.linalg.norm(off["r"] - off["l"]) > 2:
                        # Тело ушло далеко от стопы: нога догоняет сразу, а не держится за пол, роняя таз.
                        o = "l" if late == "r" else "r"
                        swing = (late, t, 0.34 * (H / 176) ** 0.5, off[late].copy(), off[o].copy())
                    elif lo - at > 0.5:  # шагнул с запасом и валится обратно — теперь ловить надо с той стороны
                        way = -way
                    elif miss < 0 and np.linalg.norm(off["r"] - off["l"]) > 2 and np.linalg.norm(v) < 16:
                        swing = (near, t, 0.46, off[near].copy(), off[far].copy())
            else:
                press = fall
            v = v + (f + w0**2 * (own[i] + x - press)) * dt
            x = x + v * dt
            if np.linalg.norm(x) > 1.3 * H:  # так далеко на ногах не удержаться: дальше тело не ведём
                x, v = x * (1.3 * H / np.linalg.norm(x)), v * 0
            for k in SIDES:
                lift = 0.0
                if swing and swing[0] == k:
                    _, s0, T, a0, b0 = swing
                    u = min((t - s0) / T, 1.0)
                    e = u * u * u * (10 - 15 * u + 6 * u * u)
                    off[k] = a0 + (b0 - a0) * e
                    lift = min(0.045 * H, 0.012 * H + 0.12 * float(np.linalg.norm(b0 - a0))) * np.sin(np.pi * u) ** 1.3
                    if u >= 1:
                        swing, ready = None, t + 0.08
                self.steps[k][i] = (*off[k], lift)
            d[i] = x
        return d

    def _finish(self):
        """Готовые кадры: корень, повороты, стопы — остаётся смешать соседние."""
        rig = self.rig
        lo, hi = LIMITS["elbow"]["bend"]
        done = []
        for i, pose in enumerate(self.poses):
            q = Pose(root=(self.P[i, 0] + self.shift[i, 0], self.P[i, 1] + self.shift[i, 1], self.P[i, 2]), heading=0.0,
                     plant=self._stepped(pose.plant, i), reach=dict(pose.reach), girdle=False)  # fmt: skip
            for j, k in IX.items():
                a = angles_of(j, self.L[i, k])
                a.pop("off", None)
                if j.startswith("wrist"):
                    a.pop("twist", None)
                if j.startswith("elbow"):
                    a["bend"] = float(np.clip(a["bend"], 3.0, hi))
                q.angles[j] = a
            done.append(q)
        if self.balance:
            self._lower(done)
            for q in done:
                stretch(self.rig, q)
        # Стопа в воздухе, до которой нога не достаёт, идёт за телом, а не растягивает его.
        self.short = {n: np.zeros((len(done), 3)) for n in SIDES}
        for i, q in enumerate(done):
            if any(not self._planted(n, i) for n in q.plant):
                sk = rig.solve(q)
                for note in sk.notes:
                    if note[0] == "unreachable" and str(note[1]).startswith("нога"):
                        n = note[1][-1]
                        hip = sk.p[f"hip.{n}"]
                        go = hip - sk.p[f"ankle.{n}"]
                        self.short[n][i] = go / np.linalg.norm(go) * (note[2] + 0.15)
        for n in SIDES:
            if np.abs(self.short[n]).max() > 0:
                soft = smooth(self.short[n], self.FPS, 7.0)
                far, was = np.linalg.norm(soft, axis=1), np.linalg.norm(self.short[n], axis=1)
                self.short[n] = np.where((far < was)[:, None], self.short[n], soft)
                for i, q in enumerate(done):
                    self.short[n][i] *= 0.0 if self._planted(n, i) and was[i] == 0 else 1.0
        return done

    def _lower(self, done):
        """Ноги не растягиваются. Первые сантиметр-полтора добирает стопа (gait.stretch), остальное —
        таз: опускается заранее и гладко, на всю ширину шага, а не проваливается за кадр."""
        need = np.zeros(len(done))
        for i, q in enumerate(done):
            on = [n for n in q.plant if self._planted(n, i)]
            if on:
                need[i] = lack(self.rig, q, on)
        self.dip = np.zeros(len(done))
        if need.max() > 0:
            wide = 0.14 if self.hits else 0.3  # на ходу — на весь шаг; спасаясь от падения — коротко
            self.dip = self._over(need, wide)
            for h in self.hits:  # толчка никто не ждёт: до него тело о нём не знает
                before = np.where(self.ts < h.t, need, 0.0)
                w = np.clip((self.ts - h.t) / 0.15, 0, 1)
                self.dip = np.maximum(self._over(before, wide), self.dip * w * w * (3 - 2 * w))
            for q, d in zip(done, self.dip):
                q.root = (q.root[0], q.root[1], q.root[2] - float(d))

    def _over(self, need, wide):
        """Гладкая кривая, которая нигде не ниже need: наибольшее в окне, сглаженное тем же окном."""
        r = int(wide * self.FPS)
        pad = np.pad(need, 2 * r, mode="edge")
        top = np.lib.stride_tricks.sliding_window_view(pad, 2 * r + 1).max(1)
        bell = np.cos(np.linspace(-np.pi / 2, np.pi / 2, 2 * r + 3)[1:-1]) ** 2
        return np.convolve(top, bell / bell.sum(), mode="valid")

    def _stepped(self, plant, i, w=0.0):
        k = min(i + 1, len(self.P) - 1)
        out = {}
        for n, pl in plant.items():
            o = np.zeros(3)
            for part in ((self.steps,) if self.hits and self.balance else ()) + ((self.short,) if self.short else ()):
                o = o + part[n][i] * (1 - w) + part[n][k] * w
            out[n] = Plant(tuple(v3(pl.at) + o), pl.heading, pl.pitch, pl.heel, pl.pole)
        return out

    def _planted(self, n, i):
        pl = self.poses[i].plant.get(n)
        if pl is None:
            return False
        a, b = self.poses[max(i - 1, 0)].plant.get(n), self.poses[min(i + 1, len(self.poses) - 1)].plant.get(n)
        return a is not None and b is not None and np.linalg.norm(np.subtract(a.at, b.at)[:2]) * self.FPS / 2 < 60

    # — кадр —
    def pose(self, t):
        done = self._bake()
        x = float(np.clip((t - self.ts[0]) * self.FPS, 0, len(done) - 1.001))
        i, w = int(x), x - int(x)
        a, b = done[i], done[i + 1]
        src = self.source(t)
        out = Pose(root=tuple(np.array(a.root) * (1 - w) + np.array(b.root) * w), heading=0.0, girdle=False, plant=self._stepped(src.plant, i, w), reach=dict(src.reach))
        R = orthonormal(self.L[i] * (1 - w) + self.L[i + 1] * w)
        for j, k in IX.items():
            q = angles_of(j, R[k])
            q.pop("off", None)
            if j.startswith("wrist"):
                q.pop("twist", None)
            if j.startswith("elbow"):
                q["bend"] = float(np.clip(q["bend"], 3.0, LIMITS["elbow"]["bend"][1]))
            out.angles[j] = q
        for n in src.plant:  # пальцы стоящей стопы ведёт исходная поза
            if f"toe.{n}" in src.angles:
                out.angles[f"toe.{n}"] = dict(src.angles[f"toe.{n}"])
        if self.balance:
            stretch(self.rig, out)
        out.life = self.life(t, i, w)
        return out

    __call__ = pose

    def effort(self, t):
        """Моменты мышц в суставах (Н·м) в момент t: чем больше, тем твёрже мышцы вокруг."""
        self._bake()
        i = int(np.clip(round((t - self.ts[0]) * self.FPS), 0, len(self.ts) - 1))
        return {j: self.tau[i, k] for j, k in IX.items()}

    def report(self):
        """Насколько исходное движение было физически возможным и что исправлено."""
        self._bake()
        i0 = 4
        sup = self._support(self.poses)

        def out(press, d):
            from shapely.geometry import MultiPoint, Point

            on = self.before["force"] > 0.45 * self.before["mass"] * G / 100
            if self.free:  # сидит или держится — стопы не вся опора
                on &= ~np.array([bool(self.free(t)) for t in self.ts])
            e = [MultiPoint(s).convex_hull.distance(Point(*(p + q))) for s, p, q, k in zip(sup[i0:-4], press[i0:-4], d[i0:-4], on[i0:-4]) if s and k]
            return np.array(e) if e else np.zeros(1)

        a = out(self.before["press"], np.zeros_like(self.shift))
        d2 = np.gradient(np.gradient(self.shift, axis=0), axis=0) * self.FPS**2
        after = self._press(self.P + np.pad(self.shift, ((0, 0), (0, 1))), self.L, self.poses)
        b = out(after["press"], np.zeros_like(self.shift))
        return {"вес, кг": round(float(self.before["mass"].mean()), 1), "мимо опоры было, см": round(float(np.percentile(a, 95)), 1),
                "мимо опоры стало, см": round(float(np.percentile(b, 95)), 1), "сдвиг таза, см": round(float(np.abs(self.shift).max()), 1),
                "рывок поправки": round(float(np.abs(d2).max()))}  # fmt: skip


__all__ = ["CALM", "LOOSE", "TENSE", "WEAK", "Carry", "Hit", "Motion", "Plant", "Tone", "body", "segments", "weight"]
