"""Живое тело: фигура, которая сама держится на ногах, шагает, падает и встаёт.

Здесь нет ключевых поз. Сцена описывает среду и события — пол, перила, толчок, мяч, — а движение
получается само: у каждой кости масса, у каждого сустава мышца с пределом силы, и рефлексы решают, чего
мышцы хотят (crates/reflex, устройство описано в docs/REFLEX.md).

    stage = Stage()
    stage.floor()
    hero = stage.person(fig.rig, at=(0, 0), heading=0)
    stage.push(1.0, hero, (0, 200, 0), seconds=0.2)        # через секунду толкнули в спину
    take = stage.run(6.0)                                  # прожить шесть секунд один раз

    fig.surfaces(take.skel(hero, t), ...)                  # кадр — по-прежнему функция времени
    take.alive(fig, hero, t).surfaces(...)                 # то же, но с живым взглядом и морганием

Физика идёт только вперёд, а кадры Curio рисуются в любом порядке и в разных процессах. Поэтому сначала
снимается дубль (`Take`), потом из него берётся поза на любой момент. Одинаковая сцена с тем же seed даёт
тот же дубль бит в бит на одной машине.

Сантиметры, градусы, ньютоны. Оси — как в rig: x вправо, y вперёд, z вверх, heading 90 смотрит на −x.
"""

from copy import copy
from dataclasses import dataclass, field, replace

import numpy as np

from .. import _native
from .geom import rz, v3
from .rig import JOINTS, ORDER, SIDES, Skel

LINKS = ("pelvis", "spine", "chest", "neck", "head", "shoulder.r", "elbow.r", "wrist.r", "shoulder.l", "elbow.l", "wrist.l",
         "hip.r", "knee.r", "ankle.r", "toe.r", "hip.l", "knee.l", "ankle.l", "toe.l")
_AT = {j: i for i, j in enumerate(LINKS)}


@dataclass(frozen=True)
class Cast:
    """Участник дубля: номер тела в мире и его скелет."""

    id: int
    rig: object


@dataclass
class Stage:
    """Среда и события. seed — характер качки и взмахов: другой seed — другой дубль той же сцены."""

    seed: int = 1
    fps: int = 120
    _world: object = field(default_factory=_native.ReflexWorld, repr=False)
    _events: list = field(default_factory=list, repr=False)
    _cast: list = field(default_factory=list, repr=False)
    _things: list = field(default_factory=list, repr=False)
    _solids: list = field(default_factory=list, repr=False)

    # ---------------- среда
    def floor(self, z=0.0):
        return self.block((0, 0, z - 100), (6000, 6000, 100))

    def block(self, at, half, turn=0.0, pitch=0.0, roll=0.0, grip=False, friction=0.85):
        """Ящик: центр и полуразмеры. grip — за верхние края можно ухватиться."""
        i = self._world.block(list(map(float, at)), list(map(float, half)), [float(turn), float(pitch), float(roll)], bool(grip), float(friction))
        self._solids.append(i)
        return i

    def rail(self, a, b, radius=2.2):
        """Перила, труба, канат: за них тело хватается, когда теряет опору."""
        i = self._world.rail(list(map(float, a)), list(map(float, b)), float(radius))
        self._solids.append(i)
        return i

    def stairs(self, at, steps=10, rise=17.0, run=30.0, width=300.0, heading=0.0):
        """Лестница вниз от точки at (край верхней площадки) по направлению heading."""
        R = rz(heading)
        for k in range(1, steps):
            h = (steps - k) * rise
            c = v3(at) + R @ v3(0, (k - 0.5) * run, -steps * rise + h / 2)
            self.block(c, (width / 2, run / 2, h / 2), turn=heading)
        self.floor(at[2] - steps * rise)

    # ---------------- тела и вещи
    def person(self, rig, at=(0, 0, 0), heading=0.0, mass=None, power=1.0):
        """Поставить фигуру. mass — кг, иначе по росту и телосложению; power — сила мышц."""
        b = rig.build
        m = mass or 24.5 * (b.height / 100) ** 2 * b.girth**2 * (0.97 + 0.2 * b.fat)
        at = (*at, 0.0)[:3]
        shape = [b.height, m, b.heads, b.legs, b.shoulders, b.hips, b.hand, b.foot, b.arms, b.neck, b.girth, power]
        who = Cast(self._world.person(list(map(float, shape)), list(map(float, at)), float(heading), self.seed + 7 * len(self._cast)), rig)
        self._cast.append(who)
        return who

    def ball(self, t, at, velocity, radius=14.0, mass=5.0):
        """Бросить мяч в момент t. Возвращает номер вещи для Take.thing."""
        slot = len(self._things)
        self._things.append(None)

        def go():
            self._things[slot] = self._world.ball(list(map(float, at)), list(map(float, velocity)), float(radius), float(mass))

        self._events.append((float(t), go))
        return slot

    def throw(self, t, who, start, speed=1000.0, radius=14.0, mass=5.0, joint="chest"):
        """Бросить мяч в тело, где бы оно к моменту t ни оказалось. start — откуда, см, относительно таза;
        speed — скорость по горизонтали, см/с."""
        slot = len(self._things)
        self._things.append(None)

        def go():
            links = self._world.state(who.id)[1]
            aim, pelvis = v3(links[_AT[joint]][0]), v3(links[0][0])
            at = pelvis * (1, 1, 0) + v3(start)
            d = aim - at
            fly = float(np.hypot(d[0], d[1])) / speed
            self._things[slot] = self._world.ball(at.tolist(), (d / fly + v3(0, 0, 981 * fly / 2)).tolist(), float(radius), float(mass))

        self._events.append((float(t), go))
        return slot

    # ---------------- события
    def push(self, t, who, force, seconds=0.2, joint="chest"):
        """Давить на звено силой force, Н. За 0,2 с в спину: 50 Н — качнётся, 150 — сделает шаг-другой,
        300 — с трудом устоит, 450 — упадёт."""
        self._events.append((float(t), lambda: self._world.push(who.id, joint, list(map(float, force)), float(seconds))))

    def hit(self, t, who, impulse, joint="spine"):
        """Короткий удар, Н·с: тело вздрогнет, подбитое звено ослабнет, рука схватится за ушиб."""
        self._events.append((float(t), lambda: self._world.hit(who.id, joint, list(map(float, impulse)))))

    def walk(self, t, who, velocity, heading=None):
        """Идти: скорость, см/с, по полу. (0, 0) — остановиться."""
        v = [*map(float, velocity), 0.0][:3]
        if heading is None and np.hypot(v[0], v[1]) > 1:
            heading = float(np.degrees(np.arctan2(-v[0], v[1])))
        self._events.append((float(t), lambda: self._world.will(who.id, walk=v, heading=heading)))

    def will(self, t, who, **kw):
        """Прочие намерения: look=(x, y, z), strength, drunk, health 0…1, rise=False — не вставать,
        task="rest" | "talk" | "read" — чем занят: в разговоре моргают чаще, за чтением реже."""
        self._events.append((float(t), lambda: self._world.will(who.id, **kw)))

    def drive(self, t, solid, velocity=(0, 0, 0), spin=(0, 0, 0)):
        """Двигать опору: скорость, см/с, и вращение, градусы/с, — автобус, лодка, подъёмник."""
        self._events.append((float(t), lambda: self._world.drive(solid, list(map(float, velocity)), list(map(float, spin)))))

    # ---------------- дубль
    def run(self, seconds):
        """Прожить сцену и вернуть дубль. Вызывается один раз: мир живёт только вперёд."""
        n = int(round(seconds * self.fps)) + 1
        queue = sorted(self._events, key=lambda e: e[0])
        people = [([], [], [], []) for _ in self._cast]
        faces = [[] for _ in self._cast]
        things = [[] for _ in self._things]
        for k in range(n):
            t = k / self.fps
            while queue and queue[0][0] <= t + 1e-9:
                queue.pop(0)[1]()
            for who, (P, R, hands, act) in zip(self._cast, people):
                a, links, load, _ = self._world.state(who.id)
                P.append([p for p, _ in links])
                R.append([r for _, r in links])
                hands.append(load)
                act.append(a)
            for who, track in zip(self._cast, faces):
                eye, gaze, lid, fear = self._world.face(who.id)
                track.append((*eye, *gaze, lid, fear))
            for s, track in zip(self._things, things):
                track.append((np.full(3, np.nan), np.eye(3)) if s is None else tuple(map(np.asarray, self._world.state(s)[1][0])))
            self._world.advance(1 / self.fps)
        frames = {w.id: (np.asarray(P), np.asarray(R), np.asarray(h), a) for w, (P, R, h, a) in zip(self._cast, people)}
        return Take(self.fps, n, frames, things, {w.id: w.rig for w in self._cast}, {w.id: np.asarray(f) for w, f in zip(self._cast, faces)})


def _mix_rot(A, B, t):
    """Повороты между соседними отсчётами: 1/120 с — угол мал, хватает смеси с ортогонализацией."""
    U, _, V = np.linalg.svd(A * (1 - t) + B * t)
    return U @ V


@dataclass
class Take:
    """Снятый дубль: поза и вещи в любой момент времени."""

    fps: int
    frames: int
    people: dict
    things: list
    rigs: dict
    faces: dict = field(default_factory=dict)

    @property
    def duration(self):
        return (self.frames - 1) / self.fps

    def _at(self, t):
        x = float(np.clip(t * self.fps, 0, self.frames - 1))
        i = min(int(x), max(self.frames - 2, 0))
        return i, x - i

    def act(self, who, t):
        """Чем тело занято: stand, step, fall, air, down, rise."""
        return self.people[who.id][3][self._at(t)[0]]

    def spans(self, who):
        """Отрезки поведения: [(начало, конец, действие)] — по ним удобно ставить звук и монтаж."""
        out, acts = [], self.people[who.id][3]
        for i, a in enumerate(acts):
            if not out or out[-1][2] != a:
                out.append([i / self.fps, i / self.fps, a])
            out[-1][1] = (i + 1) / self.fps
        return [tuple(x) for x in out]

    def face(self, who, t):
        """Лицо: look — точка в мире, на которую смотрит, blink — веки, fear — насколько страшно, 0…1."""
        i, u = self._at(t)
        F = self.faces[who.id]
        f = F[i] * (1 - u) + F[min(i + 1, self.frames - 1)] * u
        return {"look": tuple(f[:3] + f[3:6] / np.linalg.norm(f[3:6]) * 300.0), "blink": float(f[6]), "fear": float(f[7])}

    def alive(self, fig, who, t):
        """Та же фигура с глазами этого мига: взгляд приколот к миру, веки моргают."""
        if fig.head is None or not hasattr(fig.head, "blink"):
            return fig
        f = self.face(who, t)
        out = copy(fig)
        out.head = replace(fig.head, look=f["look"], blink=f["blink"])
        return out

    def thing(self, slot, t):
        """Вещь: (центр, поворот) или None, пока её не бросили."""
        i, u = self._at(t)
        (a, A), (b, B) = self.things[slot][i], self.things[slot][min(i + 1, self.frames - 1)]
        if np.isnan(a).any():
            return None
        return a * (1 - u) + b * u, _mix_rot(A, B, u)

    def skel(self, who, t):
        """Скелет Curio в момент t — то же, что вернул бы rig.solve(поза)."""
        rig = self.rigs[who.id]
        i, u = self._at(t)
        P, Q, hands, _ = self.people[who.id]
        j = min(i + 1, self.frames - 1)
        root = P[i, 0] * (1 - u) + P[j, 0] * u
        W = {n: _mix_rot(Q[i, k], Q[j, k], u) for n, k in _AT.items()}
        for n in SIDES:
            W[f"clav.{n}"] = W["chest"]
            # Пронация в Curio живёт в предплечье, в физике — в запястье.
            rel = W[f"elbow.{n}"].T @ W[f"wrist.{n}"]
            tw = np.degrees(np.arctan2(rel[1, 0] - rel[0, 1], rel[0, 0] + rel[1, 1]))
            W[f"elbow.{n}"] = W[f"elbow.{n}"] @ rz(tw)
        R, L, p = {}, {}, {}
        for name, par in JOINTS:
            R[name] = W[name]
            L[name] = W[name] if par is None else W[par].T @ W[name]
            # Кости — из рига: сетка тела рассчитана на его длины до последнего миллиметра.
            p[name] = root if par is None else p[par] + R[par] @ rig.offset[name]
        load = np.asarray(hands[i]) if len(hands) else (0, 0)
        for n, f in zip(SIDES, load):
            # Рука упёрлась или держится — плечо не двигаем, иначе ладонь уедет с опоры.
            if f < 20:
                rig._girdle(n, p, R, L)
        return Skel(rig.build, {k: p[k] for k in ORDER}, {k: R[k] for k in ORDER}, {k: L[k] for k in ORDER}, [])
