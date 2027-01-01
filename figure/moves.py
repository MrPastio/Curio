"""Готовые действия живых людей: сесть, встать, поднять коробку, пить, мёрзнуть, прыгнуть…

    m = play("sit_down", at=(0, 0), heading=0, t0=2.0)   # одно действие
    pose = m.pose(rig, t)

    s = Scene(rig).stay(1.0).do("wave").do("sit_down").hold(3.0).do("stand_up")   # цепочка
    pose = s.pose(t); s.t_end

Каждое действие начинается там, где закончилось прошлое. На стыке скорость не рвётся: разница поз
гаснет сама за полсекунды (инерциализация), а стоящие стопы остаются на полу. names() — список.
Записи — CMU Graphics Lab Motion Capture Database, см. tools/cmu_moves.py.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geom import v3
from .mocap import Clip, orthonormal
from .stride import _power


@lru_cache(None)
def library():
    d = np.load(Path(__file__).parent / "data" / "moves.npz")
    out = {}
    for nm in [k[:-5] for k in d.files if k.endswith(".root")]:
        ab = d[f"{nm}.R"] / 2e4
        R = orthonormal(np.concatenate([ab, np.cross(ab[..., 0], ab[..., 1])[..., None]], -1))
        foot = d[f"{nm}.foot"] / np.array([1e4, 1e4, 1e4, 50.0, 200.0, 200.0, 50.0])
        out[nm] = Clip(d[f"{nm}.root"] / 1e4, R, foot, d[f"{nm}.down"], 30.0, nm, note=str(d[f"{nm}.note"]))
    return out


def names():
    return {k: c.note.split(" · ")[0] for k, c in library().items()}


def get(name) -> Clip:
    if isinstance(name, Clip):
        return name
    lib = library()
    if name not in lib:
        raise ValueError(f"нет действия {name!r}; есть: {', '.join(lib)}")
    return lib[name]


@dataclass
class Play:
    clip: Clip
    at: tuple = (0.0, 0.0)
    heading: float = 0.0
    t0: float = 0.0
    speed: float = 1.0

    @property
    def t_end(self):
        return self.t0 + self.clip.dur / self.speed

    def pose(self, rig, t):
        return self.clip.pose(rig, (t - self.t0) * self.speed, self.at, self.heading)


def play(name, at=(0.0, 0.0), heading=0.0, t0=0.0, speed=1.0, mirror=False):
    c = get(name)
    return Play((c.mirror() if mirror else c).home(), at, heading, t0, speed)


# ------------------------------------------------------------------ цепочка действий
class Scene:
    """Цепочка действий одной фигуры: каждое начинается там, где закончилось прошлое.

        s = Scene(rig, at=(0, 0)).walk((0, 0), (0, 250)).do("sit_down").hold(2).do("stand_up")
        m = s.motion()                       # с массой, волокнами и равновесием
        pose = m.pose(t);  s.t_end

    walk — проход по точкам (первая точка — где стоит сейчас), do — клип из библиотеки или своя
    запись, hold — замереть в конце прошлого действия, play — любая своя функция t → Pose длиной dur.
    Стык: разница между концом прошлого и началом следующего гаснет за blend секунд."""

    def __init__(self, rig, at=(0.0, 0.0), heading=0.0, t0=0.0):
        self.rig, self.parts, self.t_end = rig, [], float(t0)
        self.at, self.heading = np.array(at, float), float(heading)
        self.t0 = float(t0)

    def _put(self, fn, dur, blend, free=False):
        self.parts.append((self.t_end, fn, blend, free))
        self.t_end += dur
        end = fn(self.t_end)
        self._stand(end)
        return self

    def _stand(self, pose):
        """Где фигура стоит и куда смотрит в конце действия."""
        sk = self.rig.solve(pose)
        f = sk.R["pelvis"] @ (0, 1.0, 0)
        self.heading = float(np.degrees(np.arctan2(-f[0], f[1])))
        self.at = sk.p["pelvis"][:2].copy()

    def do(self, name, speed=1.0, blend=0.45, mirror=False, seat=None):
        """Клип по имени. seat — высота сиденья (см): пока человек на нём, опора не только на стопах."""
        p = play(name, tuple(self.at), self.heading, self.t_end, speed, mirror)
        sits = seat is not None or getattr(p.clip, "name", "") in ("sit_down", "stand_up", "push")
        return self._put(lambda t: p.pose(self.rig, t), p.clip.dur / speed, blend, sits)

    def walk(self, *path, g=None, face=None, blend=0.45):
        from .gait import Gait, go

        pts = [tuple(self.at), *path] if len(path) < 2 or np.linalg.norm(np.subtract(path[0], self.at)) > 1 else list(path)
        w = go(self.rig, pts, t0=self.t_end, g=g or Gait(), start_heading=self.heading, face=face)
        return self._put(w.pose, w.t_end - self.t_end, blend)

    def hold(self, dur):
        fn, t = self.parts[-1][1], self.t_end
        return self._put(lambda _: fn(t), dur, 0.0, self.parts[-1][3])

    def play(self, fn, dur, blend=0.45, free=False):
        t0 = self.t_end
        return self._put(lambda t: fn(t - t0), dur, blend, free)

    def _raw(self, t):
        i = max(k for k, p in enumerate(self.parts) if p[0] <= max(t, self.t0) + 1e-9)
        t0, fn, blend, _ = self.parts[i]
        pose = fn(t)
        if i and blend > 0 and t < t0 + blend:
            a = self.parts[i - 1][1](t0)
            b = fn(t0)
            return _settle(self.rig, pose, a, b, (t - t0) / blend)
        return pose

    def pose(self, t):
        return self._raw(t)

    def motion(self, **kw):
        """Та же цепочка, но с массой: перенос веса, инерция, волокна (dynamics.Motion)."""
        from .dynamics import Motion

        kw.setdefault("free", lambda t: self._free(t))
        return Motion(self.rig, self.pose, self.t0, self.t_end, **kw)

    def _free(self, t):
        return self.parts[max(k for k, p in enumerate(self.parts) if p[0] <= max(t, self.t0) + 1e-9)][3]


def _settle(rig, pose, a, b, u):
    """pose + угасающая разница a − b: в начале стыка это ровно a, в конце — чистый pose."""
    from .mocap import knee_pole
    from .rig import Plant, angles_of

    k = 1 - u * u * u * (10 - 15 * u + 6 * u * u)
    out = pose.copy()
    sa, sb, sp = rig.solve(a), rig.solve(b), rig.solve(pose)
    out.root = tuple(sp.p["pelvis"] + (sa.p["pelvis"] - sb.p["pelvis"]) * k)
    out.heading, out.girdle, out.look, out.angles = 0.0, False, None, {}
    for j in sp.L:
        La, Lb, Lp = ((s.R["pelvis"] if j == "pelvis" else s.L[j]) for s in (sa, sb, sp))
        D = _power((La @ Lb.T)[None], k)[0]
        q = angles_of(j, D @ Lp)
        q.pop("off", None)
        if j.startswith("wrist"):
            q.pop("twist", None)
        out.angles[j] = q
    # Стоящая стопа к новому месту не едет, а делает маленький шаг.
    for n in set(a.plant) & set(b.plant) & set(pose.plant):
        pa, pb, p = a.plant[n], b.plant[n], pose.plant[n]
        d = v3(pa.at) - v3(pb.at)
        turn = (pa.heading - pb.heading + 180) % 360 - 180
        far = float(np.linalg.norm(d[:2])) + 0.2 * abs(turn)
        first = n == "r"
        s = np.clip((u - (0.0 if first else 0.48)) / 0.5, 0, 1)
        e = s * s * s * (10 - 15 * s + 6 * s * s) if far > 1.0 else 0.0
        kk = 1 - e
        lift = min(far * 0.25, 5.0) * np.sin(np.pi * s) if far > 1.0 else 0.0
        at = v3(p.at) + d * (1, 1, 0) * kk + (0, 0, lift + d[2] * k)
        side = [q.R[f"hip.{n}"] @ (1.0, 0, 0) for q in (sa, sb, sp)]
        lat = side[2] + (side[0] - side[1]) * k
        pole = knee_pole(out.root + sp.R["pelvis"] @ rig.offset[f"hip.{n}"], at + (0, 0, rig.rest["ankle.r"][2]), lat)
        out.plant[n] = Plant(tuple(at), p.heading + turn * kk, p.pitch + (pa.pitch - pb.pitch) * k, p.heel, pole)
    return out
