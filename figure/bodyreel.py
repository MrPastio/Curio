"""Показ тела: анатомия в движении, перенос веса, наклоны и присед, проход и прыжок.

    python -m curio.figure.bodyreel [--out путь.mp4] [--check] [--still t кадр.png]
"""

import argparse
from functools import lru_cache

import numpy as np

from ..brush import Leaf, grad
from ..post import finish
from . import body as B
from . import fitted as FT
from . import gait as G
from . import hand as HN
from . import head as HD
from . import look, scene
from . import physics as PH
from . import rig as RG
from .check import Checker
from .geom import orbit, v3

W, H = 1080, 1350  # фигура в рост: вертикальный кадр отдаёт ей почти всю высоту
LENS = 100
LIGHT = look.Light(key=(-0.55, 0.62, 0.62), key_col="fff0d8", rim=(0.75, -0.6, 0.3), rim_col="c9d8ff")


@lru_cache(None)
def cast():
    S = look.SKIN_WARM
    man = B.Figure(RG.Build(muscle=1.5, fat=0.05, name="man"), S, "man", head=HD.HeadStyle(S, look.HAIR_DARK, "short"),
                   garments=[FT.Fitted("shorts", FT.INK_BLUE, kind="shorts", trim="e9e2d2")])
    woman = B.Figure(RG.WOMAN, S, "woman", head=HD.HeadStyle(S, look.HAIR_BROWN, "bun", smile=0.25),
                     garments=[FT.Fitted("legs", FT.GRAPHITE, kind="leggings", length=1.55), FT.Fitted("top", FT.BRICK, kind="tank")])
    teen = B.Figure(RG.TEEN, S, "teen", head=HD.HeadStyle(S, look.HAIR_DARK, "short", seed=11),
                    garments=[FT.Fitted("shorts", FT.GRAPHITE, kind="shorts"), FT.Fitted("tee", FT.MOSS, kind="tee")])
    return man, woman, teen


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * x * (x * (6 * x - 15) + 10)


def seg(t, a, b):
    return ease((t - a) / (b - a))


# ------------------------------------------------------------------ планы
def _weight(rig, t):
    """Перенос веса с правой ноги на левую: таз, поясница и плечи перекатываются вместе."""
    base = RG.stand(rig, stance=5)
    side = 1 - 2 * seg(t, 1.5, 2.8)
    pose = PH.lean_on(rig, base, "r" if side >= 0 else "l", abs(side))
    return PH.balance(rig, pose.copy(plant=dict(base.plant)), 0.5 + 0.3 * side)  # стопы не переступают


def flex(t):
    """0–5,5 с: оборот вокруг фигуры; руки поднимаются, бицепс и дельта работают."""
    man = cast()[0]
    rig = man.rig

    def key(t):
        p = _weight(rig, t)
        up, curl = seg(t, 2.9, 3.8), seg(t, 3.4, 4.3)
        for n in RG.SIDES:
            p.set(f"shoulder.{n}", out=6 + 84 * up, forward=2 + 6 * up, twist=-62 * up)
            p.set(f"elbow.{n}", bend=12 + 108 * curl, twist=18 + 52 * curl)
            p.set(f"wrist.{n}", flex=6 + 18 * curl)
        p.set("chest", bend=p.angles.get("chest", {}).get("bend", 2) - 6 * up)
        return p

    pose = _follow("flex", rig, key)(t)
    g = HN.mix_grip(HN.relaxed(), HN.fist(), seg(t, 3.2, 4.0))
    cam = orbit((0, 0, 96), 540, 215 - 197 * ease(t / 4.4), 5, lens=LENS, size=(W, H))  # со спины к лицу
    return [(man, man.solve(pose), {"r": g, "l": g})], cam


def bend(t):
    """5,5–11 с: потянуться вверх, наклон вбок, присед с прямой спиной."""
    woman = cast()[1]
    rig = woman.rig
    s = t - 5.5

    def key(s):
        up = seg(s, 0.3, 1.2) * (1 - seg(s, 2.7, 3.4))
        side = np.sin(np.pi * np.clip((s - 1.1) / 1.7, 0, 1)) ** 2
        down = seg(s, 3.2, 4.2) * (1 - seg(s, 4.6, 5.4))
        p = RG.stand(rig, stance=10 + 0 * down, soft=0.4)
        for n, q in RG.SIDES.items():
            p.set(f"shoulder.{n}", out=6 + 160 * up, forward=2 + 76 * down)
            p.set(f"elbow.{n}", bend=12 + 6 * up + 14 * down)
        p.set("pelvis", side=5 * side, bend=26 * down)
        p.set("spine", side=20 * side, bend=6 * down)
        p.set("chest", side=16 * side, bend=2 + 4 * down)
        p.set("neck", side=10 * side, bend=6 - 24 * down)
        r = p.root
        p.root = (r[0] - 4 * side, r[1], r[2] - 0.225 * rig.build.height * down)
        for n in RG.SIDES:
            pl = p.plant[n]
            p.plant[n] = RG.Plant(pl.at, pl.heading - RG.SIDES[n] * 12, pl.pitch, pl.heel)
        return PH.balance(rig, p, 0.5, steps=3)

    pose = _follow("bend", rig, key)(s)
    cam = orbit((0, 0, 104), 560, 42 - 30 * ease(s / 5.5), 5, lens=LENS, size=(W, H))
    return [(woman, woman.solve(pose), {})], cam


@lru_cache(None)
def _course():
    """Проход с места, остановка, прыжок вперёд и спокойная стойка."""
    teen = cast()[2]
    w = G.go(teen.rig, [(0, -330), (0, -60)], t0=0.3, g=G.Gait(cadence=1.85))
    stop = w.t_end + 0.15
    j = PH.leap(teen.rig, (0, -60), (0, 60), 34, t0=stop, heading=0, feet=w.pose(stop).plant)
    return w, stop, j


def stride(t):
    """11 с и дальше: походка и прыжок."""
    teen = cast()[2]
    w, stop, j = _course()
    s = t - 11.0

    def key(s):
        if s < stop:
            return w.pose(s)
        if s < stop + 0.25:  # из стойки походки — в стойку прыжка
            return RG.mix_pose(w.pose(stop), j.pose(s), ease((s - stop) / 0.25))
        return j.pose(s)

    pose = _follow("stride", teen.rig, key)(s)
    sk = teen.solve(pose)
    # Камера ведёт фигуру мягко: средняя точка пути за полсекунды вокруг кадра, без рывков за тазом.
    at = np.mean([key(max(0.0, s + d)).root[1] for d in np.linspace(-0.5, 0.5, 11)])
    cam = orbit((0, float(at), 100), 560, 84 - 34 * ease(s / j.t_end), 5, lens=LENS, size=(W, H))
    return [(teen, sk, {})], cam


@lru_cache(None)
def _motions():
    return {}


def _follow(name, rig, key):
    """Инерция одна на план: узлы истории делят соседние кадры."""
    made = _motions()
    if name not in made:
        made[name] = PH.Follow(rig, key)
    return made[name]


def dur():
    return 11.0 + _course()[2].t_end


SHOTS = ((0.0, flex), (5.5, bend), (11.0, stride))


def shot(t):
    return [fn for a, fn in SHOTS if t >= a - 1e-9][-1](t)


# ------------------------------------------------------------------ кадр
def backdrop(leaf, cam):
    leaf.shape(f"M0 0 H{W} V{H} H0Z", grad(0, 0, 0, H, "dcd6cb", "cfc7ba"))
    fwd = v3(cam.forward[0], cam.forward[1], 0)
    hz = cam.xy((v3(cam.pos) + fwd / np.linalg.norm(fwd) * 1e5)[None])[0][1]
    hz = float(np.clip(hz + 40, 0, H))
    leaf.shape(f"M0 {hz} H{W} V{H} H0Z", grad(0, hz, 0, H, "cfc7ba00", "b3a897"))


def shadows(leaf, cam, sk):
    """Тень на полу: под каждой стопой плотная, под телом широкая; в прыжке светлеет и расходится."""
    c = PH.center_of_mass(sk)
    high = max(0.0, min(sk.p["ankle.r"][2], sk.p["ankle.l"][2]) - 0.045 * sk.build.height)
    fade = 1 / (1 + high / 14)

    def blob(x, y, r, a):
        q = v3(x, y, 0.1)
        if cam.cam(q[None])[0, 2] < 5:
            return
        u, w = cam.xy(q[None])[0]
        k = float(cam.scale_at(q))
        flat = abs(float(cam.forward[2])) + 0.10
        leaf.glow(u, w, r * k, r * k * flat * 1.4, "3a2a2a", a)

    blob(c[0] + 6, c[1] - 6, 58 + high * 0.6, 0.34 * fade)
    for n in RG.SIDES:
        P = sk.p[f"ankle.{n}"]
        d = sk.R[f"ankle.{n}"] @ v3(0, 1, 0)
        lift = max(0.0, P[2] - 0.045 * sk.build.height)
        for k in (0.0, 9.0):
            blob(P[0] + d[0] * k, P[1] + d[1] * k, 12 + lift * 0.4, 0.5 / (1 + lift / 5))


def frame(t):
    actors, cam = shot(t)
    leaf = Leaf(W, H)
    backdrop(leaf, cam)
    surfs = []
    for fig, sk, grips in actors:
        shadows(leaf, cam, sk)
        surfs += fig.surfaces(sk, grips)
    scene.draw(leaf, surfs, cam, LIGHT)
    img = leaf.px[:, :, :3][:, :, ::-1].astype(np.float32) / 255.0
    return finish(img, seed=int(t * 24) % 7)


def check(fps=24):
    chk = Checker(fps=fps)
    prev = None
    for i in range(int(dur() * fps)):
        t = i / fps
        fn = [fn for a, fn in SHOTS if t >= a - 1e-9][-1]
        if fn is not prev:
            chk.cut()
        prev = fn
        actors, _ = shot(t)
        chk.frame(t, {fig.name: (fig, sk, None) for fig, sk, _ in actors})
    return chk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="render/Тело curio.mp4")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--still", nargs=2, metavar=("T", "PNG"))
    a = ap.parse_args(argv)
    if a.still:
        from ..render import still

        still(frame, float(a.still[0]), a.still[1], res=1.0)
        return
    chk = check()
    print(f"длина {dur():.1f} с;", chk.report() or "проверки: чисто", flush=True)
    if chk.errors():
        raise SystemExit(1)
    if not a.check:
        from ..render import render

        render(frame, a.out, dur=dur(), fps=24, workers=a.workers)


if __name__ == "__main__":
    main()
