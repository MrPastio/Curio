"""Показ живого тела: толчок, мяч и падение — один дубль без единой ключевой позы.

    python -m curio.figure.reflexreel [--out путь.mp4] [--check] [--still t кадр.png]
"""

import argparse
from functools import lru_cache

import numpy as np

from ..brush import Leaf
from ..post import finish
from . import scene
from .bodyreel import H, LENS, LIGHT, W, backdrop, cast, ease, shadows
from .geom import orbit, v3
from .props import Ball
from .reflex import Stage

BALL_R = 14.0
SECONDS = 12.5


@lru_cache(None)
def take():
    """Дубль считается заново в каждом процессе рендера: сцена и seed те же — движение то же."""
    man = cast()[0]
    s = Stage(seed=5)
    s.floor()
    hero = s.person(man.rig)
    # Мяч в грудь: увидел, закрылся, отступил. Мяч в спину: не увидел, побежал за собой. Тяжёлый в бок: упал и встал.
    ball = [s.throw(1.2, hero, (20, 430, 120), 820, BALL_R, 3.0), s.throw(3.8, hero, (-40, -520, 120), 900, BALL_R, 3.0),
            s.throw(6.0, hero, (520, 60, 110), 1350, BALL_R, 11.0)]
    return s.run(SECONDS), hero, ball


@lru_cache(None)
def _aims():
    """Камера ведёт таз с опозданием в полсекунды в обе стороны: рывки тела остаются телу."""
    tk, hero, _ = take()
    P = np.array([tk.skel(hero, t).p["pelvis"][:2] for t in np.arange(0, SECONDS, 1 / 24)])
    k = np.hanning(25)
    pad = np.pad(P, ((12, 12), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k / k.sum(), "valid") for i in range(2)], 1)


def shot(t):
    tk, hero, balls = take()
    at = _aims()[min(int(t * 24), len(_aims()) - 1)]
    turn = 52 - 74 * ease(t / SECONDS)
    cam = orbit((float(at[0]), float(at[1]), 82), 640, turn, 7, lens=LENS, size=(W, H))
    things = [(f"ball{i}", *got) for i, slot in enumerate(balls) if (got := tk.thing(slot, t)) is not None]
    return tk.alive(cast()[0], hero, t), tk.skel(hero, t), things, cam


def frame(t):
    fig, sk, things, cam = shot(t)
    leaf = Leaf(W, H)
    backdrop(leaf, cam)
    shadows(leaf, cam, sk)
    surfs = fig.surfaces(sk, {})
    for name, c, R in things:
        if cam.cam(v3(c)[None])[0, 2] < 120 or np.hypot(*(c[:2] - sk.p["pelvis"][:2])) > 420:
            continue
        x, y = cam.xy(v3(c[0], c[1], 0.1)[None])[0]
        k = float(cam.scale_at(v3(c[0], c[1], 0.1)))
        fade = 1 / (1 + max(c[2] - BALL_R, 0) / 30)
        leaf.glow(x, y, BALL_R * 1.5 * k, BALL_R * 0.45 * k, "3a2a2a", 0.5 * fade)
        surfs += Ball(name, at=tuple(c), R=R, r=BALL_R).surfaces()
    scene.draw(leaf, surfs, cam, LIGHT)
    return finish(leaf.px[:, :, :3][:, :, ::-1].astype(np.float32) / 255.0, seed=int(t * 24) % 7)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="render/Рефлексы curio.mp4")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--still", nargs=2, metavar=("T", "PNG"))
    a = ap.parse_args(argv)
    if a.still:
        from ..render import still

        still(frame, float(a.still[0]), a.still[1], res=1.0)
        return
    tk, hero, _ = take()
    names = {"stand": "стоит", "step": "шагает", "fall": "падает", "air": "летит", "down": "лежит", "rise": "встаёт"}
    long = [x for x in tk.spans(hero) if x[1] - x[0] > 0.3]
    print(f"длина {SECONDS:.1f} с;", ", ".join(f"{a:.1f} {names[n]}" for a, _, n in long), flush=True)
    if not a.check:
        from ..render import render

        render(frame, a.out, dur=SECONDS, fps=24, workers=a.workers)


if __name__ == "__main__":
    main()
