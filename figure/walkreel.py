"""Показ походки curio.figure.gait: проход по кривой с места до остановки, разворот на месте,
трое с разным характером шага. Проверки Checker идут до рендера.

    python -m curio.figure.walkreel [--out путь.mp4] [--check]
"""

import argparse
import os
from functools import lru_cache

import numpy as np

from ..brush import Leaf
from ..post import finish
from . import gait as G
from . import scene
from .check import Checker
from .demo import LIGHT, W, H, backdrop, cast, ground_shadow
from .geom import orbit

PAUSE = 0.8  # стоят перед стартом и после остановки


@lru_cache(None)
def plan():
    boyan, baba, ded = cast()
    a = G.go(boyan.rig, [(-60, -260), (-110, -110), (40, 20), (20, 170)], t0=PAUSE, face=-35)
    A = a.t_end + PAUSE
    b = G.go(baba.rig, [(-20, 0), (-70, 110), (10, 200)], t0=A + PAUSE, g=G.OLD, start_heading=170, face=-25)
    d = G.go(ded.rig, [(-250, -70), (-40, -100), (170, -60)], t0=A + PAUSE + 1.2, g=G.TIRED, face=-60)
    B = max(b.t_end, d.t_end) + PAUSE
    return a, A, b, d, B


def shot(t):
    boyan, baba, ded = cast()
    a, A, b, d, B = plan()
    if t < A:
        sk = boyan.solve(a.pose(t))
        p = sk.p["pelvis"]
        s = np.clip(t / A, 0, 1)
        cam = orbit((p[0], p[1], 82), 430, 115 - 80 * s, 8, lens=32)
        return [(boyan, sk)], cam
    sb, sd = baba.solve(b.pose(t)), ded.solve(d.pose(t))
    s = np.clip((t - A) / (B - A), 0, 1)
    cam = orbit((-10, 70, 76), 600, 20 - 14 * s, 8, lens=30)
    return [(baba, sb), (ded, sd)], cam


def frame(t):
    actors, cam = shot(t)
    leaf = Leaf(W, H)
    backdrop(leaf, cam)
    ground_shadow(leaf, cam, [sk.p[j] for _, sk in actors for j in ("ankle.r", "ankle.l")])
    surfs = []
    for fig, sk in actors:
        surfs += fig.surfaces(sk)
    scene.draw(leaf, surfs, cam, LIGHT)
    img = leaf.px[:, :, :3][:, :, ::-1].astype(np.float32) / 255.0
    return finish(img, seed=int(t * 24) % 7)


def dur():
    return plan()[4]


def check(fps=24):
    chk = Checker()
    a, A, *_ = plan()
    for i in range(int(dur() * fps)):
        t = i / fps
        if abs(t - A) < 0.5 / fps:
            chk.cut()
        actors, _ = shot(t)
        chk.frame(t, {fig.name: (fig, sk, None) for fig, sk in actors})
    return chk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="render/Походка curio.mp4")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    chk = check()
    print(f"длина {dur():.1f} с;", chk.report() or "проверки: чисто", flush=True)
    if chk.errors():
        raise SystemExit(1)
    if not a.check:
        from ..render import render

        render(frame, a.out, dur=dur(), fps=24)


if __name__ == "__main__":
    main()
