"""Тестовый ролик системы фигур (30 с): кисть крупно, передача свёртка из рук в руки настоящим
хватом, посадка на скамью со складками, бабушка прикрывает рот ладонью, разворот трёх одетых
фигур и проходка. Каждый кадр проходит автопроверки (check.py); отчёт печатается в конце.

    python -m curio.figure.demo                     # ролик
    python -m curio.figure.demo --still 7.5 a.png   # один кадр
    python -m curio.figure.demo --check             # все позы без рендера
"""

import argparse
import os
import sys
from dataclasses import replace
from functools import lru_cache

import numpy as np

from ..brush import Leaf, grad
from ..post import finish
from . import body as B
from . import cloth as C
from . import fabric as FB
from . import hand as HN
from . import head as HD
from . import look, scene
from . import props as P
from . import rig as RG
from .check import Checker
from .geom import orbit, rz, unit, v3

W, H = 1920, 1080
DUR = 30.0
LIGHT = look.Light(key=(-0.55, 0.6, 0.6), key_col="ffd9a8", rim=(0.75, -0.6, 0.3), rim_col="a9c8ff")


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def lerp(a, b, s):
    return np.asarray(a, float) * (1 - s) + np.asarray(b, float) * s


def lerp_R(A, B_, s):
    """Вращение по кратчайшей дуге без ускорения в середине разворота кисти."""
    from .geom import rot

    rel = A.T @ B_
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    angle = np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))
    if angle < 1e-7:
        return A
    if np.linalg.norm(axis) < 1e-7:
        axis = np.linalg.eigh((rel + rel.T) / 2)[1][:, -1]
    return A @ rot(axis, angle * s)


# ------------------------------------------------------------------ актёры
@lru_cache(None)
def cast():
    teen = B.Figure(RG.TEEN, look.SKIN_WARM, "teen", head=HD.HeadStyle(look.SKIN_WARM, look.HAIR_DARK, "short"),
                     garments=[C.Top("jacket", C.OCHRE, hem="hip", puff=2.0, quilt=8, collar="stand", zip=True, ease=2.0, sleeve_ease=0.85, rib=True),
                               C.Pants("pants", C.DENIM), C.Shoes("shoes", C.DARK_CLOTH, kind="sneaker")])
    baba = B.Figure(RG.OLD_WOMAN, look.SKIN_OLD, "baba", head=HD.HeadStyle(look.SKIN_OLD, look.HAIR_GREY, "bun", age=0.9),
                    garments=[C.Top("sweater", C.KNIT_GREEN, hem="hip", rib=True, collar="stand", belly=0.06),
                              C.Skirt("skirt", C.SKIRT_PLUM, length=0.8), C.Apron("apron", C.APRON, trim="c2414a"),
                              C.Kerchief("kerchief", C.SCARF_RED), C.Shoes("valenki", C.FELT, kind="valenki")])
    ded = B.Figure(RG.OLD_MAN, look.SKIN_OLD, "ded", head=HD.HeadStyle(look.SKIN_OLD, look.HAIR_GREY, "short", age=0.8),
                   garments=[C.Top("coat", C.SHEEPSKIN, hem="knee", collar="fur", collar_mat=C.FLEECE, zip=True,
                                   ease=2.5, sleeve_ease=2.0),
                             C.Belt("belt", C.WOOL_RED), C.Hat("kalpak", C.FELT, kind="kalpak"),
                             C.Pants("pants", C.DARK_CLOTH), C.Shoes("boots", C.DARK_CLOTH, kind="tall")])
    return teen, baba, ded


# ------------------------------------------------------------------ фон
def backdrop(leaf, cam, warm=1.0):
    fwd = cam.forward.copy()
    fwd[2] = 0
    fwd = unit(fwd, fallback=v3(0, 1, 0))
    hz = cam.xy((v3(cam.pos) + fwd * 1e5)[None])[0][1]
    hz = float(np.clip(hz, -200, H + 200))
    leaf.shape(f"M0 0 H{W} V{H} H0Z", grad(0, 0, 0, H, "2a1b2a", "3a2733"))
    leaf.shape(f"M0 {hz} H{W} V{H} H0Z", grad(0, hz, 0, H, "4a3236", "2a1c22"))
    leaf.glow(W * 0.22, hz - 260, 900, 520, "ffcf8a", 0.16 * warm)  # тёплый свет лампы
    # доски пола — линии вглубь
    for x in np.linspace(-400, 400, 17):
        P3 = np.array([[x, -400, 0], [x, 400, 0]], float)
        d = cam.cam(P3)[:, 2]
        if (d > 5).all():
            uv = cam.xy(P3)
            leaf.line(f"M{uv[0][0]:.1f} {uv[0][1]:.1f} L{uv[1][0]:.1f} {uv[1][1]:.1f}", "1d1318", 1.2, 0.35)


def ground_shadow(leaf, cam, pts, r=9.0):
    for q in pts:
        q = v3(q[0], q[1], 0.2)
        if cam.cam(q[None])[0, 2] < 5:
            continue
        u, v = cam.xy(q[None])[0]
        k = float(cam.scale_at(q))
        leaf.glow(u, v, r * k * 1.4, r * k * 0.5, "0e070c", 0.55)


# ------------------------------------------------------------------ хват
def hold(fig, n, contact, normal, finger_dir, sdf, base=None):
    """Кисть ладонью на поверхность: (Reach, Grip) — запястье в точку, пальцы сжаты до касания."""
    hd = fig.hands[n]
    wrist, Rw = hd.palm_on(contact, normal, finger_dir)
    g = hd.grasp(base or HN.flat(), wrist, Rw, sdf, step=4.0, squeeze=0.9)
    return RG.Reach(tuple(wrist), Rw, follow=1), g, wrist, Rw


def rest_wrist(fig, pose, n):
    sk = fig.solve(pose)
    return sk.p[f"wrist.{n}"], sk.R[f"wrist.{n}"]


# ------------------------------------------------------------------ планы
def shot_hand(t):
    """0–5 с: кисть парня крупно — разворот ладонь/тыл, кулак, указательный, веер."""
    teen = cast()[0]
    pose = RG.stand(teen.rig, heading=0)
    sk0 = teen.solve(pose)
    c = sk0.p["chest"] + v3(10, 34, -4)
    # Кисть как для рукопожатия (пальцы вперёд, большой вверх), поворот вокруг предплечья:
    # ладонь вверх ↔ ладонью вниз — супинация и пронация в пределах сустава.
    fd = unit(v3(-0.25, 1, 0.12))
    phi = np.radians(-65 + 130 * seg(t, 0.3, 4.6))
    from .geom import rot
    normal = rot(fd, phi) @ unit(v3(1, 0.25, 0))
    wrist, Rw = teen.hands["r"].palm_on(c, normal, fd)
    pose.reach["r"] = RG.Reach(tuple(wrist), Rw)
    pose.look = tuple(c)
    # Мизинец начинает сжатие первым, большой ложится поверх согнутых пальцев последним.
    k = seg(t, 0.4, 1.35)
    g = HN.mix_grip(HN.relaxed(), HN.curl(k), seg(t, 0.4, 0.8))
    g.thumb = HN.mix_grip(HN.relaxed(), HN.fist(), seg(t, 0.95, 1.48)).thumb
    g = HN.mix_grip(g, HN.point(), seg(t, 1.68, 2.2))
    g = HN.mix_grip(g, HN.pinch(), seg(t, 2.38, 2.98))
    g = HN.mix_grip(g, HN.fan(), seg(t, 3.46, 4.18))
    g = HN.mix_grip(g, HN.cup(), seg(t, 4.33, 4.92))
    sk = teen.solve(pose)
    cam = orbit(tuple(c + v3(-1, 0, 1)), 58, 46 + 18 * seg(t, 2, 4.5), 22 - 36 * seg(t, 2.25, 4.5), lens=50)
    return [(teen, sk, {"r": g})], [], cam, {}


BUNDLE = P.Bundle("bundle", R=rz(90))
BENCH = P.Bench("bench", at=(0, -26, 0))


def shot_handover(t):
    """5–11 с: бабушка передаёт свёрток парню; он берёт снизу и прижимает к груди."""
    teen, baba, _ = cast()
    pb = RG.stand(baba.rig, at=(-40, 0), heading=-90)
    py = RG.stand(teen.rig, at=(31, 0), heading=90)
    start, mid, end = v3(-16, 0, 98), v3(-3, 0, 109), v3(6, 0, 108)
    take = seg(t, 6.25, 7.94) * (1 - seg(t, 8.7, 10.55))
    py.set("chest", bend=2 + 11 * take)
    py.set("spine", bend=6 * take)
    pb.set("chest", bend=2 + 7 * seg(t, 5.3, 7.6) * (1 - seg(t, 8.65, 9.95)))
    if t < 8.6:
        bc = lerp(start, mid, seg(t, 5.3, 7.6))
    else:
        bc = lerp(mid, end, seg(t, 8.6, 10.6))
    BUNDLE.at = tuple(bc)
    BUNDLE.R = rz(90) @ np.eye(3)
    sdf = BUNDLE.sdf
    grips_b, grips_y, holds = {}, {}, {}
    # Бабушка: ладони на боках свёртка до 8,7 с, потом руки опускаются.
    rel_b = seg(t, 8.6, 9.6)
    for n, s in (("r", -1), ("l", 1)):
        pt, nr = BUNDLE.side(s)
        reach, g, w, Rw = hold(baba, n, pt, nr, v3(1, 0, 0.045), sdf)
        if rel_b > 0:
            w0, R0 = rest_wrist(baba, pb, n)
            arc = v3(0, s * 5, 2) * np.sin(np.pi * rel_b)
            reach = RG.Reach(tuple(lerp(w, w0, rel_b) + arc), lerp_R(Rw, R0, rel_b), follow=1 - rel_b)
            g = HN.mix_grip(g, HN.relaxed(), rel_b)
        else:
            holds[f"baba.{n}"] = BUNDLE
        pb.reach[n] = reach
        grips_b[n] = g
    # Парень: руки поднимаются под свёрток к 8 с, держат снизу дальше.
    up = seg(t, 6.4, 8.0)
    hug = seg(t, 8.8, 10.4)  # после передачи ладони переходят с низа на бока — прижимает к себе
    for n, s in (("r", 1), ("l", -1)):
        # Ладонь скользит по эллипсу свёртка. Прямая между точками прошла бы сквозь ткань.
        a = np.radians(33 + 48 * hug)
        x, _, z = BUNDLE.size
        pt = bc + v3(0, s * x * np.sin(a), -z * np.cos(a))
        nr = unit(v3(0, s * np.sin(a) / x, -np.cos(a) / z))
        fd = v3(-1, -0.34 * s * (1 - hug), -0.16 * hug)
        reach, g, w, Rw = hold(teen, n, pt, nr, fd, sdf)
        if up < 1:
            w0, R0 = rest_wrist(teen, py, n)
            arc = v3(-6, s * 2, 1) * np.sin(np.pi * up)
            reach = RG.Reach(tuple(lerp(w0, w, up) + arc), lerp_R(R0, Rw, up), follow=up)
            g = HN.mix_grip(HN.relaxed(), g, up)
        if up >= 1 and t >= 8.6:
            holds[f"teen.{n}"] = BUNDLE
        py.reach[n] = reach
        grips_y[n] = g
    pb.look = tuple(lerp(bc + v3(0, 0, 6), v3(44, 0, 150), seg(t, 8.62, 9.38)))
    py.look = tuple(lerp(bc + v3(0, 0, 6), v3(-46, 0, 140), seg(t, 9.32, 10.18)))
    skb, sky = baba.solve(pb), teen.solve(py)
    cam = orbit((0, 0, 113), 305 - 52 * seg(t, 5.25, 8.36) + 36 * hug, 19 + 10 * seg(t, 5, 11), 9, lens=40)
    return [(baba, skb, grips_b), (teen, sky, grips_y)], [BUNDLE], cam, holds


def shot_sit(t):
    """11–17 с: парень садится на скамью со свёртком; на коленях и животе собираются складки."""
    teen = cast()[0]
    seat = BENCH.seat_z()
    ps = RG.sit(teen.rig, seat, at=(0, -22), heading=0, knee_gap=10)
    pst = RG.stand(teen.rig, at=(0, ps.plant["r"].at[1] - 4), heading=0, soft=0.8)
    pst.plant = dict(ps.plant)
    s = seg(t, 11.8, 14.6)
    pose = RG.mix_pose(pst, ps, s)
    lean = np.sin(np.pi * s)
    pose.set("chest", bend=pose.angles.get("chest", {}).get("bend", 0) + 14 * lean)
    pose.set("spine", bend=pose.angles.get("spine", {}).get("bend", 0) + 10 * lean)
    sk0 = teen.solve(pose)
    chest_pt = sk0.p["chest"] + sk0.R["chest"] @ v3(0, 26, -14)
    thigh = lerp(sk0.p["hip.r"] + sk0.p["hip.l"], sk0.p["knee.r"] + sk0.p["knee.l"], 0.68) * 0.5
    lap = thigh + v3(0, 0, 18)
    bc = lerp(chest_pt, lap, seg(t, 12.6, 15.0))
    BUNDLE.at = tuple(bc)
    BUNDLE.R = np.eye(3)
    grips, holds = {}, {}
    for n, s_ in (("r", 1), ("l", -1)):
        pt, nr = BUNDLE.side(s_)
        reach, g, _, _ = hold(teen, n, pt, nr, v3(0, 1, -0.24 - 0.28 * lean), BUNDLE.sdf)
        pose.reach[n] = reach
        grips[n] = g
        holds[f"teen.{n}"] = BUNDLE
    pose.look = tuple(lerp(bc + v3(0, 15, 5), v3(0, 115, 120), seg(t, 15.2, 16.3)))
    sk = teen.solve(pose)
    cam = orbit((0, 0, 113 - 27 * s), 267, 32 - 6 * seg(t, 11, 17), 6, lens=42)
    return [(teen, sk, grips)], [BENCH, BUNDLE], cam, holds


def shot_gasp(t):
    """17–21 с: бабушка прикрывает рот ладонью — радость сквозь слёзы, потом опускает руку."""
    baba = cast()[1]
    pose = RG.stand(baba.rig, heading=0)
    cam = orbit((0, 0, 128), 150, 14, 3, lens=50)
    pose.look = tuple(v3(cam.pos))
    sk0 = baba.solve(pose)
    hh = sk0.build.head_h
    Rh, p0 = sk0.R["head"], sk0.p["head"]
    mouth = p0 + Rh @ (v3(-0.045, 0.54, -0.20) * hh)
    up = seg(t, 17.4, 18.7) * (1 - seg(t, 19.9, 20.9))
    wrist, Rw = baba.hands["r"].palm_on(mouth, Rh @ unit(v3(0.1, 1, -0.1)), Rh @ unit(v3(-1, 0.15, 1)),
                                        contact=(-1.55, 0.6, -8.45))
    w0, R0 = rest_wrist(baba, pose, "r")
    # Локоть всё время вниз и наружу: без явного полюса IK на полпути перебрасывает его вверх.
    pole = tuple(sk0.p["shoulder.r"] + lerp(v3(6, -30, -18), v3(51, 6, -45), up))
    arc = v3(3, 16, 0) * np.sin(np.pi * up)
    turn = up + 0.14 * np.sin(np.pi * up)
    pose.reach["r"] = RG.Reach(tuple(lerp(w0, wrist, up) + arc), lerp_R(R0, Rw, turn), pole, follow=0.22 * up)
    g = HN.mix_grip(HN.relaxed(), HN.curl(0.12, spread=0.35, thumb=(20, 8, 40, 4, 6)), up)
    # Мимика относится к кадру. Общий cast кэшируется у каждого процесса рендера.
    st = replace(baba.head, smile=0.6 * seg(t, 18.0, 19.0), blink=max(0.0, 1 - abs(t - 19.4) / 0.08))
    baba = replace(baba, head=st)
    sk = baba.solve(pose)
    return [(baba, sk, {"r": g})], [], cam, {}


def shot_turn(t):
    """21–26 с: разворот трёх одетых фигур на месте — лист модели в движении."""
    teen, baba, ded = cast()
    baba = replace(baba, head=replace(baba.head, smile=0.6))
    a = 360 * seg(t, 21.3, 25.7)
    out = []
    for fig, x in ((baba, -70), (teen, 0), (ded, 72)):
        pose = RG.stand(fig.rig, at=(x, 0), heading=a)
        out.append((fig, fig.solve(pose), {}))
    cam = orbit((0, 0, 92), 430, 0, 5, lens=38)
    return out, [], cam, {}


def shot_walk(t):
    """26–30 с: проходка с запаздыванием запястий и пальцев, камера уходит за спину."""
    from .gait import Gait, walk

    teen = cast()[0]
    gait = Gait(stride=0.335, arms=18, cadence=1.72)
    pose = walk(teen.rig, t, g=gait, t0=26)
    phase = (t - 26) * gait.cadence * np.pi
    grips = {}
    for n, s in RG.SIDES.items():
        swing = -s * np.cos(phase - 0.42)
        pose.set(f"clav.{n}", forward=4 * swing, shrug=1.5 * swing)
        pose.set(f"wrist.{n}", dev=6 * swing, flex=7 - 3 * swing)
        grips[n] = HN.mix_grip(HN.relaxed(), HN.cup(), 0.25 - 0.2 * s * np.cos(phase - 0.8))
    cam = orbit((0, pose.root[1] + 8, 86), 398, 65 + 92 * seg(t, 26.25, 29.8), 5, lens=39)
    return [(teen, teen.solve(pose), grips)], [], cam, {}


SHOTS = [(0, 5, shot_hand), (5, 11, shot_handover), (11, 17, shot_sit), (17, 21, shot_gasp), (21, 26, shot_turn), (26, DUR, shot_walk)]
CHECK = Checker()


_HIST = {}


def history(fn, a, name):
    """Позы фигуры name в плане fn с его начала a — для инерции ткани (одна на план и фигуру,
    чтобы спокойные формы ткани кэшировались между кадрами)."""
    key = (fn.__name__, name)
    if key not in _HIST:
        def pose(tt, fn=fn, name=name):
            for f, sk, _ in fn(tt)[0]:
                if f.name == name:
                    return sk
            return None

        _HIST[key] = FB.History(pose, key=f"{fn.__name__}.{name}", t0=a)
    return _HIST[key]


def frame(t):
    for a, b, fn in SHOTS:
        if a <= t < b or (fn is SHOTS[-1][2] and t >= a):
            break
    actors, props, cam, holds = fn(t)
    leaf = Leaf(W, H)
    backdrop(leaf, cam)
    surfs = []
    feet = []
    figs = {}
    env = [pr for pr in props if hasattr(pr, "sdf")]
    for fig, sk, grips in actors:
        surfs += fig.surfaces(sk, grips, t=t, history=history(fn, a, fig.name), env=env)
        feet += [sk.p["ankle.r"], sk.p["ankle.l"]]
        figs[fig.name] = (fig, sk, fig.last_geos)
    for pr in props:
        surfs += pr.surfaces()
        if isinstance(pr, P.Bench):
            feet += [pr.to((sx * (pr.length / 2 - 12), 0, 0)) for sx in (-1, 1)]
    ground_shadow(leaf, cam, feet)
    if fn is shot_hand:
        # В макроплане обувь за спиной камеры может проецироваться на тысячи пикселей.
        # Отсекаем целиком невидимые поверхности до расчёта перекрытий.
        def in_frame(surf):
            pts = np.vstack([section.points() for section in surf.sections()])
            x, y, z = cam.cam(pts).T
            return (z.max() > 0 and np.max(z * (H / 2 + 8) - cam.f * y) >= 0
                    and np.max(z * (H / 2 + 8) + cam.f * y) >= 0
                    and np.max(z * (W / 2 + 8) - cam.f * x) >= 0
                    and np.max(z * (W / 2 + 8) + cam.f * x) >= 0)

        surfs = [s for s in surfs if in_frame(s)]
    scene.draw(leaf, surfs, cam, LIGHT)
    CHECK.frame(t, figs, [p for p in props if hasattr(p, "sdf")], holds)
    img = leaf.px[:, :, :3][:, :, ::-1].astype(np.float32) / 255.0
    return finish(img, seed=int(t * 24) % 7)


def main(argv=None):
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--still", nargs=2, metavar=("T", "PNG"))
    mode.add_argument("--check", action="store_true", help="проверить движение без рендера")
    ap.add_argument("--out", default="render/Фигуры curio — тестовый ролик.mp4")
    ap.add_argument("--fps", type=float, default=24)
    a = ap.parse_args(argv)
    if not np.isfinite(a.fps) or a.fps <= 0 or round(DUR * a.fps) < 1:
        ap.error("Нужна положительная частота кадров")
    if a.still:
        from ..render import still

        still(frame, float(a.still[0]), a.still[1], res=1.0)
        print(CHECK.report() or "проверки: чисто")
        return
    from ..render import render

    chk = check_motion(a.fps)
    print(chk.report() or "проверки: чисто", flush=True)
    if chk.errors():
        raise SystemExit(1)
    if not a.check:
        render(frame, a.out, dur=DUR, fps=a.fps)


def check_motion(fps=24):
    """Проверяем обе руки и весь скелет в порядке показа до запуска параллельного рендера."""
    chk = Checker(fps=fps)
    prev_fn = None
    for i in range(round(DUR * fps)):
        t = i / fps
        for x0, x1, fn in SHOTS:
            if x0 <= t < x1:
                break
        if fn is not prev_fn or fn is shot_turn:  # склейка; разворот на месте — не шаг, скольжение не считаем
            chk.cut()
        prev_fn = fn
        actors, props, _, holds = fn(t)
        figs = {}
        for fig, sk, grips in actors:
            geos = {}
            for n in RG.SIDES:
                g = grips.get(n, HN.relaxed())
                geos[n] = g if isinstance(g, HN.HandGeo) else fig.hand_geo(sk, n, g)
                for note in geos[n].notes:
                    chk.add(t, "finger", f"{fig.name}.{n}", str(note))
            figs[fig.name] = (fig, sk, geos)
        chk.frame(t, figs, [p for p in props if hasattr(p, "sdf")], holds)
    return chk


if __name__ == "__main__":
    main(sys.argv[1:])
