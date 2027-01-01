"""Показ живого тела: походки, бег и одышка, гиря, мяч в грудь, скамья и прыжок, мороз и жара.

    python -m curio.figure.livereel [--out путь.mp4] [--check] [--still t кадр.png] [--workers n]

Ни одна сцена не нарисована по ключам целиком: ходьба и действия — записи людей (stride, moves), вес,
отклонение, шаг после толчка, дрожь и дыхание добавляет физика (dynamics), цвет кожи — погода (climate).
"""

import argparse
from functools import lru_cache

import numpy as np

from ..brush import Leaf, grad
from ..post import finish
from . import bodyreel as BR
from . import climate as CL
from . import dynamics as D
from . import fitted as FT
from . import gait as G
from . import hand as HN
from . import head as HD
from . import look, moves, scene
from . import props as P
from . import rig as RG
from .body import Figure
from .check import Checker
from .geom import X, Y, Z, orbit, unit, v3
from .skinlight import Derm, monk, palette

W, H = 1080, 1350
LENS = 85
LIGHT = look.Light(key=(-0.55, 0.62, 0.62), key_col="fff0d8", rim=(0.75, -0.6, 0.3), rim_col="c9d8ff")
WARM_BG, COLD_BG, HOT_BG = ("dcd6cb", "cfc7ba", "b3a897"), ("ccd5de", "bcc8d4", "98a7b6"), ("ecd9b8", "e2c69c", "c29f72")


@lru_cache(None)
def cast():
    S = look.SKIN_WARM
    dark = palette(6.6, derm=Derm(melanin=monk(6.6), tan=0.15, moles=5, veins=0.4))
    man = Figure(RG.Build(muscle=1.5, fat=0.05, name="man"), S, "man", head=HD.HeadStyle(S, look.HAIR_DARK, "short"),
                 garments=[FT.Fitted("shorts", FT.INK_BLUE, kind="shorts", trim="e9e2d2")])
    woman = Figure(RG.WOMAN, dark, "woman", head=HD.HeadStyle(dark, look.HAIR_DARK, "bun", iris="3a241c", brow="1f1416", lips="8a3f40", smile=0.2),
                   garments=[FT.Fitted("legs", FT.GRAPHITE, kind="leggings", length=1.55), FT.Fitted("top", FT.BRICK, kind="tank")])
    O = look.SKIN_OLD
    old = Figure(RG.OLD_MAN, O, "old", head=HD.HeadStyle(O, look.HAIR_GREY, "short", age=0.85, brow="b8b0b4", seed=8),
                 garments=[FT.Fitted("shorts", FT.GRAPHITE, kind="shorts"), FT.Fitted("tee", FT.MOSS, kind="tee")])
    return man, woman, old


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * x * (x * (6 * x - 15) + 10)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def cam_at(target, dist, az, el=4, lens=LENS):
    return orbit(target, dist, az, el, lens=lens, size=(W, H))


# ------------------------------------------------------------------ сцены: s — секунды от начала сцены
@lru_cache(None)
def _walk():
    man, woman, old = cast()
    out = []
    for fig, x, y, L, g in ((woman, -70, -70, 1000, G.BRISK), (man, 0, 0, 900, G.Gait()), (old, 72, 110, 800, G.OLD)):
        w = G.go(fig.rig, [(x, y - 150), (x, y + L)], t0=-0.9, g=g)
        out.append((fig, D.Motion(fig.rig, w.pose, 0, 6.6, seed=len(out) + 1)))
    return out


def walk(s):
    acts = [(f, f.solve(m.pose(s)), {}) for f, m in _walk()]
    y = np.mean([sk.p["pelvis"][1] for _, sk, _ in acts])
    return acts, [], cam_at((-4, y, 90), 760, 27 - 24 * ease(s / 6.4), 5), None


@lru_cache(None)
def _profile():
    man, woman, _ = cast()
    out = []
    for fig, y, g in ((woman, 62, G.Gait(stride=0.415, cadence=1.82)), (man, -62, G.Gait())):
        w = G.go(fig.rig, [(0, y - 150), (0, y + 800)], t0=-1.2, g=g)
        out.append((fig, D.Motion(fig.rig, w.pose, 0, 5.2, seed=len(out) + 21)))
    return out


def profile(s):
    """Строго сбоку: здесь видно, ровно ли идёт таз и как стопа катится с пятки на носок."""
    acts = [(f, f.solve(m.pose(s)), {}) for f, m in _profile()]
    y = np.mean([w.body(w.u(s))[0][1] for w in _paces()])
    return acts, [], cam_at((0, y, 88), 640, 82, 3), None


@lru_cache(None)
def _paces():
    """Ровный ход камеры: средний путь двоих без покачивания таза."""
    return [m.source.__self__ for _, m in _profile()]


@lru_cache(None)
def runners():
    """Одно тело, одна скорость, разная одежда: футболка, майка, спортивный топ."""
    out = []
    for i, (kind, col, tone, style) in enumerate((("tee", FT.MOSS, 4.2, "bun"), ("tank", FT.BRICK, 6.6, "bun"), ("crop", FT.INK_BLUE, 2.8, "bun"))):
        S = palette(tone, derm=Derm(melanin=monk(tone), tan=0.1, moles=4, veins=0.3))
        out.append(Figure(RG.WOMAN, S, f"runner{i}", head=HD.HeadStyle(S, look.HAIR_DARK, style, iris="3a241c", brow="2a1c18", lips="a4575a", smile=0.1, seed=i + 2),
                          garments=[FT.Fitted("legs", FT.GRAPHITE, kind="leggings", length=1.55), FT.Fitted("top", col, kind=kind)]))
    return out


@lru_cache(None)
def _jog():
    out = []
    for i, (fig, x) in enumerate(zip(runners(), (-78, 0, 78))):
        w = G.go(fig.rig, [(x, -330), (x, 1800)], t0=-1.6, g=G.Gait(stride=0.60, cadence=2.62))
        out.append((fig, D.Motion(fig.rig, w.pose, 0, 5.2, seed=i + 31, winded=0.3)))
    return out


def jog(s):
    acts = [(f, f.solve(m.pose(s)), {}) for f, m in _jog()]
    y = np.mean([sk.p["pelvis"][1] for _, sk, _ in acts])
    return acts, [], cam_at((0, y, 90), 560, 34 - 20 * ease(s / 5.0), 4), None


@lru_cache(None)
def _breath():
    man = cast()[0]
    sc = moves.Scene(man.rig).do("run_stop").hold(6.0)
    return sc, D.Motion(man.rig, sc.pose, 0, 8.2, winded=0.95, seed=4)


def breath(s):
    man, (_, m) = cast()[0], _breath()
    sk = man.solve(m.pose(s))
    c = sk.p["pelvis"]
    k = seg(s, 2.2, 6.5)
    return [(man, sk, {})], [], cam_at((c[0], c[1], 90 + 34 * k), 620 - 300 * k, 62 - 44 * k, 4), None


@lru_cache(None)
def _bell():
    man = cast()[0]

    def key(t):
        p = RG.stand(man.rig, stance=8, soft=0.25)
        up, down = seg(t, 1.0, 2.3), seg(t, 4.3, 5.5)
        k = up - down
        p.set("shoulder.r", forward=4 + 24 * k, out=8 - 3 * k, twist=8 * (1 - k))
        p.set("elbow.r", bend=10 + 82 * k, twist=28 + 50 * k)
        p.set("wrist.r", flex=2 + 4 * k)
        return p

    return D.Motion(man.rig, key, 0, 6.4, loads=[D.Carry(12, "r", -5, 99)], seed=2)



def bell(s):
    man, m = cast()[0], _bell()
    sk = man.solve(m.pose(s))
    fist = HN.mix_grip(HN.fist(), HN.cup(), 0.25)
    geo = man.hand_geo(sk, "r", fist)
    c = geo.palm_center + geo.R @ v3(0, 0, -1.0)
    # Дужка лежит поперёк ладони, гиря висит отвесно — и чуть отстаёт от кисти.
    bar = geo.R @ X
    side = unit(v3(bar[0], bar[1], 0))
    R = np.stack([side, np.cross(Z, side), Z], 1)
    kb = P.Kettlebell("bell", at=tuple(c), R=R, mass=12)
    return [(man, sk, {"r": geo})], [kb], cam_at((8, 4, 108 + 6 * seg(s, 1, 3)), 470 - 130 * seg(s, 0.6, 3.2), 26 + 22 * ease(s / 6), 3), None


HIT = 1.5


@lru_cache(None)
def _push():
    woman = cast()[1]
    base = RG.stand(woman.rig, stance=7)
    return D.Motion(woman.rig, lambda t: base, 0, 5.0, hits=[D.Hit(640, "chest", HIT, to=(0, -1, 0.05), dur=0.13, at=(0, 9, 8))], seed=3)


@lru_cache(None)
def _ball():
    """Полёт мяча: до груди, отскок и прыжки по полу. Клей не нужен — всё по законам."""
    woman, m = cast()[1], _push()
    sk = woman.solve(m.pose(HIT))
    r = 13.0
    goal = sk.point("chest", (0, 10.5, 6)) + v3(0, r, 0)
    T = 0.62
    v0 = v3(0, -520, 0)
    vz = 0.5 * 981 * T - 25
    start = goal - v3(0, v0[1] * T, vz * T - 0.5 * 981 * T * T)
    fps = 120
    pts = []
    n = int(5.2 * fps)
    p, v = goal.copy(), v3(18, 150, 60)
    for i in range(n):
        t = i / fps
        u = t - (HIT - T)
        if u < 0:
            pts.append((*(start + v3(0, 0, 0)), 0.0))
            continue
        if u < T:
            pts.append((*(start + v3(0, v0[1] * u, vz * u - 0.5 * 981 * u * u)), 1.0))
            continue
        if u < T + 0.08:  # вмялся в грудь и едет с ней
            c = woman.solve(m.pose(t)).point("chest", (0, 10.5, 6)) + v3(0, r - 3.0 * np.sin(np.pi * (u - T) / 0.08), 0)
            p = c
            pts.append((*c, 2.0))
            continue
        v[2] -= 981 / fps
        p = p + v / fps
        if p[2] < r and v[2] < 0:
            p[2], v[2], v[0], v[1] = r, -v[2] * 0.52 if v[2] < -60 else 0.0, v[0] * 0.8, v[1] * 0.8
        if p[2] <= r + 0.01:
            v[:2] *= 1 - 0.9 / fps
        pts.append((*p, 1.0))
    return np.array(pts), r


def push(s):
    woman, m = cast()[1], _push()
    sk = woman.solve(m.pose(s))
    path, r = _ball()
    x = min(s * 120, len(path) - 1.01)
    q = path[int(x)] * (1 - x % 1) + path[int(x) + 1] * (x % 1)
    roll = (q[1] - path[0][1]) / r
    c, w = np.cos(roll), np.sin(roll)
    ball = [P.Ball("ball", at=tuple(q[:3]), R=np.array([[1, 0, 0], [0, c, -w], [0, w, c]]), r=r)] if s > HIT - 0.62 else []
    return [(woman, sk, {})], ball, cam_at((0, -8, 90), 600, 66, 4), None


@lru_cache(None)
def _acts():
    man, _, _ = cast()
    old = cast()[2]
    a = moves.Scene(old.rig).do("sit_down").hold(0.5).do("stand_up")
    b = moves.Scene(man.rig).do("jump")
    ma = D.Motion(old.rig, a.pose, 0, a.t_end, free=lambda t: True, seed=6)
    mb = D.Motion(man.rig, b.pose, 0, b.t_end, seed=7)
    # Скамья ставится под сидящего: высота — по телу, а не наоборот.
    from . import anatomy

    sk = old.solve(ma.pose(4.2))
    body = anatomy.body_of(sk)
    drop = body.radius(("trunk", "leg.r", "leg.l"), sk.p["pelvis"] + sk.R["pelvis"] @ v3(6, -7, 0), np.array([[0, 0, -1.0]]))[0]
    f = sk.R["pelvis"] @ Y
    c = sk.p["pelvis"] - unit(v3(f[0], f[1], 0)) * 8
    side = unit(np.cross(unit(v3(f[0], f[1], 0)), Z))
    bench = P.Bench("bench", at=(c[0], c[1], 0), R=np.stack([side, np.cross(Z, side), Z], 1), length=110, width=36, height=float(sk.p["pelvis"][2] - drop + 0.8), sign="")
    return (old, ma, a.t_end, bench), (man, mb, b.t_end)


def sit(s):
    (old, m, end, bench), _ = _acts()
    sk = old.solve(m.pose(min(s, end)))
    c = np.array(bench.at)
    return [(old, sk, {})], [bench], cam_at((c[0], c[1] + 8, 74), 620, 52, 6), None


def jump(s):
    _, (man, m, end) = _acts()
    sk = man.solve(m.pose(min(s, end)))
    return [(man, sk, {})], [], cam_at((0, sk.p["pelvis"][1] * 0.9 + 6, 98), 600, 58, 4), None


SKY = ((0.0, CL.Air(23, 0.1)), (1.3, CL.Air(-15, 4)))


@lru_cache(None)
def _weather():
    man = cast()[0]
    c = CL.Climate(list(SKY), clothes=man, pace=150, blend=1.2)
    base = RG.stand(man.rig, stance=7, soft=0.2)
    sc = moves.Scene(man.rig).play(lambda t: base, 2.4).do("cold", blend=0.8)
    return c, D.Motion(man.rig, sc.pose, 0, 11.2, climate=c, seed=5)


def _degrees(T):
    return f"{'+' if T > 0.5 else '−' if T < -0.5 else ''}{abs(T):.0f} °C"


def weather(s):
    man, (c, m) = cast()[0], _weather()
    sk = man.solve(m.pose(s))
    p = sk.p["chest"]
    k = seg(s, 1.0, 4.0)
    cam = cam_at((p[0] * 0.8, p[1] * 0.8, 96 + 36 * k), 620 - 330 * k, 22 - 14 * ease(s / 10), 3)
    return [(man, sk, {})], [], cam, _degrees(c.air(s).t)


@lru_cache(None)
def _heat():
    man = cast()[0]
    c = CL.Climate(CL.Air(38, 0.3, 55, sun=0.7), clothes=man, since=30, activity=80)
    base = RG.stand(man.rig, stance=7, soft=0.2)
    return c, D.Motion(man.rig, lambda t: base, 0, 6.0, climate=c, seed=9, winded=0.25)


def heat(s):
    man, (_, m) = cast()[0], _heat()
    sk = man.solve(m.pose(s))
    k = ease(s / 5.4)
    return [(man, sk, {})], [], cam_at((4 - 2 * k, 4, 138 + 12 * k), 290 - 110 * k, -34 + 20 * k, 3), _degrees(38)


SHOTS = ((walk, 6.4), (profile, 5.0), (jog, 5.0), (breath, 7.6), (bell, 6.2), (push, 4.6), (sit, 7.2), (jump, 2.6), (weather, 11.0), (heat, 5.4))
STARTS = np.concatenate([[0.0], np.cumsum([d for _, d in SHOTS])])


def dur():
    return float(STARTS[-1])


def shot(t):
    i = int(np.clip(np.searchsorted(STARTS, t, side="right") - 1, 0, len(SHOTS) - 1))
    fn = SHOTS[i][0]
    return fn, t - STARTS[i], fn(t - STARTS[i])


# ------------------------------------------------------------------ кадр
def _tint(a, b, w):
    q = [np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) for h in (a, b)]
    return "".join(f"{int(round(v)):02x}" for v in q[0] * (1 - w) + q[1] * w)


def backdrop(leaf, cam, cold=0.0, hot=0.0):
    a, b, c = (_tint(_tint(w, x, cold), y, hot) for w, x, y in zip(WARM_BG, COLD_BG, HOT_BG))
    leaf.shape(f"M0 0 H{W} V{H} H0Z", grad(0, 0, 0, H, a, b))
    fwd = v3(cam.forward[0], cam.forward[1], 0)
    hz = float(np.clip(cam.xy((v3(cam.pos) + unit(fwd) * 1e5)[None])[0][1] + 40, 0, H))
    leaf.shape(f"M0 {hz} H{W} V{H} H0Z", grad(0, hz, 0, H, b + "00", c))


def frame(t):
    fn, s, (actors, props, cam, note) = shot(t)
    cold = hot = 0.0
    light = LIGHT
    sky = {weather: _weather, heat: _heat}.get(fn)
    if sky:
        T = sky()[0].air(s).t
        cold, hot = float(np.clip((16 - T) / 28, 0, 1)), float(np.clip((T - 24) / 13, 0, 1))
    leaf = Leaf(W, H)
    backdrop(leaf, cam, cold, hot)
    surfs = []
    for pr in props:
        r = getattr(pr, "r", 20)
        low = max(0.0, pr.at[2] - r - (r * 1.6 if isinstance(pr, P.Kettlebell) else 0)) if not isinstance(pr, P.Bench) else 0.0
        q = v3(pr.at[0], pr.at[1], 0.1)
        u, w = cam.xy(q[None])[0]
        k = float(cam.scale_at(q)) * (r + 0.25 * low if not isinstance(pr, P.Bench) else 60)
        leaf.glow(u, w, k * 1.3, k * 0.32, "3a2a2a", 0.5 / (1 + low / 25))
        surfs += pr.surfaces()
    for fig, sk, grips in actors:
        BR.shadows(leaf, cam, sk)
        surfs += fig.surfaces(sk, grips)
    scene.draw(leaf, surfs, cam, light)
    if sky:
        CL.fog(leaf, cam, sky()[1].vapour(s))
    if note:
        leaf.label(note, W / 2, 112, 58, "3a302e", 0.8)
    img = leaf.px[:, :, :3][:, :, ::-1].astype(np.float32) / 255.0
    return finish(img, seed=int(t * 24) % 7)


def check(fps=24):
    chk = Checker(fps=fps, agile=3.0)
    prev = None
    for i in range(int(dur() * fps)):
        fn, _, (actors, _, _, _) = shot(i / fps)
        if fn is not prev:
            chk.cut()
        prev = fn
        chk.frame(i / fps, {fig.name: (fig, sk, None) for fig, sk, _ in actors})
    return chk


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="render/Живое тело curio.mp4")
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
    if not a.check:
        from ..render import render

        render(frame, a.out, dur=dur(), fps=24, workers=a.workers)


if __name__ == "__main__":
    main()
