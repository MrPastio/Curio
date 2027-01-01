"""Живое движение: походка против клинической нормы, действия, масса, волокна, толчок."""

import unittest
from dataclasses import replace

import numpy as np

from curio.figure import anatomy, climate, dynamics as D, fitted, life, moves, rig, stride
from curio.figure import gait as G

MAN = rig.Rig(rig.MAN)
WOMAN = rig.Rig(rig.WOMAN)
# Сгиб колена по циклу шага при свободной ходьбе (Schwartz, Rozumalski, Trost, 2008), градусы, через 1/16.
KNEE = np.array([6, 14, 18, 16, 12, 8, 6, 7, 13, 26, 43, 57, 60, 50, 29, 11], float)


def mid(sk):
    return sk.p["pelvis"][:2]


class Walk(unittest.TestCase):
    def test_knee_follows_the_clinical_curve(self):
        w = G.go(MAN, [(0, 0), (0, 900)], t0=0)
        T = 1 / (w.g.cadence / 2) if hasattr(w, "g") else 1.12
        t = np.linspace(3.0, 3.0 + 2 * T, 160)
        bend = np.array([MAN.solve(w.pose(x)).angles("knee.r")["bend"] for x in t])
        best = 0
        for lo in range(0, 80, 2):
            for n in range(56, 100, 4):
                if lo + n < 160:
                    q = np.interp(np.arange(16) / 16, np.linspace(0, 1, n, endpoint=False), bend[lo : lo + n])
                    best = max(best, np.corrcoef(q, KNEE)[0, 1])
        self.assertGreater(best, 0.9)
        self.assertGreater(bend.max(), 50)
        self.assertLess(bend.min(), 14)  # на опоре нога почти прямая: не крадётся на полусогнутых

    def test_the_pelvis_never_squats(self):
        # Таз — самое тяжёлое место тела: у людей на ходу он поднимается и опускается на 3–5 см с
        # ускорением до полуземного. Рывок «приседания» — это тысячи см/с² на стыке шагов.
        kinds = [(MAN, G.Gait()), (MAN, G.BRISK), (MAN, G.TIRED), (WOMAN, G.BRISK), (rig.Rig(rig.OLD_MAN), G.OLD), (rig.Rig(rig.GIRL), G.Gait())]
        kinds += [(MAN, G.styled(nm)) for nm in stride.STYLES]
        for r, g in kinds:
            w = G.go(r, [(0, 0), (0, 5.5 * g.stride * r.build.height)], g=g)  # с места, шаг, остановка
            t = np.arange(0, w.t_end + 0.3, 1 / 60)
            z = np.array([r.solve(w.pose(x)).p["pelvis"][2] for x in t])
            a = np.gradient(np.gradient(z)) * 3600
            nm = (r.build.name, g.style, g.stride)
            self.assertLess(np.abs(a[2:-2]).max(), 900 if g.style else 620, nm)
            self.assertLess(z.max() - z.min(), (0.058 if g.style else 0.045) * r.build.height, nm)

    def test_physics_adds_no_dip_of_its_own(self):
        for r, g in ((MAN, G.Gait()), (WOMAN, G.BRISK)):
            w = G.go(r, [(0, 0), (0, 500)], g=g)
            m = D.Motion(r, w.pose, 0, 4)
            t = np.arange(1.5, 3.5, 1 / 60)
            a, b = (np.array([r.solve(f(x)).p["pelvis"] for x in t]) for f in (w.pose, m.pose))
            self.assertLess(np.abs(a - b).max(), 1.5)  # равновесие уже в самом шаге
            self.assertLess(np.abs(np.gradient(np.gradient(b[:, 2]))).max() * 3600, 620)

    def test_the_heel_rises_before_the_foot_leaves(self):
        # Колено начинает сгибаться ещё на полу, а не прыгает в миг отрыва.
        w = G.go(MAN, [(0, 0), (0, 900)])
        t = np.arange(2.0, 4.0, 1 / 120)
        k = np.array([MAN.solve(w.pose(x)).angles("knee.r")["bend"] for x in t])
        self.assertLess(np.abs(np.diff(k)).max() * 120, 540)  # у людей до 500°/с на выносе голени

    def test_styles_differ(self):
        self.assertGreater(len(stride.STYLES), 10)
        a, b = (G.go(MAN, [(0, 0), (0, 400)], g=g) for g in (G.Gait(), G.OLD))
        self.assertGreater(b.t_end, 1.2 * a.t_end)


class Moves(unittest.TestCase):
    def test_library_is_whole(self):
        self.assertGreaterEqual(len(moves.names()), 25)
        for nm in moves.names():
            p = moves.play(nm)
            for t in np.linspace(0, p.t_end, 5):
                self.assertTrue(np.isfinite(MAN.solve(p.pose(MAN, t)).p["head"]).all(), nm)

    def test_the_knee_never_bends_backwards(self):
        for nm in ("run_stop", "run_start", "pitch", "push", "squat"):
            p = moves.play(nm)
            for t in np.arange(0, p.t_end, 0.05):
                sk = MAN.solve(p.pose(MAN, t))
                for s in rig.SIDES:
                    h, k, a = (sk.p[f"{j}.{s}"] for j in ("hip", "knee", "ankle"))
                    out = k - (h + a) / 2
                    # Колено выпирает туда же, куда смотрит таз, а не за спину.
                    if np.linalg.norm(out) > 9:
                        self.assertGreater(float(out @ sk.R["pelvis"][:, 1]) + 0.6 * abs(out[2]) + 0.5 * abs(float(out @ sk.R["pelvis"][:, 0])), -4, (nm, t, s))

    def test_a_chain_has_no_jumps(self):
        s = moves.Scene(MAN).walk((0, 150)).do("wave").do("pick_box")
        t = np.arange(0, s.t_end, 1 / 60)
        P = np.array([MAN.solve(s.pose(x)).p["wrist.r"] for x in t])
        step = np.linalg.norm(np.diff(P, axis=0), axis=1)
        self.assertLess(step.max(), 14)  # < 8,5 м/с
        for t0, *_ in s.parts[1:]:
            a, b = (mid(MAN.solve(s.pose(t0 + d))) for d in (-1e-3, 1e-3))
            self.assertLess(np.linalg.norm(a - b), 1.0)


class Weight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = rig.stand(MAN, stance=8)

    def raised(self, t):
        p = self.base.copy()
        k = np.clip((t - 0.6) / 0.6, 0, 1)
        p.set("shoulder.r", forward=88 * k * k * (3 - 2 * k))
        return p

    def test_masses_add_up(self):
        for b in rig.BUILDS.values():
            seg = D.segments(b)
            self.assertAlmostEqual(sum(s[0] for s in seg), D.weight(b), delta=0.05 * D.weight(b))
        self.assertTrue(60 < D.weight(rig.MAN) < 80)

    def test_weight_shifts_onto_the_standing_leg(self):
        def lift(t):
            p = self.base.copy(plant=dict(self.base.plant))
            k = np.clip((t - 1.2) / 0.4, 0, 1)
            pl = p.plant["r"]
            p.plant["r"] = rig.Plant((pl.at[0], pl.at[1] + 10 * k, 22 * k), pl.heading, -20 * k)
            return p

        m = D.Motion(MAN, lift, 0, 3)
        left = MAN.solve(self.base).p["ankle.l"][0]
        self.assertLess(m.pose(1.15).root[0], 0.25 * left)  # уже поехал, хотя нога ещё на полу
        self.assertLess(abs(MAN.solve(m.pose(2.4)).p["pelvis"][0] - left), 8.0)
        self.assertLess(m.report()["мимо опоры стало, см"], 2.5)

    def test_a_load_tilts_the_trunk_away(self):
        m = D.Motion(MAN, lambda t: self.base, 0, 3, loads=[D.Carry(16, "r", 0.5)])
        a, b = (MAN.solve(m.pose(t)).p["neck"] - MAN.solve(m.pose(t)).p["pelvis"] for t in (0.1, 2.8))
        self.assertLess(b[0], a[0] - 2.0)
        self.assertGreater(m.pose(2.8).life.grip["r"], 0.8)

    def test_fibers_take_the_trunk_along(self):
        tied, free = (D.Motion(MAN, self.raised, 0, 2.6, tone=D.Tone(fibers=f, alive=0)) for f in (1.0, 0.0))
        turn = [np.degrees(np.arccos(np.clip((np.trace(MAN.solve(m.pose(2.4)).R["chest"]) - 1) / 2, -1, 1))) for m in (tied, free)]
        self.assertGreater(turn[0], turn[1] + 2.0)
        # А рука при этом остаётся там, куда её послали.
        self.assertGreater(MAN.solve(tied.pose(2.4)).angles("shoulder.r")["forward"], 78)

    def test_any_frame_order_gives_the_same_picture(self):
        a, b = (D.Motion(MAN, self.raised, 0, 2, seed=3) for _ in range(2))
        x = [a.pose(t) for t in (0.3, 1.1, 1.9)]
        y = [b.pose(t) for t in (1.9, 0.3, 1.1)]
        np.testing.assert_array_equal(MAN.solve(x[2]).p["wrist.r"], MAN.solve(y[0]).p["wrist.r"])
        np.testing.assert_array_equal(MAN.solve(x[0]).p["wrist.r"], MAN.solve(y[1]).p["wrist.r"])


class Push(unittest.TestCase):
    def test_a_light_push_is_held_by_the_feet_and_a_strong_one_makes_a_step(self):
        base = rig.stand(MAN, stance=7)
        for force, to, steps in ((150, (0, -1, 0), False), (600, (0, -1, 0), True), (650, (0, 1, 0), True), (700, (1, 0, 0), True), (600, (-0.7, -0.7, 0), True)):
            m = D.Motion(MAN, lambda t: base, 0, 6.5, hits=[D.Hit(force, "chest", 1.0, to=to, dur=0.13, at=(0, 9, 8))])
            m.pose(0)
            moved = max(np.abs(m.steps[s][:, :2]).max() for s in rig.SIDES)
            self.assertEqual(moved > 5, steps, (force, to))
            self.assertLess(np.abs(m.shift).max(), 90, (force, to))  # устоял, а не уехал
            v = np.gradient(m.shift, axis=0)[-20:] * m.FPS
            self.assertLess(np.abs(v).max(), 12, (force, to))


    def test_a_strong_push_is_walked_off_not_squatted(self):
        # Отставшая нога догоняет тело сразу: стой она приклеенной, таз падал бы на 13–16 см.
        base = rig.stand(WOMAN, stance=7)
        for to in ((0, -1, 0), (0, 1, 0)):
            m = D.Motion(WOMAN, lambda t: base, 0, 4, hits=[D.Hit(640, "chest", 1.0, to=to, dur=0.13)], seed=3)
            m._bake()
            z = np.array([q.root[2] for q in m._baked])
            self.assertLess(z[0] - z.min(), 11, to)
            self.assertLess(abs(z[-1] - z[0]), 1, to)

    def test_heavy_loads_never_throw_the_body_around(self):
        cold = climate.Climate(climate.Air(-15, 5), clothes=0.05)
        for nm, kw in (("turn_left", {"loads": [D.Carry(15, "r")]}), ("box", {"loads": [D.Carry(15, "r")]}), ("yawn", {"loads": [D.Carry(25, "rl")]}),
                       ("cheer", {"loads": [D.Carry(8, "l")], "climate": cold}), ("sit_down", {"loads": [D.Carry(8, "r")], "climate": cold})):  # fmt: skip
            s = moves.Scene(MAN).do(nm)
            m = s.motion(**kw)
            for t in np.arange(0, s.t_end, 0.2):
                a, b = MAN.solve(s.pose(t)), MAN.solve(m.pose(t))
                far = np.linalg.norm((a.p["head"] - a.p["pelvis"]) - (b.p["head"] - b.p["pelvis"]))
                self.assertLess(far, 32, (nm, t))
            step = np.linalg.norm(np.diff(m.L[:, :3].reshape(len(m.L), -1), axis=0), axis=1)
            self.assertLess(step.max(), 0.3, nm)  # корпус не дёргается

    def test_a_push_on_the_move_does_not_stop_the_scene(self):
        s = moves.Scene(MAN).walk((0, 250)).do("sit_down").do("stand_up")
        m = s.motion(loads=[D.Carry(8, "r")], hits=[D.Hit(400, "chest", 1.6)])
        for t in np.arange(0, s.t_end, 0.25):
            sk = MAN.solve(m.pose(t))
            self.assertGreater(sk.p["head"][2], sk.p["pelvis"][2] + 25, t)  # не сложился пополам
        self.assertTrue(3 < np.abs(m.shift).max() < 30)
        self.assertLess(m.report()["мимо опоры стало, см"], 25)


class Muscles(unittest.TestCase):
    def tense(self, build=rig.MAN, load=0, **angles):
        r = rig.Rig(build)
        p = rig.stand(r)
        for j, a in angles.items():
            p.set(j.replace("_", "."), **a)
        sk = r.solve(p)
        sk.life = life.statics(sk, [("wrist.r", (0, 0, -8), load)] if load else [])
        return anatomy.of(build).activations(sk)

    def test_the_right_muscle_works(self):
        a = self.tense(load=10, elbow_r={"bend": 90})
        self.assertGreater(a["бицепс", "r"], 0.35)
        self.assertLess(a["трицепс, длинная", "r"], 0.1)
        self.assertLess(a["бицепс", "l"], 0.1)
        # Груз в правой руке держит левая сторона спины.
        self.assertGreater(a["разгибатель спины", "l"], a["разгибатель спины", "r"])
        b = self.tense(shoulder_r={"out": 90})
        self.assertGreater(b["дельта средняя", "r"], 2 * b["дельта задняя", "r"])

    def test_squat_loads_the_thighs(self):
        sk = MAN.solve(moves.play("squat").pose(MAN, 1.0))
        sk.life = life.statics(sk)
        a = anatomy.of(rig.MAN).activations(sk)
        self.assertGreater(max(a["прямая бедра", "r"], a["прямая бедра", "l"]), 0.3)

    def test_soft_tissue_lags_and_settles(self):
        w = G.go(MAN, [(0, 0), (0, 300)])
        m = D.Motion(MAN, w.pose, 0, w.t_end + 1.5)
        m.pose(0)
        i = [q for q, n in enumerate(m.soft_names) if n[0].startswith("икра")]
        size = np.linalg.norm(m.soft[:, i], axis=2)
        self.assertTrue(0.15 < size.max() < 1.3)  # на живых — до 0,8 см при ходьбе
        self.assertLess(size[-5:].max(), 0.1)

    def _bust(self, wear, g, build=rig.WOMAN):
        """Размах груди относительно рёбер, см: (вбок, вперёд, вверх), и самое низкое место."""
        r = rig.Rig(build)
        r.wear = wear
        w = G.go(r, [(0, 0), (0, g.stride * r.build.height * g.cadence * 4)], g=g)
        m = D.Motion(r, w.pose, 0, 4)
        m._bake()
        if ("грудь", "r") not in m.soft_names:
            return None
        x = m.soft[:, m.soft_names.index(("грудь", "r"))]
        R = np.array([r.solve(q).R["chest"] for q in m._baked])
        y = np.einsum("tji,tj->ti", R, x)[90:210]
        return np.ptp(y, axis=0), y[:, 2].min()

    def test_bust_moves_like_measured_on_people(self):
        # Ходьба без опоры: 1,8–2,8 см по вертикали при 4–6 км/ч; бег 10 км/ч: около 7,6 см (половина от
        # полного хода 15,2 ± 4,2). Спортивный топ гасит на бегу 56% вертикального хода.
        walk, jog = G.Gait(stride=0.42, cadence=2.0), G.Gait(stride=0.63, cadence=2.69)
        bare, _ = self._bust((), walk)
        self.assertTrue(1.6 < bare[2] < 3.2, bare)
        run, low = self._bust((), jog)
        self.assertTrue(5.5 < run[2] < 9.7, run)
        self.assertGreater(run[2] - (-low), 1.2 * -low)  # вверх всплывает дальше, чем проваливается вниз
        top, _ = self._bust((fitted.Fitted("t", fitted.BRICK, kind="crop"),), jog)
        tee, _ = self._bust((fitted.Fitted("t", fitted.BRICK, kind="tee"),), jog)
        self.assertTrue(0.42 < 1 - top[2] / run[2] < 0.70, top)
        self.assertTrue(top[2] < tee[2] < run[2])

    def test_only_adults_have_loose_soft_tissue(self):
        self.assertIsNone(self._bust((), G.Gait(), rig.GIRL))
        self.assertIsNone(self._bust((), G.Gait(), replace(rig.TEEN, sex="f")))

    def test_clothes_hold_what_they_cover(self):
        legs, tee = fitted.Fitted("l", fitted.GRAPHITE, kind="leggings"), fitted.Fitted("t", fitted.MOSS, kind="tee")
        self.assertGreater(life.held((legs,), "таз"), 0.3)
        self.assertEqual(life.held((legs,), "грудь"), 0)
        self.assertGreater(life.held((tee, fitted.Fitted("c", fitted.MOSS, kind="crop")), "грудь"), 0.55)

    def test_cloth_spans_the_hollows_and_falls_from_the_bust(self):
        r = WOMAN
        sk = r.solve(rig.stand(r))
        v, n, _, tri = anatomy.body_of(sk).skin("trunk")
        out = {k: fitted.Fitted("t", fitted.MOSS, kind=k)._taut(sk, v, n, tri) for k in ("crop", "tee")}
        front = (v[:, 1] > 2) & (np.abs(v[:, 0]) < 2) & (np.abs(v[:, 2] - sk.p["chest"][2]) < 4)  # между грудей
        for k, (x, d) in out.items():
            self.assertGreater(d[front].max(), 1.0, k)
            self.assertTrue((d >= 0).all())
        under = (v[:, 1] > 4) & (np.abs(np.abs(v[:, 0]) - 7) < 3) & (v[:, 2] < sk.p["chest"][2] - 9) & (v[:, 2] > sk.p["chest"][2] - 15)
        self.assertGreater(out["tee"][1][under].mean(), out["crop"][1][under].mean() + 0.5)  # футболка висит, топ облегает

    def test_running_out_of_breath(self):
        base = rig.stand(MAN)
        calm, tired = (D.Motion(MAN, lambda t: base, 0, 12, winded=q) for q in (0.0, 0.9))
        [m.pose(0) for m in (calm, tired)]
        breaths = [int((np.diff(m.phase) < -0.5).sum()) for m in (calm, tired)]
        self.assertGreater(breaths[1], breaths[0] + 2)
        self.assertGreater(tired.exertion[0], tired.exertion[-1])


if __name__ == "__main__":
    unittest.main()
