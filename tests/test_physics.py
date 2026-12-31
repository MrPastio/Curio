"""Физика тела: равновесие, свободный полёт, инерция рук."""

import unittest

import numpy as np

from curio.figure import bodyreel, gait, physics as PH, rig


class Balance(unittest.TestCase):
    def test_limb_masses_make_a_whole_body(self):
        r = rig.Rig(rig.MAN)
        c = PH.center_of_mass(r.solve(rig.stand(r)))
        self.assertAlmostEqual(c[0], 0.0, delta=0.3)
        self.assertAlmostEqual(c[2] / rig.MAN.height, 0.56, delta=0.03)  # чуть выше таза

    def test_leaning_stays_over_the_foot(self):
        for build in rig.BUILDS.values():
            r = rig.Rig(build)
            for side, s in rig.SIDES.items():
                sk = r.solve(PH.lean_on(r, rig.stand(r), side))
                self.assertFalse(sk.notes)
                self.assertLess(PH.offset(sk), 0.5, build.name)
                c = PH.center_of_mass(sk)
                # Вес ближе к опорной ноге, таз с её стороны выше.
                self.assertGreater(s * c[0], 0.3 * s * sk.p[f"ankle.{side}"][0])
                other = "l" if side == "r" else "r"
                self.assertGreater(sk.p[f"hip.{side}"][2], sk.p[f"hip.{other}"][2])


class Jump(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = rig.Rig(rig.TEEN)
        cls.j = PH.leap(cls.r, (0, 0), (0, 90), 30, t0=0.2)

    def com(self, t):
        return PH.center_of_mass(self.r.solve(self.j.pose(t)))

    def test_flight_is_free_fall(self):
        j, h = self.j, 0.02
        for t in np.linspace(j.t_off + 0.05, j.t_on - 0.05, 7):
            z = [self.j.pose(t + d).root[2] for d in (-h, 0, h)]
            self.assertAlmostEqual((z[0] - 2 * z[1] + z[2]) / h**2, -PH.G, delta=2.0)
        y = np.array([self.com(t)[1] for t in np.linspace(j.t_off, j.t_on, 9)])
        self.assertLess(np.ptp(np.diff(y)), 0.35)  # по горизонтали — равномерно

    def test_feet_hold_the_floor_and_reach_it(self):
        j = self.j
        for t in np.linspace(0.0, j.t_end, 60):
            sk = self.r.solve(j.pose(t))
            self.assertFalse(sk.notes, t)
            low = min(sk.p[f"toe.{n}"][2] for n in rig.SIDES)
            if j.t_off + 0.08 < t < j.t_on - 0.08:
                self.assertGreater(low, 4.0, t)
            self.assertGreater(low, 0.5, t)

    def test_takeoff_and_landing_have_no_jerk(self):
        for t in (self.j.t_off, self.j.t_on):
            a, b = (self.r.solve(self.j.pose(t + d)) for d in (-1e-4, 1e-4))
            for k in a.p:
                self.assertLess(np.linalg.norm(a.p[k] - b.p[k]), 0.35, (t, k))


class Inertia(unittest.TestCase):
    def test_frame_does_not_depend_on_history(self):
        r = rig.Rig(rig.MAN)
        fn = lambda t: gait.walk(r, t)  # noqa: E731
        a, b = PH.Follow(r, fn), PH.Follow(r, fn)
        for t in (0.4, 1.3, 2.1):
            a(t)
        got, want = a(3.0), b(3.0)
        for j in want.angles:
            self.assertEqual(got.angles[j], want.angles[j])

    def test_arm_lags_and_then_settles(self):
        r = rig.Rig(rig.MAN)

        def swing(t):
            p = rig.stand(r)
            return p.set("shoulder.r", forward=60 * float(np.clip((t - 1) / 0.25, 0, 1)), out=6)

        f = PH.Follow(r, swing)
        ang = lambda p: p.angles["shoulder.r"]["forward"]  # noqa: E731
        self.assertLess(ang(f(1.12)), ang(swing(1.12)) - 0.5)
        self.assertGreater(max(ang(f(t)) for t in np.arange(1.25, 1.8, 0.04)), 60.5)
        self.assertAlmostEqual(ang(f(3.4)), 60.0, delta=0.2)

    def test_showreel_poses_are_clean(self):
        self.assertFalse(bodyreel.check().errors())


if __name__ == "__main__":
    unittest.main()
