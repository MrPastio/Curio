"""Погода и кожа: теплообмен, что видно на холоде и в жару, цвет по спектру, кожа едет по телу."""

import unittest

import numpy as np

from curio.figure import climate as C
from curio.figure import dynamics, life, look, rig, skin, skinlight as SL, skinmap as SM
from curio.figure.anatomy import body_of

MAN = rig.Rig(rig.MAN)
# Температура кожи по JOS-3 (Takahashi и др., 2021) через 20 минут: голова, шея, грудь, спина, таз,
# плечо, предплечье, кисть, бедро, голень, стопа.
JOS = {
    (-10, 2.0, 50, 0.1): (24.7, 21.3, 13.3, 11.3, 27.3, 12.7, 12.0, 8.6, 11.7, 9.7, 11.0),
    (10, 0.1, 50, 0.3): (31.6, 31.8, 28.5, 28.6, 33.9, 29.1, 28.7, 28.2, 28.3, 28.2, 28.2),
    (22, 0.1, 50, 0.5): (34.3, 34.5, 33.3, 33.2, 35.4, 33.6, 33.9, 34.6, 33.0, 33.1, 33.9),
    (38, 0.1, 40, 0.2): (36.3, 36.3, 35.8, 35.7, 36.2, 35.9, 36.1, 36.5, 36.1, 36.1, 36.5),
}


class Weather(unittest.TestCase):
    def test_skin_temperature_matches_jos3(self):
        for (t, wind, humid, clo), want in JOS.items():
            same = {k: clo for k in C.SEG}
            c = C.Climate(C.Air(t, wind, humid), clothes=same, activity=14, before=C.Air(26), since=20)
            got = np.array([c.at(0).temp[k] for k in C.SEG])
            self.assertLess(np.sqrt(np.mean((got - want) ** 2)), 3.6 if t < 0 else 1.9, t)

    def test_cold_and_heat_read_on_the_skin(self):
        room, cold, hot = (C.Climate(a, clothes=0.05).at(0) for a in (C.Air(24), C.Air(-10, 3), C.Air(38, 0.3, 55, sun=0.7)))
        self.assertLess(cold.blood["chest"], room.blood["chest"])  # бледный
        self.assertGreater(cold.blood["nose"], 1.5 * cold.blood["head"])  # а нос красный
        self.assertGreater(cold.bumps["arm"], 0.8)
        self.assertGreater(cold.shiver, 0.5)
        self.assertGreater(cold.vapour, 0.5)
        self.assertGreater(hot.sweat["chest"], 0.6)
        self.assertGreater(hot.blood["head"], 1.4)
        self.assertEqual((hot.shiver, hot.vapour), (0.0, 0.0))
        self.assertLess(max(room.shiver, room.vapour, room.sweat["chest"]), 0.1)

    def test_a_coat_keeps_warm(self):
        bare, coat = (C.Climate(C.Air(-10, 3), clothes=q).at(0) for q in (0.05, 2.4))
        self.assertGreater(coat.temp["chest"], bare.temp["chest"] + 12)
        self.assertLess(coat.shiver, bare.shiver)

    def test_order_of_frames_does_not_matter(self):
        a, b = (C.Climate([(0, C.Air(23)), (2, C.Air(-15, 4))], clothes=0.1) for _ in range(2))
        x = [a.at(t).temp["hand"] for t in (1.0, 5.0, 3.3)]
        y = [b.at(t).temp["hand"] for t in (5.0, 3.3, 1.0)]
        self.assertEqual(x, [y[2], y[0], y[1]])
        self.assertGreater(x[0], x[2])
        self.assertGreater(x[2], x[1])

    def test_shivering_moves_the_hands(self):
        base = rig.stand(MAN)
        warm, cold = (dynamics.Motion(MAN, lambda t: base, 0, 3, climate=C.Climate(C.Air(q, w), clothes=0.05)) for q, w in ((27, 0.1), (-12, 3)))

        def jitter(m):
            P = np.array([MAN.solve(m.pose(t)).p["wrist.r"] for t in np.arange(1.0, 2.5, 1 / 60)])
            return np.abs(np.diff(P, 2, axis=0)).mean()

        self.assertGreater(jitter(cold), 5 * jitter(warm))
        # Съёжился: плечи выше, локти согнуты.
        self.assertGreater(MAN.solve(cold.pose(2)).angles("elbow.r")["bend"], MAN.solve(warm.pose(2)).angles("elbow.r")["bend"] + 15)
        self.assertTrue(cold.vapour(2.5) and not warm.vapour(2.5))


class Color(unittest.TestCase):
    def test_more_blood_is_redder_and_melanin_darker(self):
        a = SL.albedo(0.03, 0.002), SL.albedo(0.03, 0.03)
        self.assertGreater(a[1][0] / a[1][1], a[0][0] / a[0][1] * 1.2)
        self.assertGreater(SL.albedo(0.02).sum(), 2.5 * SL.albedo(0.3).sum())
        # Без кислорода красного меньше.
        self.assertLess(SL.albedo(0.02, 0.03, 0.4)[0], SL.albedo(0.02, 0.03, 0.95)[0])

    def test_table_matches_the_spectrum(self):
        for m, b, o in ((0.013, 0.004, 0.71), (0.09, 0.02, 0.5), (0.31, 0.011, 0.83)):
            want = SL.color(SL.reflectance(m, b, o))
            np.testing.assert_allclose(SL.albedo(m, b, o), want, rtol=0.04)

    def test_monk_scale(self):
        m = [SL.monk(i) for i in range(1, 11)]
        self.assertTrue(all(a <= b for a, b in zip(m, m[1:])))
        for i in range(5, 11):  # живые тона шкалы модель повторяет на глаз
            got, want = SL._lab(SL.albedo(SL.monk(i)) * 1.45), SL._lab(SL.to_linear(SL._hex(SL.MONK[i - 1])))
            self.assertLess(np.linalg.norm(got - want), 11, i)

    def test_light_bleeds_red_into_shadow_on_thin_forms(self):
        thin, thick = SL.scatter(np.array(-0.1), np.array(0.6)), SL.scatter(np.array(-0.1), np.array(12.0))
        self.assertGreater(thin[0], 4 * thin[2])
        self.assertGreater(thin[0], 10 * thick[0])


class Living(unittest.TestCase):
    def sheet(self, sk, zone):
        v, n, h, tri = body_of(sk).skin(zone)
        return v, h, tri, SM.rest(sk, zone, v)

    def test_rest_pose_maps_onto_itself(self):
        from curio.figure.anatomy import _neutral

        sk = MAN.solve(_neutral())
        for zone in ("trunk", "arm.r", "leg.l", "foot.r"):
            v, _, _, x = self.sheet(sk, zone)
            self.assertLess(np.abs(v - x).max(), 0.05, zone)

    def test_skin_slides_over_the_joint_but_stays_on_the_body(self):
        p = rig.stand(MAN).set("elbow.r", bend=110)
        sk = MAN.solve(p)
        v, _, tri, x = self.sheet(sk, "arm.r")
        s0 = SM._still(rig.MAN)[1]
        d = np.abs(body_of(s0).field("arm.r", x))
        self.assertLess(np.percentile(d, 90), 1.6)  # место в покое лежит на коже покоя
        s = SM.stretch(v, x, tri, SM._axis_of(sk, "arm.r", v))
        t = SM.along(s0, x, ["shoulder.r", "elbow.r", "wrist.r"])
        joint = np.abs(t - 1) < 0.12
        front = (x - s0.p["elbow.r"])[:, 1] > 1.0
        back = (x - s0.p["elbow.r"])[:, 1] < -1.5
        self.assertLess(np.median(s[joint & front]), -0.25)  # на сгибе собралась
        self.assertGreater(np.median(s[joint & back]), 0.10)  # на локте натянулась

    def test_moles_ride_with_the_skin(self):
        got = SM.marks(rig.MAN, 3, 9)
        self.assertEqual(sum(len(q) for q in got.values()), 9)
        zone, q = next(iter(got.items()))
        for bend in (0, 80):
            sk = MAN.solve(rig.stand(MAN).set("elbow.r", bend=10 + bend).set("shoulder.r", out=5 + bend / 2))
            _, _, _, x = self.sheet(sk, zone)
            self.assertLess(np.linalg.norm(x - q[0][:3], axis=1).min(), 1.2)

    def test_effort_makes_muscle_rounder(self):
        p = rig.stand(MAN).set("elbow.r", bend=90)
        slack, tight = MAN.solve(p), MAN.solve(p)
        tight.life = life.statics(tight, [("wrist.r", (0, 0, -8), 14)])
        c = (slack.p["shoulder.r"] + slack.p["elbow.r"]) / 2
        d = np.array([slack.R["shoulder.r"] @ (0, 1.0, 0)])
        a, b = (body_of(s).radius(("arm.r",), c, d)[0] for s in (slack, tight))
        self.assertGreater(b, a * 1.02)


class Paint(unittest.TestCase):
    def test_weather_changes_the_drawn_colour(self):
        from curio.brush import Leaf
        from curio.figure import scene
        from curio.figure.body import Figure
        from curio.figure.geom import orbit

        fig = Figure(rig.MAN, look.SKIN_WARM, "man")
        got = {}
        for name, air in (("cold", C.Air(-12, 4)), ("hot", C.Air(38, 0.3, 55, sun=0.7))):
            sk = fig.solve(rig.stand(MAN))
            sk.life = life.statics(sk)
            sk.life.climate = C.Climate(air, clothes=0.05).at(0)
            leaf = Leaf(200, 260)
            scene.draw(leaf, fig.surfaces(sk), orbit((0, 0, 125), 300, 10, 3, lens=100, size=(200, 260)), look.Light())
            px = leaf.px[:, :, :3][:, :, ::-1].astype(float)
            on = leaf.px[:, :, 3] > 250
            got[name] = np.median(px[on], axis=0)
        cold, hot = got["cold"], got["hot"]
        self.assertGreater(hot[0] / hot[1], cold[0] / cold[1] * 1.04)  # в жару краснее
        self.assertTrue(np.isfinite(skin.MARGIN))


if __name__ == "__main__":
    unittest.main()
