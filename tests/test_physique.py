"""Тела: ранги и комплекции попадают в мерки исследований, форма целая в любой позе, кожа отвечает рангу."""

import unittest

import numpy as np

from curio.figure import anatomy, body, fitted, gait, look, physique, relief, rig, skinmap
from curio.figure.physique import FRAMES, appeal, measures, person


class Ranks(unittest.TestCase):
    def test_ideal_woman_has_the_proportions_people_chose(self):
        m = measures(physique.physique("f", 10))
        self.assertTrue(0.67 < m["whr"] < 0.73, m["whr"])
        self.assertTrue(0.66 < m["wcr"] < 0.73, m["wcr"])

    def test_ideal_man_has_the_proportions_people_chose(self):
        m = measures(physique.physique("m", 10))
        self.assertTrue(0.71 < m["wcr"] < 0.78, m["wcr"])
        self.assertGreater(m["swr"], 1.57)
        self.assertTrue(23.5 < m["bmi"] < 26.5, m["bmi"])

    def test_ideal_is_not_underweight(self):
        for frame in FRAMES:
            self.assertGreaterEqual(round(measures(physique.physique("f", 10, frame))["bmi"], 1), 18.5, frame)

    def test_higher_rank_scores_higher(self):
        for sex in "mf":
            for frame in FRAMES:
                s = [appeal(physique.physique(sex, r, frame)) for r in (4, 7, 10)]
                self.assertLess(s[0], s[1], (sex, frame, s))
                self.assertLess(s[1], s[2], (sex, frame, s))
            a, b, c = (appeal(physique.physique(sex, r)) for r in (4, 7, 10))
            self.assertTrue(2.5 < a < 5.5 and 6.0 < b < 9.2 and c > 9.0, (sex, a, b, c))

    def test_ranks_between_the_fitted_ones_lie_between_them(self):
        """Смешивание узлов нелинейно, но обхват среднего ранга уходит от середины не дальше 2,5 см."""
        for sex in "mf":
            for a, b in ((4, 7), (7, 10)):
                x, y, z = (measures(physique.physique(sex, r)) for r in (a, (a + b) / 2, b))
                for k in ("bust", "waist", "hips", "thigh"):
                    self.assertLess(abs(y[k] - (x[k] + z[k]) / 2), 2.5, (sex, a, b, k))

    def test_shoulders_hang_and_slope_from_the_neck(self):
        """Опущенная рука опускает плечо: верх плеча около 0,82 роста, от шеи к нему идёт скат."""
        for sex in "mf":
            for frame, rank in ((f, r) for f in FRAMES for r in (4, 10)):
                b = physique.physique(sex, rank, frame)
                A = anatomy.of(b)
                body, H = A.pose(A.rig.solve(rig.stand(A.rig))), b.height
                v = np.vstack([body.skin(z)[0] for z in ("trunk", "arm.r")]) / H
                v = v[v[:, 2] < 0.9]
                top = lambda x: v[np.abs(v[:, 0] - x) < 0.006, 2].max()  # noqa: B023, E731
                tip = top(b.shoulders)
                self.assertTrue(0.808 < tip < 0.836, (sex, frame, rank, tip))
                self.assertGreater(top(0.05) - tip, 0.014, (sex, frame, rank))

    def test_briefs_stay_on_the_pelvis_when_seated(self):
        """Точка таза над суставом и точка бедра ниже сгиба знают своё место в любой позе."""
        b = physique.physique("f", 7)
        A = anatomy.of(b)
        stand, sit = A.rig.solve(anatomy._neutral()), A.rig.solve(rig.sit(A.rig, 0.27 * b.height))
        for name, side, off in (("pelvis", "r", (12.0, 0.0, 6.0)), ("thigh:0", "r", (4.0, 0.0, -14.0))):
            (p0, R0), (p1, R1) = (anatomy.Frames(k)(name, side) for k in (stand, sit))
            q0, q1 = (p + R @ np.array(off) for p, R in ((p0, R0), (p1, R1)))
            for zone in ("trunk", "leg.r"):
                d = np.linalg.norm(fitted._place(sit, zone, q1[None])[0] - q0)
                self.assertLess(d, 0.5, (name, zone))

    def test_frames_blend_halfway(self):
        a, b, c = (measures(physique.physique("f", 7, q))["hips"] for q in ("slim", ("slim", "full", 0.5), "full"))
        self.assertTrue(a + 3 < b < c - 3, (a, b, c))

    def test_sliders_still_work_on_a_ready_shape(self):
        m = [measures(physique.physique("m", 7, muscle=q))["upper"] for q in (0.8, 1.1, 1.6)]
        f = [measures(physique.physique("m", 7, fat=q))["waist"] for q in (0.05, 0.18, 0.7)]
        self.assertTrue(m[0] < m[1] < m[2] and f[0] < f[1] < f[2], (m, f))

    def test_wrong_names_are_reported(self):
        for bad in (("x", 7), ("f", 0), ("f", 11), ("f", 7, "huge")):
            with self.assertRaises(ValueError):
                physique.physique(*bad)


class Shape(unittest.TestCase):
    def test_skin_is_one_surface_where_zones_meet(self):
        """У стыка торса с рукой и ногой обе сетки лежат на одной поверхности."""
        for sex in "mf":
            b = physique.physique(sex, 10)
            A = anatomy.of(b)
            sk = A.rig.solve(rig.stand(A.rig))
            bd = A.pose(sk)
            for zone, joint in (("arm.r", "shoulder.r"), ("leg.r", "hip.r")):
                v = bd.skin(zone)[0]
                other = bd.flesh.field(0, v, False)
                own = bd.flesh.field(anatomy.ZONES.index(zone), v, False)
                edge = np.abs(other - own) < 0.3  # здесь кончается одна сетка и начинается другая
                gap = np.abs(bd.field("trunk", v[edge]))
                self.assertLess(np.quantile(gap, 0.95), 0.35, (sex, zone))

    def test_walking_raises_no_pose_errors(self):
        for sex, rank, frame in (("m", 10, "medium"), ("f", 10, "medium"), ("f", 4, "full")):
            r = rig.Rig(physique.physique(sex, rank, frame))
            for t in np.linspace(0, 1, 6):
                sk = r.solve(gait.walk(r, float(t)))
                self.assertFalse([n for n in sk.notes if n[0] == "unreachable"], (sex, frame, t))

    def test_underwear_stays_on_the_hips_when_sitting(self):
        b, skin = person("f", 10)
        f = body.Figure(b, skin, "w", garments=[fitted.Fitted("low", fitted.GRAPHITE, kind="briefs")])
        sk = f.solve(rig.sit(f.rig, 45))
        for s in f.surfaces(sk):
            if ".low." in s.name:
                d = np.linalg.norm(s.mesh.v[np.unique(s.mesh.tri)] - sk.p["pelvis"], axis=1)
                self.assertLess(d.max(), 0.19 * b.height, s.name)


class Skin(unittest.TestCase):
    def paint(self, sex, rank, k=16.0):
        b, mat = person(sex, rank)
        f = body.Figure(b, mat, "p")
        sk = f.solve(rig.stand(f.rig))
        v, _, h, tri = anatomy.body_of(sk).skin("trunk")
        A = skinmap.attributes(sk, "trunk", mat.derm, v, h, tri)
        return skinmap.paint(sk, "trunk", mat.derm, A, k), b

    def test_tone_is_more_even_at_a_higher_rank(self):
        rough, fine = (np.std(np.log(self.paint("f", r)[0]["blood"])) for r in (2, 10))
        self.assertGreater(rough, 1.25 * fine)

    def test_abs_show_on_a_lean_body_only(self):
        lean, soft = (np.ptp(self.paint("m", r)[0]["height"]) for r in (10, 4))
        self.assertGreater(lean, 0.3)
        d, s = (relief.marks(physique.physique("m", r)) for r in (10, 4))
        self.assertTrue(d.lean > 0.9 and s.lean < 0.1)

    def test_hair_is_on_men_only(self):
        self.assertGreater(self.paint("m", 4)[0]["hair"].max(), 0.1)
        self.assertEqual(self.paint("f", 4)[0]["hair"].max(), 0.0)

    def test_old_skins_do_not_get_marks(self):
        d = look.SKIN_WARM.derm
        self.assertEqual((d.blemish, d.hair, d.cellulite, d.striae), (0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
