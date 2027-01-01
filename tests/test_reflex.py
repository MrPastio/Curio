"""Живое тело: скелет совпадает с ригом, дубль повторяется, рефлексы держат и роняют там, где должны."""

import unittest

import numpy as np

from curio.figure import rig as RG
from curio.figure.reflex import LINKS, Stage


def shove(force, seconds=4.0, seed=1, build=RG.MAN, **kw):
    s = Stage(seed=seed)
    s.floor()
    who = s.person(RG.Rig(build), **kw)
    if force is not None:
        s.push(0.5, who, force)
    return s.run(seconds), who


class ReflexTest(unittest.TestCase):
    def test_bones_match_the_rig(self):
        # Физика строит кости по тем же пропорциям, что и риг: расхождение — ошибка в одном из них.
        for build in (RG.MAN, RG.WOMAN, RG.TEEN):
            take, who = shove((0, 200, 0), 2.0, build=build)
            for t in (0.0, 0.9, 1.7):
                sk = take.skel(who, t)
                i, u = take._at(t)
                P = take.people[who.id][0]
                for k, j in enumerate(LINKS):
                    if j.split(".")[0] in ("shoulder", "elbow", "wrist"):
                        continue  # плечо в Curio едет вместе с ключицей
                    want = P[i, k] * (1 - u) + P[min(i + 1, take.frames - 1), k] * u
                    self.assertLess(np.linalg.norm(sk.p[j] - want), 0.15, f"{build.name} {j} t={t}")

    def test_stands_still_when_nothing_happens(self):
        take, who = shove(None, 5.0)
        self.assertEqual({a for _, _, a in take.spans(who)}, {"stand"})
        a, b = take.skel(who, 1.0).p["head"], take.skel(who, 5.0).p["head"]
        self.assertLess(np.linalg.norm(a - b), 4.0)

    def test_a_nudge_does_not_move_the_feet(self):
        # Слабый толчок человек гасит голеностопом: тело качнулось, ноги на месте.
        take, who = shove((0, 45, 0))
        self.assertEqual({a for _, _, a in take.spans(who)}, {"stand"})

    def test_steps_to_catch_itself(self):
        take, who = shove((0, 200, 0))
        acts = [a for _, _, a in take.spans(who)]
        self.assertIn("step", acts)
        self.assertNotIn("fall", acts)
        self.assertGreater(take.skel(who, 4.0).p["head"][2], 150)

    def test_falls_from_a_blow_it_cannot_catch_and_gets_up(self):
        take, who = shove((1400, 0, 0), 12.0)
        acts = [a for _, _, a in take.spans(who)]
        for a in ("fall", "down", "rise"):
            self.assertIn(a, acts)
        self.assertEqual(take.act(who, 12.0), "stand")

    def test_take_repeats_and_reads_in_any_order(self):
        a, who = shove((250, 100, 0), 3.0, seed=5)
        b, _ = shove((250, 100, 0), 3.0, seed=5)
        self.assertTrue(np.array_equal(a.people[who.id][0], b.people[who.id][0]))
        x = a.skel(who, 2.2).p["wrist.r"]
        a.skel(who, 0.1)
        self.assertTrue(np.array_equal(x, a.skel(who, 2.2).p["wrist.r"]))

    def test_rotations_are_rotations(self):
        take, who = shove((0, 1400, 0), 3.0)
        for t in np.linspace(0, 3, 13):
            for R in take.skel(who, t).R.values():
                self.assertLess(abs(np.linalg.det(R) - 1), 1e-6)

    def test_walks_where_it_is_told(self):
        s = Stage()
        s.floor()
        who = s.person(RG.Rig(RG.MAN))
        s.walk(0.3, who, (0, 100))
        take = s.run(6.0)
        p = take.skel(who, 6.0).p["pelvis"]
        self.assertGreater(p[1], 200)
        self.assertLess(abs(p[0]), 60)

    def test_eyes_live_on_their_own(self):
        def blinks(task):
            s = Stage()
            s.floor()
            who = s.person(RG.Rig(RG.MAN))
            s.will(0.0, who, task=task)
            take = s.run(40.0)
            lid = take.faces[who.id][:, 6]
            self.assertLess(np.median(lid), 0.05)
            return int(((lid[1:] > 0.5) & (lid[:-1] <= 0.5)).sum())

        talk, read = blinks("talk"), blinks("read")
        self.assertGreater(talk, 9)
        self.assertLess(read, 8)

    def test_looks_where_it_is_told(self):
        s = Stage()
        s.floor()
        who = s.person(RG.Rig(RG.MAN))
        s.will(1.0, who, look=(200, 200, 150))
        take = s.run(2.5)
        eye = take.skel(who, 2.5).p["head"]
        d = np.subtract(take.face(who, 2.5)["look"], eye)[:2]
        self.assertLess(abs(np.degrees(np.arctan2(d[0], d[1])) - 45), 8)

    def test_ball_appears_when_thrown(self):
        s = Stage()
        s.floor()
        s.person(RG.Rig(RG.MAN))
        b = s.ball(1.0, (0, 300, 130), (0, -800, 120))
        take = s.run(1.3)
        self.assertIsNone(take.thing(b, 0.5))
        self.assertLess(take.thing(b, 1.2)[0][1], 300)


if __name__ == "__main__":
    unittest.main()
