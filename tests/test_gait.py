"""Походка фигуры: стопы не скользят, суставы не дёргаются, IK всегда дотягивается."""

import unittest

import numpy as np

from curio.figure import gait as G
from curio.figure.check import Checker
from curio.figure.demo import cast


class GaitTest(unittest.TestCase):
    def test_gaits_clean(self):
        boyan, baba, ded = cast()
        for fig, g in ((boyan, G.Gait()), (baba, G.OLD), (ded, G.TIRED), (boyan, G.BRISK)):
            chk = Checker()
            for i in range(60):
                t = i / 24
                chk.frame(t, {fig.name: (fig, fig.solve(G.walk(fig.rig, t, g=g)), None)})
            self.assertEqual(chk.report(), "", f"{fig.name}: {chk.report()}")

    def test_moves_forward_along_heading(self):
        fig = cast()[0]
        p0 = fig.solve(G.walk(fig.rig, 0.0, heading=90)).p["pelvis"]
        p1 = fig.solve(G.walk(fig.rig, 1.0, heading=90)).p["pelvis"]
        d = p1 - p0
        # heading 90 — фигура смотрит на −x (rz(90)·Y = −X)
        self.assertLess(d[0], -80)
        self.assertLess(abs(d[1]), 5)

    def _run(self, fig, w, extra=0.5):
        chk = Checker()
        sk = None
        n = int((w.t_end + extra) * 24) + 1
        for i in range(n):
            t = i / 24
            sk = fig.solve(w.pose(t))
            chk.frame(t, {fig.name: (fig, sk, None)})
        self.assertEqual(chk.report(), "", f"{fig.name}: {chk.report()}")
        return sk

    def test_path_curve_stop_and_face(self):
        boyan, baba, _ = cast()
        w = G.go(boyan.rig, [(0, 0), (60, 120), (220, 200), (300, 330)], t0=0.5, face=-90)
        # до t0 стоит у начала, после t_end — стоит в конце лицом к face
        a, b = w.pose(0.0), w.pose(0.5)
        self.assertLess(np.abs(np.subtract(a.root, b.root)).max(), 1e-9)
        sk = self._run(boyan, w)
        p = sk.p["pelvis"]
        self.assertLess(np.hypot(p[0] - 300, p[1] - 330), 4)
        e1, e2 = w.pose(w.t_end), w.pose(w.t_end + 1)
        self.assertAlmostEqual(e1.heading, -90, delta=0.5)
        self.assertLess(np.abs(np.subtract(e1.root, e2.root)).max(), 1e-6)
        for n in "rl":
            self.assertEqual(e2.plant[n].heel, 0.0)
        # старуха поворачивает на месте, потом идёт с поворотом на углу
        w = G.go(baba.rig, [(0, 0), (0, 150), (-120, 180)], t0=0.3, g=G.OLD, start_heading=90)
        self._run(baba, w)

    def test_turn_in_place(self):
        boyan = cast()[0]
        w = G.turn(boyan.rig, (10, 20), 0, 170, t0=0.2)
        sk = self._run(boyan, w)
        self.assertLess(np.hypot(*(sk.p["pelvis"][:2] - (10, 20))), 3)
        self.assertAlmostEqual(w.pose(w.t_end).heading, 170, delta=0.5)
        self.assertLess(w.t_end - 0.2, 4.5)

    def test_short_step(self):
        ded = cast()[2]
        self._run(ded, G.go(ded.rig, [(0, 0), (0, 45)], g=G.TIRED))


if __name__ == "__main__":
    unittest.main()
