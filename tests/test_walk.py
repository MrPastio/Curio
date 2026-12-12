import unittest
from math import dist

from curio.walk import Walk


class Walking(unittest.TestCase):
    def test_lengths_and_ground(self):
        for step in (35, 60, 64):
            walk = Walk(step)
            for i in range(-100, 300):
                leg = walk.side(i / 100, 1)
                for a, b, n in (
                    (leg.hip, leg.knee, 44),
                    (leg.knee, leg.ankle, 44),
                    (leg.shoulder, leg.elbow, 31),
                    (leg.elbow, leg.wrist, 26),
                ):
                    self.assertAlmostEqual(dist(a, b), n)
                self.assertGreaterEqual(min(leg.sole(-7)[2], leg.sole(16)[2]), -1e-10)

    def test_toe_stays_put_until_push_off(self):
        walk = Walk()
        for i in range(-3, 6):
            s = 1 if i % 2 else -1
            x, z, y = walk.print_at(i)
            for j in range(118):
                limb = walk.side(i + j * 0.01, s)
                self.assertAlmostEqual(dist(limb.sole(16), (x, z + 16, y)), 0)
            self.assertLess(walk.side(i, s).wrist[1], walk.side(i, -s).wrist[1])
            self.assertGreater(walk.side(i + 1.5, s).sole(-7)[2], 15)

    def test_no_pop_at_boundary(self):
        for s in (-1, 1):
            for u in (-1, 0, 1, 2):
                a = Walk().side(u - 1e-6, s)
                b = Walk().side(u + 1e-6, s)
                for name in ("ankle", "hip", "knee", "wrist", "elbow", "shoulder"):
                    self.assertLess(dist(getattr(a, name), getattr(b, name)), 0.001)
