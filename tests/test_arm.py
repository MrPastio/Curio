from math import cos, dist, sin
from unittest import TestCase

from curio.arm import Arm, wrist_at


class ArmTest(TestCase):
    def test_lengths_and_axes(self):
        for bend in (-1, 1):
            limb = Arm.reach((30, 8), (61, 8), 22, 18, bend)
            self.assertGreater((limb.elbow[1] - 8) * bend, 0)
            for (p, a, d), length, end in zip(
                limb.axes(), (22, 18), (limb.elbow, limb.wrist)
            ):
                self.assertAlmostEqual(d, length)
                self.assertAlmostEqual(
                    dist(end, (p[0] - d * sin(a), p[1] + d * cos(a))), 0
                )

    def test_contact(self):
        for mirror in (-1, 1):
            for a in (0, 0.1, -2.2):
                x, y = wrist_at((7, 18), (60, 10), a, 0.5, mirror)
                self.assertAlmostEqual(x + mirror * 30 * cos(a) - 5 * sin(a), 7)
                self.assertAlmostEqual(y + mirror * 30 * sin(a) + 5 * cos(a), 18)

    def test_limit(self):
        for length in (0, 1, 13):
            with self.assertRaises(ValueError):
                Arm.reach((0, 0), (length, 0), 5, 7)
        self.assertEqual(Arm.reach((0, 0), (12, 0), 5, 7).elbow, (5, 0))
