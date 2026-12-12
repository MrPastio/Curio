"""Регрессии листа Cairo и сборки слоёв."""

import unittest

import numpy as np

from curio.brush import Leaf, grad, over, pan

BOX = "M0 0 H8 V8 H0Z"


class Brush(unittest.TestCase):
    def test_stack_restored_even_on_exception(self):
        b = Leaf(12, 12)
        with self.assertRaises(RuntimeError), b.at(4, 4, 0.5), b.clip(BOX):
            b.shape(BOX, "ff0000")
            raise RuntimeError()
        b.shape("M0 0 H3 V3 H0Z", "00ff00")
        self.assertEqual(tuple(b.px[0, 0]), (0, 255, 0, 255))
        self.assertEqual(tuple(b.px[5, 5]), (0, 0, 255, 255))
        self.assertFalse(b.px[9, 9].any())

    def test_composite_matches_cairo_over_transparent(self):
        back = Leaf(8, 8)
        front = Leaf(8, 8)
        back.shape(BOX, "ff0000", 0.5)
        front.shape(BOX, "0000ff", 0.5)
        result = Leaf(base=back.px)
        result.stamp(front)
        np.testing.assert_array_equal(over(back.px, front.px), result.px)
        self.assertEqual(tuple(result.px[4, 4]), (128, 0, 64, 192))
        self.assertEqual(back.px[4, 4, 3], 128)

    def test_gradient_and_camera(self):
        b = Leaf(8, 8)
        g = grad(0, 0, 8, 0, "ff000000", (0.5, "ff0000"), "0000ff")
        b.shape(BOX, g, 0.5)
        self.assertGreater(b.px[2, 3, 3], b.px[2, 0, 3])
        self.assertEqual(b.px[2, 6, 3], 128)
        self.assertGreater(b.px[2, 7, 0], b.px[2, 7, 2])
        np.testing.assert_array_equal(pan(b.px, 4, 4, 1, size=(4, 4)), b.px[2:6, 2:6])
        with self.assertRaises(ValueError):
            Leaf(base=b.px[:, :, :3])

    def test_stamp_uses_local_transform(self):
        b = Leaf(32, 32)
        src = Leaf(8, 8)
        src.ink("M0 4 H8", "ffffff", 4)
        with b.at(4, 4, 2):
            b.stamp(src, 2, 2, 0.5)
        self.assertGreater(b.px[16, 16, 3], 100)
        self.assertLessEqual(b.px[:, :, 3].max(), 128)
        self.assertFalse(b.px[:6].any())

    def test_letters(self):
        a, b = Leaf(300, 90), Leaf(300, 90)
        a.sign(150, 45, 36, "ffffff")
        b.label("MrPastio", 150, 45, 36, "ffffff", font="Caveat[wght].ttf")
        np.testing.assert_array_equal(a.px, b.px)
        b.label("Продава се", 150, 45, 30, "ffffff")
        self.assertGreater(b.px.sum(), a.px.sum())
