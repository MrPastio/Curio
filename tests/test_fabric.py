"""Геометрия сечений и свободная ткань на границе Python и Rust."""
import unittest

import numpy as np

from curio import _native
from curio.figure import fabric, volume


class Fabric(unittest.TestCase):
    def test_strided_tube_and_empty_query(self):
        centers = np.array([[0., 0., 0.], [0., 0., 4.]])
        tube = fabric.Tube(centers, np.tile([1, 0, 0], (2, 1)), np.tile([0, 1, 0], (2, 1)),
                           np.ones((2, 8))[:, ::2], cap=(False, True))
        points = np.array([[0., 1., 1.], [0., 0., 0.], [2., 2., -1.]]).T
        depth, normal = tube.depth(points)
        np.testing.assert_array_equal(depth, [1, 0, -np.inf])
        np.testing.assert_array_equal(normal[:2], [[1, 0, 0], [1, 0, 0]])
        self.assertEqual(tube.depth([])[1].shape, (0, 3))

    def test_sheet_edges_and_friction(self):
        base = np.zeros((1, 4, 3))
        pushed = base.copy()
        pushed[0, 0, 2] = 2
        hit = np.array([[True, False, False, False]])
        prev = base.copy()
        prev[:, :, 0] = -1
        for sheet in (True, False):
            out = _native.cloth_contact(base, pushed, hit, sheet, 0.5, (prev, 0.25))
            np.testing.assert_array_equal(out[0, :, 2], [2, 0.5, 0, 0 if sheet else 0.5])
            np.testing.assert_array_equal(out[0, :, 0], [-0.25, -0.25, 0, 0 if sheet else -0.25])
        self.assertEqual(pushed.sum(), 2)

    def test_hang_keeps_top_and_clears_floor(self):
        x = np.zeros((4, 5, 3))
        x[:, :, 0] = np.arange(5)
        x[:, :, 2] = np.arange(2, -2, -1)[:, None]
        out = fabric.hang(x, [1, 1, 1], [fabric.Floor()], hoop=[1, 1, 1], sheet=True)
        np.testing.assert_array_equal(out[0], x[0])
        self.assertGreaterEqual(out[1:, :, 2].min(), 0.35 - 1e-12)
        self.assertEqual(x[-1, 0, 2], -1)

    def test_spline_preserves_sections(self):
        chain = [volume.section([0, 0, z], [0, 0, 1], [1, 0, 0], 1) for z in (0, 2, 4)]
        samples = volume.densify(chain, 4)
        self.assertEqual(len(samples), 9)
        for i, original in enumerate(chain):
            self.assertIs(samples[4 * i], original)
        np.testing.assert_array_equal(samples[2].c, [0, 0, 0.875])

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            volume.mesh_normals(np.zeros((3, 5, 2)))
        with self.assertRaises(ValueError):
            fabric.hang(np.zeros((3, 5, 3)), [1], [])
        with self.assertRaises(ValueError):
            fabric.hoop_limit(np.zeros((4, 2)), 1.0)


class ArrayLayout(unittest.TestCase):
    def test_blur_transposed(self):
        image = np.arange(20, dtype=np.float32).reshape(4, 5).T
        np.testing.assert_array_equal(_native.blur(image, 1.), _native.blur(image.copy(), 1.))

    def test_mesh_columns(self):
        uv = np.array([[0., 0.], [4., 0.], [4., 4.], [0., 4.]])
        tri = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        d = np.arange(4, dtype=float) + 1
        normal = np.eye(4, 3)

        def draw(points, triangles, normals):
            return _native.rasterize([(points, d, normals, triangles)], (0., 0., 1., 5, 5), True)

        ref = draw(uv, tri, normal)
        for actual, expected in zip(draw(*map(np.asfortranarray, (uv, tri, normal))), ref):
            np.testing.assert_array_equal(actual, expected)
        with self.assertRaises(ValueError):
            draw(uv, tri, normal[:-1])
