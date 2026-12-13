"""Поле предмета для хвата и ткани."""
import unittest

import numpy as np

from curio.figure import fabric, hand, props
from curio.figure.geom import rx, rz


class Contact(unittest.TestCase):
    def test_native_and_callback(self):
        for side in ('r', 'l'):
            model = hand.Hand(side=side)
            for cls in (props.Bundle, props.Cup, props.Phone, props.Bench):
                obj = cls('object', at=(1., 4., 7.), R=rx(21) @ rz(-32))
                wrist, rotation = model.palm_on(obj.to((0., 0., 1.)), obj.R[:, 2], obj.R[:, 1])
                def callback(points):
                    return obj.sdf(points)
                for pose in (hand.fist(), hand.flat()):
                    native = model.grasp(pose, wrist, rotation, obj.sdf, step=4, limit=65)
                    self.assertEqual(native, model.grasp(pose, wrist, rotation, callback, step=4, limit=65))

    def test_moving_shape_and_gradient(self):
        obj = props.Bundle('moving', size=(3., 2., 1.), R=rz(35))
        field = fabric.Sdf(obj.sdf)
        samples = np.random.default_rng(42).normal(size=(3, 32)).T
        for offset in (0., 2., 9.):
            obj.at = (offset, 0., 0.)
            def reference(points):
                return np.linalg.norm(obj.local(points) / obj.size, axis=1) - 1
            for actual, expected in zip(field.depth(samples), fabric.Sdf(reference).depth(samples)):
                np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_custom_field_and_subset(self):
        model = hand.Hand()
        grip = hand.flat()
        def outside(points):
            return np.full(len(points), 100.)
        out = model.grasp(grip, np.zeros(3), np.eye(3), outside, fingers=['index'], thumb=False, limit=23)
        self.assertEqual(out.f('index')[:3], (23., 23., 23.))
        self.assertEqual(out.thumb, grip.thumb)
        self.assertEqual(out.f('middle'), grip.f('middle'))
        def broken(points):
            raise RuntimeError('custom field')
        with self.assertRaisesRegex(RuntimeError, 'custom field'):
            model.grasp(grip, np.zeros(3), np.eye(3), broken)
