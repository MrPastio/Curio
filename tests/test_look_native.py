"""Заливки, отсечение и мазки фигуры в ядре совпадают с путями cairocffi до бита."""

import unittest

import cairocffi as cr
import numpy as np
import shapely
from curio.brush import Leaf, grad
from curio.figure import look
from curio.ink import stroke_poly
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
)


def _ref_fill(leaf, geom, col, a=1.0, rule=cr.FILL_RULE_EVEN_ODD):
    """Прежняя заливка: путь точка за точкой через cairocffi."""
    c = leaf.c
    c.save()
    c.set_fill_rule(rule)
    def flat(g):
        if g.geom_type == "Polygon":
            yield g
        elif hasattr(g, "geoms"):
            for x in g.geoms:
                yield from flat(x)

    for g in flat(geom):
        for ring in [g.exterior, *g.interiors]:
            xy = np.asarray(ring.coords)
            c.move_to(*xy[0])
            for p in xy[1:]:
                c.line_to(*p)
            c.close_path()
    leaf.pigment(col, a)
    c.fill()
    c.restore()


def _donut(x, y, r):
    return Point(x, y).buffer(r).difference(Point(x + 1.5, y).buffer(r / 2.5))


class LookNative(unittest.TestCase):
    def geoms(self):
        a = _donut(30, 30, 18)
        b = Polygon([(50, 5), (90, 12), (70, 50)])
        return [
            a,
            MultiPolygon([a, b]),
            GeometryCollection([b, LineString([(0, 0), (90, 60)]), MultiPolygon([_donut(70, 40, 9)])]),
        ]

    def test_fill_matches_point_by_point_path(self):
        for g in self.geoms():
            for col in ("c86432", grad(0, 0, 90, 60, "ff0000", "0000ff80")):
                new, old = Leaf(96, 64), Leaf(96, 64)
                with new.at(3, 2, 1.1, 0.05), old.at(3, 2, 1.1, 0.05):
                    look.fill(new, g, col, 0.7)
                    _ref_fill(old, g, col, 0.7)
                np.testing.assert_array_equal(new.px, old.px)
                self.assertTrue(new.px[..., 3].any())

    def test_empty_geometry_draws_nothing_and_clips_everything(self):
        leaf = Leaf(16, 16)
        look.fill(leaf, Polygon(), "ffffff")
        look.fill(leaf, GeometryCollection([LineString([(0, 0), (9, 9)])]), "ffffff")
        with look.clip(leaf, Polygon()):
            leaf.shape("M0 0 H16 V16 H0Z", "ffffff")
        self.assertFalse(leaf.px.any())

    def test_clip_matches_cairocffi_clip(self):
        g = self.geoms()[1]
        new, old = Leaf(96, 64), Leaf(96, 64)
        with look.clip(new, g):
            new.shape("M0 0 H96 V64 H0Z", "3366aa")
        c = old.c
        c.save()
        c.set_fill_rule(cr.FILL_RULE_EVEN_ODD)
        for p in shapely.get_parts(g):
            for ring in [p.exterior, *p.interiors]:
                xy = np.asarray(ring.coords)
                c.move_to(*xy[0])
                for q in xy[1:]:
                    c.line_to(*q)
                c.close_path()
        c.clip()
        c.set_fill_rule(cr.FILL_RULE_WINDING)
        old.shape("M0 0 H96 V64 H0Z", "3366aa")
        c.restore()
        np.testing.assert_array_equal(new.px, old.px)
        # Стек восстановлен: после выхода рисование не ограничено.
        new.shape("M0 0 H4 V4 H0Z", "ffffff")
        self.assertEqual(new.px[1, 1, 3], 255)

    def test_brush_line_matches_stroke_poly_fill(self):
        pts = np.c_[np.linspace(5, 85, 40), 30 + 18 * np.sin(np.linspace(0, 5, 40))]
        t = np.linspace(0, 1, len(pts))
        pw = 0.6 + 0.8 * np.abs(np.sin(7 * t))
        for closed in (False, True):
            new, old = Leaf(96, 64), Leaf(96, 64)
            look.brush_line(new, pts, "1d1830", 4.5, 0.9, prof=(t, pw), closed=closed, tin=0.1, tout=0.2)
            v = stroke_poly(pts, 4.5, tin=0.1, tout=0.2, wmin=0.25, prof=lambda x: float(np.interp(x, t, pw)),
                            cap=False, closed=closed)
            c = old.c
            c.save()
            c.set_fill_rule(cr.FILL_RULE_WINDING)
            for poly in v:
                c.move_to(*poly[0])
                for p in poly[1:]:
                    c.line_to(*p)
                c.close_path()
            old.pigment("1d1830", 0.9)
            c.fill()
            c.restore()
            np.testing.assert_array_equal(new.px, old.px)
            self.assertTrue(new.px[..., 3].any())

    def test_prof_table_equals_interp_callable(self):
        pts = np.c_[np.linspace(0, 60, 25), np.linspace(0, 20, 25) ** 1.2]
        t = np.linspace(0, 1, 7)
        w = np.array([0.2, 1.4, 0.9, 1.7, 0.5, 1.1, 0.3])
        a = stroke_poly(pts, 6, prof=(t, w))
        b = stroke_poly(pts, 6, prof=lambda x: float(np.interp(x, t, w)))
        self.assertEqual(len(a), len(b))
        for p, q in zip(a, b):
            np.testing.assert_array_equal(p, q)

    def test_prof_errors(self):
        leaf = Leaf(32, 32)
        pts = [(2, 2), (30, 30)]
        with self.assertRaises(ValueError):
            leaf._n.stroke(pts, 3, "ffffff", 1, 0.1, 0.1, 0.2, ([0, 1], [1]), False, False)

        def boom(_):
            raise ZeroDivisionError

        with self.assertRaises(ZeroDivisionError):
            look.brush_line(leaf, pts, "ffffff", 3, prof=boom)
        self.assertFalse(leaf.px.any())


if __name__ == "__main__":
    unittest.main()
