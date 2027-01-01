"""Плоть: мышцы держат объём, кожа без швов и дыр, кромки одежды ровные."""

import unittest

import numpy as np

from curio.figure import anatomy, body, fitted, head, look, rig
from curio.figure.skin import Sheet


def flexed(build, bend):
    r = rig.Rig(build)
    p = rig.stand(r)
    p.set("elbow.r", bend=bend, twist=60)
    return anatomy.of(build).pose(r.solve(p)), r.solve(p)


def girth(b, sk, zone, a, c, t):
    """Площадь сечения зоны поперёк кости a → c на доле t."""
    d = sk.p[c] - sk.p[a]
    d = d / np.linalg.norm(d)
    u = np.cross(d, (0.0, 1.0, 0.0))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    r = b.radius([zone], sk.p[a] + (sk.p[c] - sk.p[a]) * t, np.outer(np.cos(th), u) + np.outer(np.sin(th), v))
    return 0.5 * float(np.sum(r * np.roll(r, -1)) * np.sin(th[1]))


class Muscles(unittest.TestCase):
    def test_biceps_swells_when_the_elbow_bends(self):
        rest, sk0 = flexed(rig.MAN, 5)
        bent, sk1 = flexed(rig.MAN, 125)
        a, b = (girth(q, s, "arm.r", "shoulder.r", "elbow.r", 0.6) for q, s in ((rest, sk0), (bent, sk1)))
        self.assertGreater(b, 1.1 * a)
        self.assertLess(b, 1.7 * a)

    def test_strength_changes_the_arm_and_not_the_bones(self):
        thin, strong = rig.Build(muscle=0.6), rig.Build(muscle=1.5)
        (a, sa), (b, sb) = flexed(thin, 5), flexed(strong, 5)
        self.assertGreater(girth(b, sb, "arm.r", "shoulder.r", "elbow.r", 0.5), 1.1 * girth(a, sa, "arm.r", "shoulder.r", "elbow.r", 0.5))
        for j in sa.p:
            np.testing.assert_allclose(sa.p[j], sb.p[j], atol=1e-9)

    def test_body_is_symmetric_at_rest(self):
        r = rig.Rig(rig.WOMAN)
        b = anatomy.of(rig.WOMAN).pose(r.solve(anatomy._neutral()))
        for side in ("arm", "leg"):
            q = b.skin(f"{side}.r")[0][::17]
            left = b.field(f"{side}.l", q * (-1.0, 1.0, 1.0))
            self.assertLess(np.abs(left).max(), 0.35)


class Skin(unittest.TestCase):
    POSES = {
        "стоит": {},
        "руки вверх": {"shoulder.r": dict(forward=170, out=10), "shoulder.l": dict(out=150)},
        "бицепс": {"shoulder.r": dict(out=90, twist=-60), "elbow.r": dict(bend=125, twist=60)},
    }

    @classmethod
    def setUpClass(cls):
        cls.made = list(cls._bodies())

    @classmethod
    def _bodies(cls):
        for build in (rig.MAN, rig.GIRL, rig.OLD_WOMAN):
            r = rig.Rig(build)
            for name, angles in cls.POSES.items():
                p = rig.stand(r)
                for j, a in angles.items():
                    p.set(j, **a)
                yield build.name, name, anatomy.of(build).pose(r.solve(p))

    def test_zones_meet_without_gaps(self):
        """Край каждого куска кожи лежит под кожей соседа или на ней: щели в суставе нет."""
        for who, pose, b in self.made:
            for zone in anatomy.ZONES:
                v, n, _, tri = b.skin(zone)
                self.assertGreater(len(tri), 100, (who, pose, zone))
                self.assertTrue(np.isfinite(v).all() and np.isfinite(n).all())
                e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
                u, c = np.unique(e, axis=0, return_counts=True)
                rim = v[np.unique(u[c == 1])]
                if len(rim) == 0:
                    continue
                near = np.min([b.field(z, rim) for z in anatomy.ZONES if z != zone], axis=0)
                self.assertLess(np.quantile(near, 0.98), 0.6, (who, pose, zone))

    def test_no_specks(self):
        """Кожа зоны — один кусок: отколовшихся крошек и пузырей внутри нет."""
        for who, pose, b in self.made:
            for zone in anatomy.ZONES:
                v, _, _, tri = b.skin(zone)
                piece = np.arange(len(v))
                while True:  # каждому треугольнику — наименьший номер его вершин, пока меняется
                    low = piece[tri].min(axis=1)
                    new = piece.copy()
                    np.minimum.at(new, tri.ravel(), np.repeat(low, 3))
                    new = new[new]
                    if (new == piece).all():
                        break
                    piece = new
                sizes = np.sort(np.unique(piece[np.unique(tri)], return_counts=True)[1])[::-1]
                self.assertLess(sizes[1:].sum(), 0.02 * sizes[0] + 1, (who, pose, zone, sizes[:4]))

    def test_cut_leaves_an_even_edge(self):
        b = anatomy.of(rig.MAN).pose(rig.Rig(rig.MAN).solve(anatomy._neutral()))
        base = Sheet(*b.skin("trunk"))
        piece, edge = base.cut(base.v[:, 2] - 110.0)
        self.assertGreater(piece.v[np.unique(piece.tri)][:, 2].min(), 110 - 1e-6)
        np.testing.assert_allclose(piece.v[edge][..., 2], 110.0, atol=1e-6)

    def test_measures_grow_with_the_belly(self):
        slim, full = (anatomy.measures(rig.Build(fat=f)) for f in (0.0, 0.9))
        waist = lambda m: max(row[2] for row in m["torso"] if row[0] == "spine")  # noqa: E731
        self.assertGreater(waist(full), 1.03 * waist(slim))


class Clothes(unittest.TestCase):
    def test_fitted_garments_cover_the_same_flesh(self):
        for kind in ("tank", "tee", "long", "crop", "briefs", "shorts", "leggings"):
            fig = body.Figure(rig.WOMAN, look.SKIN_WARM, "w", head=head.HeadStyle(look.SKIN_WARM, look.HAIR_DARK, "bun"),
                              garments=[fitted.Fitted("g", fitted.BRICK, kind=kind)])
            sk = fig.solve(rig.stand(fig.rig))
            pieces = [s for s in fig.surfaces(sk) if s.name.startswith("w.g.")]
            self.assertTrue(pieces, kind)
            flesh = anatomy.body_of(sk)
            for s in pieces:
                v = s.mesh.v[np.unique(s.mesh.tri)]
                # Кусок сидит на своей зоне: не проваливается в неё и лежит на ней, а не висит в воздухе.
                # Над впадинами торса ткань натянута и отходит от кожи — но не дальше ладони.
                top = 5.0 if s.name.endswith(".body") else 1.6
                off = [np.quantile(flesh.field(z, v), (0.02, 0.5, 0.98)) for z in anatomy.ZONES]
                self.assertTrue(any(a > -0.6 and m < 0.8 and b < top for a, m, b in off), (kind, s.name))


if __name__ == "__main__":
    unittest.main()
