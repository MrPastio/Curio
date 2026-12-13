"""Проверки системы фигур (curio.figure). Запуск из папки, где лежит curio:

    python -m unittest curio.tests.test_figure
"""
import unittest

import numpy as np

from curio.figure import body as B
from curio.figure import cloth as C
from curio.figure import hand as HN
from curio.figure import head as HD
from curio.figure import look
from curio.figure import props as P
from curio.figure import rig as RG
from curio.figure import visible
from curio.figure.check import Checker
from curio.figure.geom import orbit, v3
from curio.figure.raster import Mesh, rasterize
from curio.figure.volume import Section, Surface, align, densify


def tube(name, x, y0, y1, r, z=100.0):
    """Горизонтальная трубка вдоль y на высоте z, смещённая по x."""
    ch = [Section(v3(x, y, z), v3(1, 0, 0) * r, v3(0, 0, 1) * r) for y in np.linspace(y0, y1, 5)]
    return Surface(name, [ch], look.SKIN_WARM, name)


class Raster(unittest.TestCase):
    def test_plane_depth_interpolated(self):
        uv = np.array([[0, 0], [10, 0], [0, 10]], float)
        m = Mesh.build(uv, np.array([1.0, 11.0, 21.0]), np.tile([0, 0, -1.0], (3, 1)), np.array([[0, 1, 2]]))
        d, _ = rasterize([m], (0, 0, 1.0, 11, 11))
        self.assertAlmostEqual(d[0, 0], 1.0)
        self.assertAlmostEqual(d[2, 3], 1 + 3 + 4)  # линейно по x и y
        self.assertTrue(np.isinf(d[10, 10]))

    def test_nearest_layer_wins(self):
        uv = np.array([[0, 0], [10, 0], [0, 10]], float)
        near = Mesh.build(uv, np.full(3, 5.0), np.zeros((3, 3)), np.array([[0, 1, 2]]))
        far = Mesh.build(uv, np.full(3, 9.0), np.zeros((3, 3)), np.array([[0, 1, 2]]))
        d, _ = rasterize([far, near], (0, 0, 1.0, 5, 5))
        self.assertAlmostEqual(d[1, 1], 5.0)


class Align(unittest.TestCase):
    def test_flipped_axes_aligned(self):
        ch = [Section(v3(0, 0, z), v3(1, 0, 0) * (-1) ** k, v3(0, 1, 0) * (-1) ** (k // 2)) for k, z in enumerate(range(6))]
        out = align(ch)
        for a, b in zip(out, out[1:]):
            self.assertGreater(np.dot(a.u, b.u), 0)
            self.assertGreater(np.dot(a.v, b.v), 0)
        for a, b in zip(densify(ch, 3), densify(ch, 3)[1:]):
            self.assertGreater(np.dot(a.v, b.v), 0)


class Visibility(unittest.TestCase):
    def test_front_tube_hides_back_tube(self):
        cam = orbit((0, 0, 100), 300, 0, 0, lens=50)
        front = tube("front", 0, 20, 30, 4)  # ближе к камере (камера на +y)
        back = tube("back", 0, -30, -20, 6)
        projs = visible.project([front, back], cam)
        visible.solve(projs)
        f, b = projs
        self.assertAlmostEqual(f.vis.area, f.full.area, delta=f.full.area * 0.01)
        self.assertLess(b.vis.area, b.full.area * 0.9)
        self.assertTrue(b.vis.intersection(f.vis).area < 1.0)

    def test_over_margin(self):
        """Тонкий слой (волосы, ткань) поверх того, на чём лежит, при почти равной глубине."""
        cam = orbit((0, 0, 100), 300, 0, 0, lens=50)
        skin = tube("fig.arm", 0, -10, 10, 5)
        cloth = tube("fig.sleeve", 0, -10, 10, 5.3)
        cloth.over = {"fig.arm": 0.6}
        projs = visible.project([skin, cloth], cam)
        visible.solve(projs)
        self.assertLess(projs[0].vis.area, 1.0)


class Rig(unittest.TestCase):
    def test_stand_and_sit_clean(self):
        for b in (RG.MAN, RG.WOMAN, RG.TEEN, RG.OLD_WOMAN, RG.OLD_MAN, RG.GIRL):
            r = RG.Rig(b)
            for pose in (RG.stand(r), RG.sit(r, 45)):
                sk = r.solve(pose)
                self.assertEqual(sk.notes, [], b.name)
                self.assertAlmostEqual(sk.length("shoulder.r", "elbow.r"), r.upper("r"), 3)

    def test_child_on_high_bench_dangles(self):
        r = RG.Rig(RG.GIRL)
        sk = r.solve(RG.sit(r, 45))
        self.assertEqual(sk.notes, [])
        self.assertGreater(min(sk.p["ankle.r"][2], sk.p["ankle.l"][2]), 2.0)  # ноги висят над полом

    def test_reach_unreachable_is_noted(self):
        r = RG.Rig(RG.MAN)
        pose = RG.stand(r)
        pose.reach["r"] = RG.Reach((300, 0, 150))
        self.assertTrue(any("unreachable" in str(n) for n in r.solve(pose).notes))


class Cloth(unittest.TestCase):
    def fig(self):
        st = HD.HeadStyle(look.SKIN_OLD, look.HAIR_GREY, "bun")
        g = [C.Top("sweater", C.KNIT_GREEN, rib=True), C.Skirt("skirt", C.SKIRT_PLUM), C.Kerchief("k", C.SCARF_RED),
             C.Shoes("v", C.FELT, kind="valenki")]
        return B.Figure(RG.OLD_WOMAN, look.SKIN_OLD, "baba", head=st, garments=g)

    def test_covered_parts_gone(self):
        f = self.fig()
        names = {s.name for s in f.surfaces(f.solve(RG.stand(f.rig)))}
        self.assertNotIn("baba.torso", names)
        self.assertNotIn("baba.hair", names)  # под платком
        self.assertNotIn("baba.foot.r", names)
        self.assertIn("baba.sweater.sleeve.r", names)
        self.assertIn("baba.hand.r.palm", names)

    def test_sleeve_encloses_arm(self):
        f = self.fig()
        sk = f.solve(RG.stand(f.rig))
        arm = B.rings(sk, "arm.r.upper")
        sl = B.rings(sk, "arm.r.upper", ease=1.2)
        for a, s in zip(arm, sl):
            self.assertGreater(np.linalg.norm(s.sec.u), np.linalg.norm(a.sec.u))

    def test_skirt_follows_seated_knees(self):
        f = self.fig()
        sk = f.solve(RG.sit(f.rig, 45))
        sk_surf = [s for s in f.surfaces(sk) if s.name == "baba.skirt"][0]
        hem = sk_surf.chains[0][-1].points()
        front = hem[np.argmax(hem[:, 1])]
        knees = (sk.p["knee.r"] + sk.p["knee.l"]) / 2
        # у сидящей ткань ложится на колени и падает с них: передний край подола впереди колен и ниже них
        self.assertGreater(front[1], knees[1])
        self.assertLess(front[2], knees[2])


    def test_layers_outer_wins(self):
        """При касании закрывает вещь, надетая позже: юбка поверх голенищ, а не наоборот."""
        f = self.fig()
        surfs = {s.name: s for s in f.surfaces(f.solve(RG.stand(f.rig)))}
        skirt, boot = surfs["baba.skirt"], surfs["baba.v.r"]
        self.assertGreater(skirt.over_margin(boot), boot.over_margin(skirt))
        self.assertGreater(surfs["baba.k"].over_margin(surfs["baba.sweater.body"]), 0.0)
        self.assertEqual(surfs["baba.sweater.body"].over_margin(surfs["baba.k"]), 0.0)

    def test_kerchief_edge_smooth(self):
        """Край платка вокруг лица — ровная кривая через узлы сетки, без ступенек по рядам."""
        f = self.fig()
        f.surfaces(f.solve(RG.stand(f.rig)))
        k = next(g for g in f.garments if isinstance(g, C.Kerchief))
        P = f.last_dress.pieces["k"]["head"]
        open_ = np.linalg.norm(P[:, 0] - P[:, k.KA - 1], axis=1) > 1.0  # ряды с вырезом для лица
        i0 = int(np.argmax(open_))
        for col in (0, k.KA - 1):
            e = P[i0:, col]
            seg = np.linalg.norm(np.diff(e, axis=0), axis=1)
            bend = np.linalg.norm(e[2:] - 2 * e[1:-1] + e[:-2], axis=1)
            self.assertLess(float(np.max(bend / np.maximum(seg[1:], 1e-6))), 1.2)

    def test_sleeve_rests_on_torso(self):
        """Ниже подмышки рукав лежит на стане, а не тонет в нём (стан не просвечивает сквозь рукав)."""
        f = self.fig()
        f.surfaces(f.solve(RG.stand(f.rig)))
        ctx = f.last_dress
        body = next(t for t in ctx.tubes["sweater"] if t.name == "sweater.body")
        for n in RG.SIDES:
            P = ctx.pieces["sweater"][f"sleeve_up.{n}"]
            low = P[len(P) // 2:]  # нижняя половина плеча рукава
            pen, _ = body.depth(low.reshape(-1, 3))
            # там, где рука прижата к боку, обе ткани сжаты до тела: допускается толщина ткани
            self.assertLess(float(pen.max()), 1.0)

    def test_cloth_inertia_deterministic_and_smooth(self):
        """Инерция подола зависит только от времени (кадры можно считать в любом порядке) и плавная."""
        from curio.figure import fabric as F

        f = self.fig()
        base = RG.stand(f.rig)

        def pose(t):
            p = RG.stand(f.rig, at=(0, 0), heading=40 * np.sin(2.4 * t))
            return f.solve(p)

        h = F.History(pose, key="test.turn", t0=0.0)
        hem = []
        for t in (1.0, 1.02, 1.04, 1.06, 1.0):
            f.surfaces(pose(t), t=t, history=h)
            hem.append(f.last_dress.pieces["skirt"]["skirt"][-1].mean(axis=0))
        np.testing.assert_allclose(hem[0], hem[-1], atol=1e-9)
        d1 = np.linalg.norm(np.diff(hem[:4], axis=0), axis=1)
        self.assertLess(float(d1.max()), 2.0)
        rest = f.last_dress.rest[("skirt", "skirt")]
        self.assertGreater(float(np.abs(f.last_dress.pieces["skirt"]["skirt"] - rest).max()), 0.0)
        del base


class Grasp(unittest.TestCase):
    def test_fingers_touch_not_enter(self):
        b = P.Bundle("b", at=(0, 30, 100))
        hd = HN.Hand(18.5, "r")
        pt, nr = b.side(-1)
        w, R = hd.palm_on(pt, nr, v3(0, 0, 1))
        g = hd.grasp(HN.fist(), w, R, b.sdf)  # из кулака: сначала разжимается, потом обхватывает
        geo = hd.solve(g, w, R)
        chk = Checker()
        fig = B.Figure(RG.MAN, look.SKIN_WARM)
        sk = fig.solve(RG.stand(fig.rig))
        chk.frame(0.0, {"m": (fig, sk, {"r": geo})}, [b], holds={"m.r": b})
        self.assertFalse([i for i in chk.issues if i.kind in ("penetration", "air_grip")], chk.report())

    def test_air_grip_caught(self):
        b = P.Bundle("b", at=(0, 80, 100))
        fig = B.Figure(RG.MAN, look.SKIN_WARM)
        sk = fig.solve(RG.stand(fig.rig))
        geo = fig.hand_geo(sk, "r", HN.relaxed())
        chk = Checker()
        chk.frame(0.0, {"m": (fig, sk, {"r": geo})}, [b], holds={"m.r": b})
        self.assertTrue(any(i.kind == "air_grip" for i in chk.issues))


class Proportion(unittest.TestCase):
    def test_hand_to_head(self):
        for b in RG.BUILDS.values():
            ratio = b.hand * b.height / b.head_h
            lo, hi = (0.68, 0.95) if b.heads >= 6.5 else (0.56, 0.85)
            self.assertTrue(lo <= ratio <= hi, (b.name, ratio))


if __name__ == "__main__":
    unittest.main()
