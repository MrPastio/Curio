"""Регрессии плечевого пояса, рукава, кисти и постановки из ролика curio.figure."""

import unittest

import numpy as np

from curio.figure import body, cloth, demo, hand, look, props, rig, scene
from curio.figure.check import Checker
from curio.figure.geom import rx, ry, rz, v3


class Fingers(unittest.TestCase):
    def test_pinch_is_pad_to_pad_in_world_space(self):
        for build in rig.BUILDS.values():
            for n in rig.SIDES:
                model = hand.Hand(build.height * build.hand, n)
                grip = hand.mix_grip(hand.relaxed(), hand.pinch(), 1)
                geo = model.solve(grip.copy(), (5, -12, 127), rz(76) @ ry(-35))
                self.assertFalse(geo.notes)
                self.assertLess(np.linalg.norm(geo.pad("index") - geo.pad("thumb")), 0.02)
                self.assertLess(geo.fingers["index"][-1].n @ geo.thumb[-1].n, -0.98)

    def test_age_marks_survive_hand_shading(self):
        geo = hand.Hand().solve(hand.relaxed(), (0, 0, 0), np.eye(3))
        for skin, aged in ((look.SKIN_OLD, True), (look.SKIN_WARM, False)):
            for surface in hand.hand_surfaces(geo, skin):
                self.assertEqual(surface.tags["aged"], aged)
                self.assertLess(surface.mat.deep_a, skin.deep_a)

    def test_pads_lie_on_rendered_fingertips(self):
        for side in rig.SIDES:
            geo = hand.Hand(side=side).solve(hand.pinch(), (11, 5, 50), rz(76) @ ry(-35))
            for digit, bones in [*geo.fingers.items(), ("thumb", geo.thumb[1:])]:
                pad = geo.pad(digit)
                distances = [np.linalg.norm(s.c - s.v - pad) for s in hand.finger_chain(bones)]
                self.assertLess(min(distances), 1e-7, digit)

    def test_finger_contours_are_continuous_while_closing(self):
        model = hand.Hand()
        previous = None
        for t in np.linspace(0, 1, 41):
            grip = hand.mix_grip(hand.relaxed(), hand.fist(), t)
            geo = model.solve(grip, (0, 0, 0), np.eye(3))
            contours = np.vstack([s.points() for chain in [*geo.fingers.values(), geo.thumb[1:]]
                                  for s in hand.finger_chain(chain)])
            self.assertTrue(np.isfinite(contours).all())
            if previous is not None:
                self.assertEqual(contours.shape, previous.shape)
                # При 40 шагах сгиба ни одна точка не должна перескакивать на сантиметр.
                self.assertLess(np.linalg.norm(contours - previous, axis=1).max(), 1)
            previous = contours

    def test_cascade_stays_in_range_and_respects_spread(self):
        for amount in np.linspace(0, 1, 21):
            geo = hand.Hand().solve(hand.curl(amount), np.zeros(3), np.eye(3))
            self.assertFalse(geo.notes, geo.notes)
        self.assertEqual(hand.curl(1), hand.fist())
        self.assertGreater(hand.curl(0.5).f("pinky")[0], hand.curl(0.5).f("index")[0])
        self.assertGreater(hand.curl(0, spread=1).f("index")[3], hand.curl(0, spread=0).f("index")[3])

    def test_contact_refinement_and_selected_fingers(self):
        obj = props.Bundle("b", at=(0, 40, 100))
        model = hand.Hand()
        wrist, R = model.palm_on(*obj.side(1), (0, 1, 0))
        base = hand.flat()
        solutions = []
        for step in (1, 8):
            grip = model.grasp(base, wrist, R, obj.sdf, fingers=iter(hand.FINGERS), step=step)
            geo = model.solve(grip, wrist, R)
            solutions.append([geo.pad(n) for n in hand.FINGERS])
            self.assertLess(np.abs(obj.sdf(np.array(solutions[-1]))).max(), 0.2)
        np.testing.assert_allclose(*solutions, atol=0.025)
        self.assertEqual(base, hand.flat())
        with self.assertRaises(ValueError):
            model.grasp(base, wrist, R, obj.sdf, step=0)

    def test_open_hand_no_hole_at_thumb(self):
        actors, _, cam, _ = demo.shot_hand(4.2)
        fig, sk, grips = actors[0]
        geo = fig.hand_geo(sk, "r", grips["r"])
        palm = hand.hand_surfaces(geo, fig.skin)[0]
        proj = scene.solve([palm], cam)[0]
        self.assertEqual(proj.full.geom_type, "Polygon")
        self.assertFalse([p for p in proj.full.interiors if p.length > 10])


class Shoulders(unittest.TestCase):
    def test_shoulder_caps_are_mirrored(self):
        for b in rig.BUILDS.values():
            model = rig.Rig(b)
            sk = model.solve(rig.stand(model))
            centers = np.array([r.sec.c for r in body.rings(sk, "yoke")])
            np.testing.assert_allclose(centers, centers[::-1] * [-1, 1, 1], atol=1e-8)
            self.assertTrue(np.all(np.diff(centers[:, 0]) > 0))

    def test_forward_reach_moves_clavicle_without_stretch(self):
        for b in rig.BUILDS.values():
            model = rig.Rig(b)
            pose = rig.stand(model, heading=64)
            start = model.solve(pose)
            for n in rig.SIDES:
                length = model.upper(n) + model.fore(n)
                goal = start.p[f"shoulder.{n}"] + start.heading_vec * length * 1.025
                pose.reach[n] = rig.Reach(tuple(goal))
            self.assertTrue(any(note[0] == "unreachable" for note in model.solve(pose).notes))
            pose.reach = {n: rig.Reach(g.at, follow=1) for n, g in pose.reach.items()}
            sk = model.solve(pose)
            self.assertFalse(sk.notes)
            for n in rig.SIDES:
                np.testing.assert_allclose(sk.p[f"wrist.{n}"], pose.reach[n].at, atol=1e-8)
                for j in ("shoulder", "elbow", "wrist"):
                    k = f"{j}.{n}"
                    self.assertAlmostEqual(sk.length(rig.PARENT[k], k), model.bone[k])
                self.assertAlmostEqual(sk.angles(f"elbow.{n}")["twist"], 18)

    def test_wrist_limits_are_reported_without_moving_the_target(self):
        model = rig.Rig()
        pose = rig.stand(model)
        point = model.solve(pose).p["shoulder.r"] + v3(0, 34, -22)
        pose.reach["r"] = rig.Reach(tuple(point))
        hand_R = model.solve(pose).R["elbow.r"] @ rx(55)
        pose.reach["r"] = rig.Reach(tuple(point), hand_R)
        sk = model.solve(pose)
        self.assertIn(("wrist_limit", "r", "dev", 55.0), sk.notes)
        np.testing.assert_allclose(sk.R["wrist.r"], hand_R, atol=1e-8)

    def test_lining_meets_edge_of_cuff(self):
        for b in rig.BUILDS.values():
            for puff in (0, 2):
                top = cloth.Top("top", cloth.KNIT_GREEN, rib=True, puff=puff, quilt=6)
                fig = body.Figure(b, look.SKIN_OLD, "test", garments=[top])
                sk = fig.solve(rig.stand(fig.rig))
                for n in rig.SIDES:
                    sleeve, lining = top._sleeve(sk, fig, n)
                    edge = sleeve.chains[-1][-1]  # край манжеты — конец последней детали рукава
                    np.testing.assert_allclose(edge.points(), lining.chains[0][-1].points())
                    self.assertLess(np.linalg.norm(edge.c - sk.p[f"wrist.{n}"]), 1)

    def test_under_sleeve_only_wrist_skin_remains(self):
        for sleeve, minimum in ((0, -0.05), (1.5, 0.36), (1.95, 0.81)):
            top = cloth.Top("sweater", cloth.KNIT_GREEN, sleeve=sleeve)
            fig = body.Figure(rig.OLD_WOMAN, look.SKIN_OLD, "baba", garments=[top])
            pose = rig.stand(fig.rig)
            pose.set("elbow.r", bend=145)
            sk = fig.solve(pose)
            arm = next(s for s in fig.body_surfaces(sk, {}) if s.name.startswith("baba.arm.r"))
            if sleeve == 0:
                self.assertEqual(arm.name, "baba.arm.r")  # голая рука — одна сетка, без шва на локте
                continue
            axis = sk.p["wrist.r"] - sk.p["elbow.r"]
            skin = arm.mesh.v[np.unique(arm.mesh.tri)]
            # Только предплечье: при сгибе 145° плечо лежит рядом, но на нём кожи быть не должно.
            u = (skin - sk.p["elbow.r"]) @ axis / (axis @ axis)
            self.assertEqual(arm.name, "baba.arm.r.fore")
            self.assertGreater(u.min(), minimum - 0.06)
            self.assertLess(u.min(), minimum + 0.06)
            self.assertGreater(u.max(), 0.98)


class DemoMotion(unittest.TestCase):
    def test_contact_and_joint_limits_at_extremes(self):
        for t in (7.5, 8, 8.85, 9.5, 10.6, 11, 13.2, 15, 17.9, 18.6, 19, 26.3, 29.8):
            fn = next(fn for a, b, fn in demo.SHOTS if a <= t < b)
            actors, objects, _, holds = fn(t)
            chk = Checker()
            for fig, sk, grips in actors:
                geos = {n: fig.hand_geo(sk, n, g) for n, g in grips.items()}
                chk.frame(t, {fig.name: (fig, sk, geos)}, objects, holds)
            self.assertFalse(chk.issues, chk.report())

    def test_half_turn_has_no_snap(self):
        mid = demo.lerp_R(ry(12), ry(12) @ rz(180), 0.5)
        self.assertAlmostEqual(np.linalg.det(mid), 1.0)
        self.assertAlmostEqual(np.trace(ry(-12) @ mid), 1.0)

    def test_blink_is_local_to_one_shot(self):
        blink = demo.shot_gasp(19.4)[0][0][0]
        turn = demo.shot_turn(22)[0][0][0]
        self.assertEqual(blink.head.blink, 1)
        self.assertEqual(turn.head.blink, 0)
        self.assertEqual(demo.cast()[1].head.smile, 0)
