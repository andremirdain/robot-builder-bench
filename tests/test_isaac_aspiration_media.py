"""Offline model acceptance checks, with a separate native USD integration check."""
import importlib.util
import math
import unittest

from wetlab_arena.tasks.aspiration_media import ML, Media, UsdMedia
from wetlab_arena.tasks.aspiration_contacts import (
    SPEC, TIP_RADIUS_M, at_distal_tip, dish_contact_surface, mouth_intersects_lid_top,
)


def mesh_ml(model):
    """Independently integrate depth over projected triangles of the top face."""
    points, counts, _ = model.mesh()
    if not points:
        return 0.
    first = points[0]
    volume = 0.
    for i in range(1, counts[0]-1):
        p, q = points[i], points[i+1]
        area = abs((p[0]-first[0])*(q[1]-first[1]) - (p[1]-first[1])*(q[0]-first[0]))/2
        volume += area * (first[2]+p[2]+q[2])/3
    return volume/ML


class AspirationMediaTests(unittest.TestCase):
    def test_lid_contact_requires_intersection_with_measured_top(self):
        z = SPEC.lid_height_m
        upright = (0., 0., 1.)
        self.assertTrue(mouth_intersects_lid_top((0., 0., z), upright))
        self.assertFalse(mouth_intersects_lid_top((0., 0., z + .00001), upright))
        self.assertFalse(mouth_intersects_lid_top((0., 0., z - 2*SPEC.lid_top_m), upright))
        self.assertFalse(mouth_intersects_lid_top((SPEC.lid_outer_radius_m + .001, 0., z), upright))
        # A tilted circular opening contacts first at its lowest edge.
        self.assertTrue(mouth_intersects_lid_top((0., 0., z + TIP_RADIUS_M*.49), (.5, 0., math.sqrt(.75))))
        self.assertFalse(mouth_intersects_lid_top((0., 0., z + TIP_RADIUS_M*.51), (.5, 0., math.sqrt(.75))))
        media = Media(initial_ml=0.)
        media.step(.02, 0., (0., 0., .10), False)
        self.assertEqual(media.report()['broken'], [])
        media.step(.02, 0., (0., 0., .10), False, contacts=['lid'])
        self.assertEqual(media.report()['broken'], ['tool_contact'])

    def test_native_contact_location_excludes_pipette_shaft(self):
        self.assertTrue(at_distal_tip((TIP_RADIUS_M, 0., .0002)))
        self.assertFalse(at_distal_tip((TIP_RADIUS_M, 0., .003)))
        self.assertFalse(at_distal_tip((.003, 0., 0.)))

    def test_measured_mouth_at_inner_facet_is_distinct_from_outer_face_and_top(self):
        # Mouth measured on the RTX run at t=18.11 s; its radius cleared the
        # actual inner facet by only 16 microns after accounting for the glass.
        mouth = (.0380800875, -.0164322792, .0077712885)
        angle = math.radians(-22.5)
        normal = (math.cos(angle), math.sin(angle), 0.)
        def point(distance, z):
            return (distance * normal[0], distance * normal[1], z)
        inner = SPEC.inner_radius_m * math.cos(math.radians(7.5))
        outer = SPEC.base_outer_radius_m * math.cos(math.radians(7.5))
        for collider in (None, 'wall'):
            self.assertEqual(dish_contact_surface(point(inner-.00012, mouth[2]), mouth, normal, collider), 'wall')
            self.assertEqual(dish_contact_surface(point(outer-.00012, mouth[2]),
                             point(outer + TIP_RADIUS_M, mouth[2]), normal, collider), 'dish exterior')
            top = point((inner+outer)/2 - .00010, SPEC.wall_inner_height_m)
            self.assertEqual(dish_contact_surface(top, top, (0,0,1), collider), 'dish exterior')

    def test_floor_underside_and_gripping_tab_stay_distinct(self):
        for collider in (None, 'floor'):
            self.assertEqual(dish_contact_surface((.040,0.,-.0001), (.040,0.,.0001), (0,0,1), collider), 'floor')
            bottom = (.040,0.,-SPEC.base_floor_m)
            self.assertEqual(dish_contact_surface(bottom, bottom, (0,0,-1), collider), 'dish underside')
        self.assertEqual(dish_contact_surface((-.0421,.003,.0056), (-.0414,.003,.0056), (1,0,0)), 'dish exterior')

    def test_seeded_initial_fill_and_level_surface(self):
        a, b = Media(seed=4), Media(seed=4)
        self.assertEqual(a.initial_ml, b.initial_ml)
        self.assertNotEqual(a.initial_ml, Media(seed=5).initial_ml)
        self.assertTrue(12 <= a.initial_ml <= 14)
        expected = a.initial_ml*ML / (math.pi*a.radius_m**2)
        self.assertAlmostEqual(a.surface_height_m(), expected)
        self.assertAlmostEqual(mesh_ml(a), a.initial_ml, delta=.02)

    def test_tilted_surface_is_level_in_world_and_mesh_has_the_right_volume(self):
        for angle in (-9, 0, 9):
            for fill in (.01, .8, 12.0):
                media = Media(initial_ml=fill)
                media.step(.01, angle, (0,0,.08), False)
                points, counts, _ = media.mesh()
                theta = math.radians(angle)
                heights = [z*math.cos(theta)-x*math.sin(theta) for x,_,z in points[:counts[0]]]
                self.assertLess(max(heights)-min(heights), 1e-10)
                self.assertAlmostEqual(mesh_ml(media), fill, delta=max(.0008,.005*fill))
                if angle and fill < 1:
                    self.assertTrue(all(x*angle > 0 for x,y,z in points))

    def test_rigid_body_quaternion_controls_cross_slope_and_full_inversion(self):
        model = Media(initial_ml=.20)
        angle = math.radians(11)
        q = math.cos(angle/2), math.sin(angle/2), 0., 0.
        model.step(.01, 0, (0,0,.08), False, dish_quat_wxyz=q)
        points,counts,_ = model.mesh()
        heights = [y*math.sin(angle)+z*math.cos(angle) for x,y,z in points[:counts[0]]]
        self.assertLess(max(heights)-min(heights), 1e-10)
        self.assertTrue(all(y < 0 for x,y,z in points))
        self.assertAlmostEqual(mesh_ml(model),.20,delta=.001)
        model.step(.01, 0, (0,0,.08), False, dish_quat_wxyz=(0.,1.,0.,0.))
        self.assertEqual(model.remaining_ml,0.)
        self.assertAlmostEqual(model.spilled_ml,.20)
        self.assertEqual(model.waste_ml,0.)

    def test_level_residual_is_a_small_puddle_after_a_tilt(self):
        media = Media(initial_ml=.10)
        media.step(.01, 9, (0,0,.08), False)
        media.step(.01, 0, (0,0,.08), False)
        points, counts, _ = media.mesh()
        xs = [p[0] for p in points[:counts[0]]]
        self.assertGreater(min(xs), 0)
        self.assertLess(max(xs)-min(xs), media.radius_m)
        self.assertAlmostEqual(mesh_ml(media), .10, delta=.001)

    def test_dry_tip_and_wrong_edge_cannot_draw_the_last_puddle(self):
        media = Media(initial_ml=.4)
        media.step(.2, 8, (-.042,0,.00055), True)
        media.step(.2, 8, (.042,0,.02), True)
        media.step(.2, 8, (.042,0,.00055), False)
        self.assertEqual(media.waste_ml, 0)
        self.assertAlmostEqual(media.remaining_ml, .4)
        self.assertIn("transfer", media.report()["broken"])

    def test_fully_empties_then_levels_with_no_mesh_and_no_volume_reset(self):
        for angle in (-8, 8):
            media = Media(seed=17)
            point = (math.copysign(media.radius_m-.0015, angle),0,.00055)
            for _ in range(700):
                media.step(.01, angle, point, True)
            self.assertEqual(media.remaining_ml, 0)
            self.assertAlmostEqual(media.waste_ml, media.initial_ml, places=9)
            media.step(.1, 0, (0,0,.08), False)
            self.assertEqual(media.mesh(), ([],[],[]))
            self.assertIsNone(media.surface_height_m())
            self.assertTrue(media.report()["passed"])

    def test_spill_goes_to_spill_and_cannot_be_counted_as_waste(self):
        media = Media(initial_ml=13)
        media.step(.02, 65, (0,0,.08), False)
        self.assertGreater(media.spilled_ml, 1)
        points, _, _ = media.mesh()
        self.assertLessEqual(max(z for x,y,z in points), media.wall_height_m+1e-9)
        self.assertEqual(media.waste_ml, 0)
        self.assertAlmostEqual(media.remaining_ml+media.spilled_ml,13)
        self.assertEqual(set(media.report()["broken"]), {"spill","transfer"})

    def test_contact_checks_use_actual_motion_and_preserve_first_event(self):
        media = Media(initial_ml=0)
        media.step(.1, 8, (.043,0,.0002), False, contacts=["floor"])
        media.step(.1, 8, (.043,0,.0002), False, contacts=["floor"])
        self.assertNotIn("floor", media.report()["broken"])
        media.step(.1, 8, (.039,0,.0002), False, contacts=["floor"])
        first = media.failures["floor"].copy()
        media.step(.1, 8, (.037,0,.0002), False, contacts=["floor"])
        media.step(.1, 8, (0,0,.1), False, contacts=["lid"])
        self.assertEqual(media.failures["floor"], first)
        self.assertEqual(set(media.report()["broken"]), {"floor","tool_contact"})
        self.assertAlmostEqual(media.read()["max_scrape_mm"],6.)

    def test_incomplete_handling_is_observed_before_pumping(self):
        media = Media(initial_ml=1)
        media.step(.1, 8, (.042,0,.00055), True, pipette_held=False)
        self.assertEqual(media.waste_ml, 0)
        self.assertIn("handling", media.report()["broken"])

    def test_emptying_level_dish_or_aspirating_at_center_fails_low_edge_rule(self):
        for angle, x in ((0, .042), (8, 0.)):
            media = Media(initial_ml=12.)
            media.step(.1, angle, (x, 0, .0006), True)
            self.assertGreater(media.waste_ml, 0.)
            self.assertEqual(media.low_edge_ml, 0.)
            self.assertIn("low_edge", media.report()["broken"])

    def test_pump_must_be_off_before_tip_crosses_rim(self):
        for suction_on_withdrawal in (False, True):
            media = Media(initial_ml=.12)
            media.step(.1, 8, (.0425, 0, .00055), True)
            self.assertAlmostEqual(media.low_edge_ml, .12)
            media.step(.02, 8, (.0425, 0, .06), suction_on_withdrawal)
            expected = ["withdrawal"] if suction_on_withdrawal else []
            self.assertEqual(media.report()["broken"], expected)

    def test_wall_contact_is_only_permitted_at_the_low_rim_when_tilted(self):
        media = Media(initial_ml=0.)
        media.step(.02, 8, (.043, 0, .003), False, contacts=["wall"])
        self.assertEqual(media.report()["broken"], [])
        media.step(.02, 8, (-.043, 0, .003), False, contacts=["wall"])
        self.assertEqual(media.report()["broken"], ["tool_contact"])


@unittest.skipUnless(importlib.util.find_spec("pxr"), "OpenUSD Python bindings unavailable")
class NativeMediaMeshTests(unittest.TestCase):
    def test_native_mesh_is_hidden_and_empty_when_dry(self):
        from pxr import Usd, UsdGeom, UsdShade
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage,"/DishFloor")
        model = Media(initial_ml=.35)
        native = UsdMedia(stage,"/DishFloor/Media",model)
        self.assertGreater(len(native.mesh.GetPointsAttr().Get()),0)
        material, _ = UsdShade.MaterialBindingAPI(native.mesh.GetPrim()).ComputeBoundMaterial()
        self.assertTrue(material)
        model.step(1.,8,(.0425,0,.00055),True)
        native.update()
        self.assertEqual(native.mesh.ComputeVisibility(), UsdGeom.Tokens.invisible)
        self.assertEqual(len(native.mesh.GetPointsAttr().Get()),0)
        self.assertEqual(len(native.mesh.GetFaceVertexCountsAttr().Get()),0)
        model.step(.1,0,(0,0,.08),False)
        native.update()
        self.assertEqual(native.mesh.ComputeVisibility(), UsdGeom.Tokens.invisible)
