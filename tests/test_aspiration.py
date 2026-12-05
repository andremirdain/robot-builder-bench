"""Offline contract tests for the kinematic aspiration benchmark."""
import unittest
from pathlib import Path
from types import SimpleNamespace

from wetlab_bench.aspiration import AspirationCell, DT, FLOW_ML_S, Media, run
from wetlab_bench.aspiration_scene import rotate_y
from wetlab_bench.aspiration_scripted import Reference
from wetlab_bench.episode import FilePolicy


class TestMedia(unittest.TestCase):
    @staticmethod
    def probe(x, tilt, suction=True, held='pipette'):
        # The inlet has the same floor-relative clearance at either edge.
        local = (x, 0.0, 0.0012)
        return {
            'dish_tilt_deg': tilt, 'dish_pos': (0., 0., 0.),
            'tip_local': local, 'tip_pos': rotate_y(local, tilt),
            'suction': suction, 'right_held': held,
        }

    def test_air_at_high_edge_and_media_at_low_edge(self):
        for tilt, low_x in [(8, .0415), (-8, -.0415)]:
            with self.subTest(tilt=tilt):
                media = Media(0)
                media.step(self.probe(-low_x, tilt), DT)
                self.assertEqual(media.waste, 0.)
                media.step(self.probe(low_x, tilt, suction=False), DT)
                media.step(self.probe(low_x, tilt, held=None), DT)
                self.assertEqual(media.waste, 0.)
                media.step(self.probe(low_x, tilt), DT)
                self.assertAlmostEqual(media.waste, FLOW_ML_S * DT)
                self.assertEqual(media.spilled, 0.)

    def test_volume_balance_after_overflow_pumping_and_dry_inlet(self):
        media = Media(0)
        for tilt, ticks in [(45, 2), (8, 200)]:
            for _ in range(ticks):
                media.step(self.probe(.0415, tilt), DT)
                self.assertAlmostEqual(media.initial, media.remaining + media.spilled + media.waste)
                self.assertGreaterEqual(media.remaining, 0.)
        self.assertGreater(media.spilled, 0.)
        self.assertGreater(media.waste, 0.)
        final_volume = media.waste
        media.step(self.probe(.0415, 8), DT)
        self.assertEqual(media.waste, final_volume)


class TestAspirationTask(unittest.TestCase):
    def test_seeded_start_is_reproducible_and_varies(self):
        def start(seed):
            observation = AspirationCell(seed).start()
            return observation['dish_pos'], observation['liquid']['initial_ml']

        p1, v1 = start(5)
        self.assertEqual((p1, v1), start(5))
        p2, v2 = start(1003)
        self.assertNotEqual(p1, p2)
        self.assertNotEqual(v1, v2)

    def test_reference_through_the_external_file_policy_interface(self):
        path = Path(__file__).resolve().parents[1] / 'wetlab_bench' / 'aspiration_scripted.py'
        policy = FilePolicy(path)
        for seed in (0, 1003):
            with self.subTest(seed=seed):
                scored = run(policy, seed)
                self.assertTrue(scored['passed'], scored['failures'])
                self.assertEqual(scored['measured'], run(Reference(), seed)['measured'])

    def test_noop_and_invalid_controllers_fail(self):
        finished = run(SimpleNamespace(act=lambda obs: None))
        self.assertFalse(finished['passed'])
        self.assertEqual(finished['ended'], 'policy_finished')
        self.assertIn('handling', finished['broken'])
        self.assertIn('transfer', finished['broken'])
        self.assertEqual(finished['measured']['waste_ml'], 0.)
        malformed = run(SimpleNamespace(act=lambda obs: {'suction': 1}))
        self.assertFalse(malformed['passed'])
        self.assertEqual(malformed['ended'], 'policy_error')
        self.assertIn('suction', malformed['error'])

    def test_measured_events_decide_scores_independently_of_variant_label(self):
        # The runner gets the same arbitrary label for every controller.
        for seed in (0, 3, 1003):
            with self.subTest(seed=seed):
                def evaluate(reference_variant):
                    return run(Reference(reference_variant), seed, variant='external')

                passed = evaluate('pass')
                self.assertTrue(passed['passed'], passed['failures'])
                for variant, broken in [('scrape', 'floor'), ('tip_contact', 'tool_contact')]:
                    with self.subTest(variant=variant):
                        failed = evaluate(variant)
                        self.assertFalse(failed['passed'])
                        self.assertEqual(failed['broken'], [broken])
                        self.assertAlmostEqual(passed['measured']['waste_ml'],
                                               failed['measured']['waste_ml'])
                        self.assertGreater(failed['failures'][0]['t'], 0.)
                        if variant == 'scrape':
                            self.assertGreater(failed['measured']['max_scrape_mm'], 20.)
                overtilted = evaluate('spill')
                self.assertFalse(overtilted['passed'])
                self.assertIn('spill', overtilted['broken'])
                self.assertIn('transfer', overtilted['broken'])
                self.assertGreater(overtilted['measured']['spilled_ml'], 0.)
                self.assertLess(overtilted['measured']['waste_ml'], passed['measured']['waste_ml'])

    def test_stationary_edge_touch_and_interior_contact_are_distinct(self):
        cell = AspirationCell(0)
        obs = cell.start()
        obs.update(tip_contacts=['floor'], dish_tilt_deg=8., tip_local=(.0415, 0., .0004))
        for _ in range(10):
            cell.monitor(obs)
        self.assertNotIn('floor', cell.events)
        self.assertEqual(cell.max_drag, 0.)
        # Lift off before the next contact, avoiding any continuous drag.
        cell.monitor({**obs, 'tip_contacts': []})
        cell.monitor({**obs, 'tip_local': (.012, 0., .0004)})
        self.assertIn('floor', cell.events)
        self.assertEqual(cell.max_drag, 0.)


if __name__ == '__main__':
    unittest.main()
