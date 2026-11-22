"""Gravity override and subset bookkeeping; no model requests."""
import unittest
from .__main__ import parser
from .settings import batch_selection, experiment_protocol
from .report import rate_table

FIRST9 = 'L1-01 L1-01_variant01 L1-02 L1-02_variant01 L1-03 L1-03_variant01 L1-04 L1-04_variant01 L1-05'.split()

class RunProfileTests(unittest.TestCase):
    def test_gravity_requires_explicit_override(self):
        self.assertIsNone(parser().parse_args(['run']).gravity_compensation)
        self.assertTrue(parser().parse_args(['run', '--gravity-compensation']).gravity_compensation)
        self.assertFalse(parser().parse_args(['run', '--no-gravity-compensation']).gravity_compensation)

    def test_first_nine_selection(self):
        tasks, gravity = batch_selection(FIRST9 + ['L1-05_variant01'], ' '.join(FIRST9), 'on')
        self.assertEqual(tasks, FIRST9)
        self.assertIs(gravity, True)
        self.assertNotIn('L1-05_variant01', tasks)

    def test_native_default_and_invalid_settings(self):
        self.assertEqual(batch_selection(FIRST9), (FIRST9, None))
        for selected, gravity in [('L1-99', 'on'), ('L1-01 L1-01', 'on'), ('', 'yes')]:
            with self.assertRaises(ValueError): batch_selection(FIRST9, selected, gravity)

    def test_gravity_profiles_cannot_merge_success_rates(self):
        self.assertEqual(len({experiment_protocol(None), experiment_protocol(True), experiment_protocol(False)}), 3)
        table = rate_table([{'task_id': 'L1-01', 'success': True, 'robot_gravity_compensation': True},
                            {'task_id': 'L1-01', 'success': False, 'robot_gravity_compensation': False}])
        self.assertIn('100.00%', table)
        self.assertIn('0.00%', table)
        self.assertNotIn('50.00%', table)

if __name__ == '__main__': unittest.main()
