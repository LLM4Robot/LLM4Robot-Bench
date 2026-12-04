"""Offline contracts for the no-skill baseline experiment planner."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "experiment_baselines", ROOT / "tools/experiment_baselines.py")
planner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(planner)


class BaselinePlanTests(unittest.TestCase):
    def test_all_registered_benchmark_tasks_are_planned(self):
        tasks = planner.baseline_tasks()
        self.assertEqual(len(tasks), 32)
        self.assertIn("L1-01", tasks)
        self.assertIn("L1-01_variant01", tasks)
        self.assertNotIn("GPT-PICK-PLACE", tasks)

    def test_default_plan_has_three_same_seed_repeats_for_both_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan_rows = planner.gpt_commands(["L1-01"], output) + \
                planner.aspire_commands(["L1-01"], output)
        self.assertEqual(len(plan_rows), 6)
        self.assertEqual({row["repeat"] for row in plan_rows}, {1, 2, 3})
        self.assertEqual({row["condition"] for row in plan_rows},
                         {"gpt_direct_no_skill", "aspire_system2_no_skill"})
        for row in plan_rows:
            self.assertIn("--seed", row["argv"])
            self.assertEqual(row["argv"][row["argv"].index("--seed") + 1], "0")

    def test_variant_task_uses_its_own_config(self):
        original = planner.task_config_path("L1-01")
        variant = planner.task_config_path("L1-01_variant01")
        self.assertNotEqual(original, variant)
        self.assertIn("v3", variant.name)


if __name__ == "__main__":
    unittest.main()
