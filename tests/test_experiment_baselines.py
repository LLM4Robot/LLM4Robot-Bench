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

    def test_direct_repeats_use_shared_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = planner.gpt_commands(["L1-01"], Path(directory))
        self.assertEqual([row["repeat"] for row in rows], [1, 2, 3])
        for row in rows:
            argv = row["argv"]
            self.assertEqual(row["condition"], "gpt_direct_no_skill")
            self.assertEqual(argv[argv.index("--seed") + 1], "0")
            self.assertEqual(argv[argv.index("--wall-time-s") + 1], "18000")
            self.assertEqual(argv[argv.index("--max-calls") + 1], "150")


if __name__ == "__main__":
    unittest.main()
