"""CPU regressions for scene extensions, release selection and recorded evidence."""

import gzip
import json
import shutil
import sys
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from robot_tasks import scenarios
from robot_tasks.budget import default_budget
from robot_tasks.cameras.overview import effective_camera_rig
from robot_tasks.model_information import ModelInformation, information_notes
from robot_tasks.recording import EpisodeRecorder
from robot_tasks.registry import resolve_task
from robot_tasks.robot_roles import FixedArmMonitor
from robot_tasks.score_trace import ScoreTrace, finish_assessment, replay
from robot_tasks.suites import release_members
from robot_tasks.tasks.pick_place import SingleArmPickPlace
from robot_tasks.tasks.screw.nut import NutTask, nut_spec
from robot_tasks.types import ArmState
from test_nut_task import sample


class ScenarioTests(unittest.TestCase):
    def test_w3_contracts_and_release_membership(self):
        entries = scenarios.index()
        operations = [task for _, task in entries.values()
                      if task["id"].startswith("w3.") and task["kind"] == "operation"]
        self.assertEqual(len(operations), 4)
        self.assertEqual({t["level"] for t in operations}, {"L1", "L2", "L3"})
        for task in operations:
            with self.subTest(task=task["id"]):
                info = scenarios.describe(task["id"])
                self.assertEqual(set(info["criteria"]), set(task["required"]))
                self.assertEqual(set(info["assets"]), set(task["assets"]))
                with self.assertRaisesRegex(ValueError, "implementation pending"):
                    resolve_task(task["id"])
        self.assertEqual(default_budget(), (150, 18000))
        original = release_members("original")
        self.assertEqual(len(original), 16)
        self.assertEqual(len(release_members("all")), 32)
        self.assertFalse(any(row["id"].startswith("w3.") for row in original))
        self.assertFalse(release_members("v2"))

    def test_stage_progress_requires_continuity_and_final_evidence(self):
        def complete(progress):
            for time, (_, required) in enumerate(progress.stages):
                progress.observe("episode", time, dict.fromkeys(required, True))

        key = "w3.desk-cleanup"
        for value, outcome in ((True, "succeeded"), (None, "insufficient_evidence"), (False, "failed")):
            with self.subTest(value=value):
                progress = scenarios.SequenceProgress(key, "episode")
                with self.assertRaises(ValueError):
                    progress.observe("another trial", 0, {})
                complete(progress)
                evidence = dict.fromkeys(progress.task["required"], True)
                evidence["cap-retained"] = value
                result = progress.observe("episode", 4, evidence, final=True)
                self.assertEqual(result["status"], outcome)
                self.assertEqual(len(result["stages_completed"]), 4)
                with self.assertRaises(ValueError):
                    progress.observe("episode", 5, evidence)
        progress = scenarios.SequenceProgress(key, "episode")
        result = progress.observe("episode", 0, dict.fromkeys(progress.task["required"], True), final=True)
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_installed_scene_adapter_resolves_through_normal_entry_point(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for filename in ("platforms", "assets", "criteria"):
                shutil.copy(scenarios.ROOT / (filename + ".json"), root)
            shutil.copytree(scenarios.ROOT / "w3", root / "example")
            scene_path = root / "example/scene.json"
            scene = json.loads(scene_path.read_text())
            scene_path.write_text(json.dumps({**scene, "id": "example"}))
            for path in (root / "example/tasks").glob("*.json"):
                path.unlink()
            task = {**scenarios.describe("w3.store-marker")["task"], "id": "example.store",
                    "status": "implemented"}
            (root / "example/tasks/store.json").write_text(json.dumps(task))
            runtime = root / "example/runtime/store.toml"
            runtime.parent.mkdir()
            runtime.write_text('schema_version = 2\n[task]\nid = "example.store"\n'
                               '[robot]\nactive_arms = ["left"]\n')
            module = SimpleNamespace(Task=SingleArmPickPlace)
            with patch.object(scenarios, "ROOT", root), patch.dict(
                sys.modules, {"robot_tasks.tasks.scenarios.example.store": module}
            ):
                spec, config = resolve_task("example.store")
                self.assertIs(spec.factory, SingleArmPickPlace)
                self.assertEqual(config.instruction, task["instruction"])
                self.assertEqual(config.initial_state_description, task["initial"])
                self.assertEqual(resolve_task(config_path=runtime)[1].experiment_id, task["id"])
                runtime.write_text(runtime.read_text().replace('[robot]', 'instruction = "different"\n[robot]'))
                with self.assertRaisesRegex(ValueError, "differs"):
                    resolve_task("example.store")


class EvidenceTests(unittest.TestCase):
    def test_render_disclosure_and_record_share_final_optics(self):
        _, base = resolve_task("L2-01")
        for delivered in (False, True):
            with self.subTest(delivered=delivered), TemporaryDirectory() as tmp:
                raw = deepcopy(base.raw)
                if not delivered:
                    raw["task"].pop("scene_delivery", None)
                raw["simulation"].update(camera_resolution=[640, 480], camera_intrinsics=[580, 580, 320, 240])
                cfg = replace(base, raw=raw, model_information=ModelInformation.from_raw(
                    {"g3_camera_intrinsics": True, "g5_camera_extrinsics": True}, False))
                rig = effective_camera_rig(cfg)
                camera = rig.select(("overview",))[0]
                if not delivered:
                    self.assertEqual(camera.resolution, (640, 480))
                    self.assertEqual(camera.intrinsics[0], 580)
                facts = information_notes(cfg)["G3_camera_intrinsics"]["overview"]
                self.assertEqual(facts["resolution_wh"], list(camera.resolution))
                self.assertEqual(facts["fx_fy_cx_cy_px_at_native_resolution"], list(camera.intrinsics))
                self.assertNotIn("G3_camera_intrinsics", information_notes(base))
                recorder = EpisodeRecorder(Path(tmp), cfg, "dry_run", 1)
                saved = json.loads((recorder.directory / "effective_cameras.json").read_text())
                recorded = next(c for c in saved["cameras"] if c["name"] == "overview")
                self.assertEqual(recorded["intrinsics"], facts["fx_fy_cx_cy_px_at_native_resolution"])
                self.assertEqual(recorded["optical_pose_wxyz"], list(camera.optical_pose_wxyz))

    def test_replay_preserves_rigid_and_soft_observer_evidence(self):
        from test_household_tasks import measurement
        from test_native_l2_scoring import soft_row
        from robot_tasks.tasks.bench.task import BenchTask
        from robot_tasks.tasks.bench.spec import build_spec

        for key in ("L1-01", "L2-04"):
            with self.subTest(key=key), TemporaryDirectory() as tmp:
                _, cfg = resolve_task(key)
                task = BenchTask()
                task.config = cfg
                task.spec = build_spec(key)
                initial = {a.name: a.initial for a in task.spec.design.articles}
                objects = measurement(task.spec) if key == "L1-01" else soft_row(task.spec)
                observed = {"left": {"mode": "rigid_contact", "max_force_n": 0.5}}
                task.scene = SimpleNamespace(initial=initial, reset=Mock(), measure=lambda: objects,
                                             observer_evidence=lambda: observed)
                task.reset(None, 0)
                directory = Path(tmp)
                trace = ScoreTrace(directory, task, key)
                role = FixedArmMonitor(cfg, task.score_rules.tolerance, enforce=task.score_rules.enforce)
                for t in (0, .4):
                    state = SimpleNamespace(values={"simulation_time_s": t, "robot": {}})
                    final = role.update({}, task.evaluate(state, None))
                    trace.sample(task.last_sample)
                trace.close()
                self.assertEqual(final.status, "failed")
                self.assertTrue(final.metrics["observer_contact"]["violation"])
                (directory / "result.json").write_text(json.dumps(
                    {"task_id": key, "task_evaluated": True, "success": False,
                     "termination_reason": "task_terminal", "assessment": asdict(final)}))
                self.assertTrue(replay(directory)["matches_record"])

    def test_trace_replays_process_home_gate_and_final_outcome(self):
        for home in (True, False):
            with self.subTest(home=home), TemporaryDirectory() as tmp:
                _, cfg = resolve_task("L3-02")
                raw = {**cfg.raw, "completion": {"return_home": True}}
                task = NutTask()
                task.config = replace(cfg, raw=raw)
                task.scene = SimpleNamespace(spec=nut_spec(), reset=Mock(), measure=Mock())
                task.reset(None, 0)
                directory = Path(tmp)
                trace = ScoreTrace(directory, task, cfg.experiment_id)
                role = FixedArmMonitor(cfg, task.score_rules.tolerance, enforce=task.score_rules.enforce)
                joints = {arm: ArmState(joint_positions_rad=tuple(q if home else [v + 0.2 for v in q]))
                          for arm, q in task.score_rules.homes.items()}
                measurements = [sample(), sample(.5, .0001), sample(1., .006, contact=0),
                                sample(1., .006, lifted=False, hands=False, contact=0)]
                for t, objects in enumerate(measurements):
                    task.scene.measure.return_value = objects
                    state = SimpleNamespace(values={"simulation_time_s": t / 10, "robot": joints})
                    assessment = role.update(joints, task.evaluate(state, None))
                    trace.sample(task.last_sample)
                    trace.sample(task.last_sample)
                trace.close()
                end = "task_terminal" if home else "wall_time_limit"
                final = finish_assessment(assessment, True, end)
                result = {"task_id": cfg.experiment_id, "task_evaluated": True, "success": home,
                          "termination_reason": end, "assessment": asdict(final)}
                result_path = directory / "result.json"
                result_path.write_text(json.dumps(result))
                computed = replay(directory)
                self.assertTrue(computed["matches_record"])
                self.assertEqual(computed["success"], home)
                self.assertEqual(computed["samples"], 4)
                result_path.write_text(json.dumps({**result, "success": not home}))
                self.assertFalse(replay(directory)["matches_record"])
                file = directory / "score_evidence.jsonl.gz"
                with gzip.open(file, "rt") as stream:
                    partial = stream.readlines()[:-1]
                with gzip.open(file, "wt") as stream:
                    stream.writelines(partial)
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    replay(directory)
