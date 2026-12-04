"""Offline contracts for the explicit G1-G17 information disclosure switches."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from robot_tasks.config import load_config
from robot_tasks.model_information import KEYS, information_notes
from robot_tasks.policies.gpt import GPTPolicy
from robot_tasks.policies.model_config import GPTSettings
from robot_tasks.policies.operating_notes import operating_notes
from robot_tasks.types import Feedback, Observation, PolicyInput
from robot_tasks.workflow import workflow_metadata

from fixtures import rgbd


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/information"
DEFAULT_TASK = FIXTURE / "task.toml"
SETTINGS = GPTSettings("https://example.invalid", "offline", max_calls=2)


def task_with(extra: str) -> Path:
    """Copy the offline fixture with absolute local references into a temp task."""
    text = DEFAULT_TASK.read_text(encoding="utf-8")
    text = text.replace('profile = "r5.toml"', f'profile = "{(FIXTURE / "r5.toml").as_posix()}"')
    text = text.replace('camera_profile = "rig.toml"', f'camera_profile = "{(FIXTURE / "rig.toml").as_posix()}"')
    directory = tempfile.mkdtemp()
    path = Path(directory) / "task.toml"
    path.write_text(text + "\n" + extra, encoding="utf-8")
    return path


def all_switches() -> str:
    return "[model_information]\n" + "".join(f"{key} = true\n" for key in KEYS)


class ModelInformationTests(unittest.TestCase):
    def test_legacy_config_without_switches_still_emits_notes(self):
        config = replace(load_config(DEFAULT_TASK), model_information=None)
        self.assertEqual(information_notes(config), {})
        enabled = config.information.enabled()
        self.assertEqual(len(enabled), 17)

    def test_default_switches_add_no_information(self):
        config = load_config(DEFAULT_TASK)
        enabled = config.information.enabled()
        self.assertEqual(len(enabled), 17)
        self.assertFalse(enabled["g1_depth_map"])
        self.assertFalse(enabled["g2_depth_to_3d"])
        for key, value in enabled.items():
            if key not in {"g1_depth_map", "g2_depth_to_3d"}:
                self.assertFalse(value, key)
        self.assertEqual(information_notes(config), {})
        self.assertNotIn("model_visible_information", operating_notes(config))
        self.assertFalse(config.include_depth)

    def test_all_example_enables_every_item_and_depth_channel(self):
        import tomllib
        example = ROOT / "configs/checks/gpt_model_information.toml"
        with example.open("rb") as stream:
            switches = tomllib.load(stream)["model_information"]
        self.assertEqual(len(switches), 17)
        self.assertTrue(all(switches.values()))
        config = load_config(task_with(all_switches()))
        self.assertTrue(all(config.information.enabled().values()))
        self.assertTrue(config.include_depth)
        notes = information_notes(config)
        self.assertEqual(len(notes), 15)  # G1/G2 are delivered as images/tools.
        for key in ("G3_camera_intrinsics", "G9_calibration_provenance", "G10_robot_urdf",
                    "G14_joint_limits", "G17_camera_to_tcp"):
            self.assertIn(key, notes)
        self.assertIn("model_visible_information", operating_notes(config))

    def test_depth_switches_enable_channel_and_cli_override_wins(self):
        for key in ("g1_depth_map", "g2_depth_to_3d"):
            with self.subTest(key=key):
                path = task_with(f"[model_information]\n{key} = true\n")
                config = load_config(path)
                self.assertTrue(config.include_depth)
                self.assertTrue(getattr(config.information, key))
                overridden = load_config(path, depth=False)
                self.assertFalse(overridden.include_depth)
                self.assertFalse(getattr(overridden.information, key))

    def test_default_workflow_metadata_still_matches_baseline(self):
        policy = GPTPolicy(load_config(DEFAULT_TASK), SETTINGS, client=Mock())
        self.assertEqual(policy.run_metadata["workflow"], workflow_metadata())

    def test_explicit_false_keeps_rgb_mode(self):
        config = load_config(task_with("[model_information]\ng1_depth_map = false\ng2_depth_to_3d = false\n"))
        self.assertFalse(config.include_depth)
        self.assertEqual(information_notes(config), {})

    def test_invalid_switches_are_rejected(self):
        for extra in ("[model_information]\ng99 = true\n",
                      "[model_information]\ng1_depth_map = 1\n",
                      "[model_information]\ng7_camera_cad_mount = 'yes'\n"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                load_config(task_with(extra))

    def test_g2_is_independent_of_textual_calibration_switches(self):
        extra = ("[model_information]\ng2_depth_to_3d = true\n"
                 "g3_camera_intrinsics = false\ng4_camera_distortion = false\n")
        config = load_config(task_with(extra))
        self.assertTrue(config.information.g2_depth_to_3d)
        self.assertFalse(config.information.g3_camera_intrinsics)
        self.assertTrue(any(label.startswith("G2") for label in config.information.disclosed()))

    def test_g17_reports_camera_pose_in_tcp_frame(self):
        notes = information_notes(load_config(task_with(all_switches())))["G17_camera_to_tcp"]
        for arm in ("left_wrist", "right_wrist"):
            row = notes[arm]
            self.assertEqual(len(row["camera_pose_in_tcp_xyz_wxyz"]), 7)
            self.assertTrue(all(abs(value) < 10 for value in row["camera_pose_in_tcp_xyz_wxyz"]))
        self.assertIsNone(notes["overview"])

    def test_g2_switch_controls_depth_query_tool(self):
        on = GPTPolicy(load_config(task_with(all_switches())), SETTINGS, client=Mock())
        self.assertIn("depth_queries", on.schema["properties"])
        rgb_config = load_config(task_with("[model_information]\ng1_depth_map = false\ng2_depth_to_3d = false\n"))
        off = GPTPolicy(rgb_config, SETTINGS, client=Mock())
        self.assertNotIn("depth_queries", off.schema["properties"])
        frames = tuple(replace(rgbd(camera), depth=None) for camera in rgb_config.cameras)
        context = PolicyInput(rgb_config.instruction, Observation(0., frames, {}, Feedback("completed")), 1)
        message, _, _, _ = off.observation_message(context)
        self.assertEqual(sum(item["type"] == "input_image" for item in message["content"]), len(frames))


if __name__ == "__main__":
    unittest.main()
