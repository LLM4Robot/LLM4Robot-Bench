"""Verify the ASPIRE host uses the benchmark's execution semantics on CPU."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from robot_tasks.aspire_host import R5Host
from robot_tasks.config import ExecutionSettings
from robot_tasks.runner import EpisodeLimit
from robot_tasks.types import Action, ArmCommand, ArmState, Assessment, Feedback


class AspireHostTests(unittest.TestCase):
    def setUp(self):
        self.host = R5Host.__new__(R5Host)
        self.host.options = ExecutionSettings(max_action_steps=5, completion_samples=2)
        self.host.config = SimpleNamespace(max_steps=0, max_wall_time_s=0)
        self.host._ready = True
        self.host._closed = False
        self.host._started = None
        self.host._external_deadline = float("inf")
        self.host._last_unreached = None
        self.host.termination_reason = None
        self.host.ticks = self.host.decisions = self.host.executed = 0
        self.host.rejected = self.host.timeouts = self.host.unreached = 0
        self.host.assessment = Assessment("running", "")
        self.host.recorder = Mock()
        self.host.robot = Mock(last_plan=None)
        self.host.robot.finish_unreached_motion.return_value = ("right",)
        self.host._record_observation = Mock()
        self.command = ArmCommand("right", "joint_position", (0.1,) * 6)
        self.action = Action((self.command,), 0.05)

    def _set_tracking_feedback(self) -> None:
        def tick(**_):
            self.host.ticks += 1
            self.host.feedback = Feedback("executing", metrics={
                "motion_settled_off_target": True, "arms": {"right": {"joint_error_max_rad": 0.1}},
            })

        self.host._tick = tick

    @patch("robot_tasks.aspire_host.validate_action")
    def test_settled_returns_measured_hold_and_detects_repeated_target(self, _validate):
        self.host.options = ExecutionSettings(motion_completion="settled", max_action_steps=5,
                                             completion_samples=2)
        self._set_tracking_feedback()
        first = self.host.execute(self.action)
        second = self.host.execute(self.action)
        self.assertEqual(first.status, "target_not_reached")
        self.assertEqual(first.metrics["cancelled_gripper_arms"], ("right",))
        self.assertFalse(first.metrics["repeated_target_without_progress"])
        self.assertTrue(second.metrics["repeated_target_without_progress"])
        self.assertEqual((self.host.ticks, self.host.unreached, self.host.timeouts), (4, 2, 0))
        self.host.robot.on_action_timeout.assert_not_called()

    @patch("robot_tasks.aspire_host.validate_action")
    def test_strict_mode_preserves_action_timeout(self, _validate):
        self._set_tracking_feedback()
        self.assertEqual(self.host.execute(self.action).status, "action_timeout")
        self.assertEqual((self.host.ticks, self.host.unreached, self.host.timeouts), (5, 0, 1))
        self.host.robot.finish_unreached_motion.assert_not_called()
        self.host.robot.on_action_timeout.assert_called_once()

    @patch("robot_tasks.aspire_host.validate_action")
    def test_wall_deadline_blocks_submission_and_records_reason(self, _validate):
        self.host._external_deadline = 0
        with self.assertRaisesRegex(EpisodeLimit, "wall_time_limit"):
            self.host.execute(self.action)
        self.assertEqual(self.host.termination_reason, "wall_time_limit")
        self.assertEqual(self.host.decisions, 0)
        self.host.robot.apply.assert_not_called()

    @patch("robot_tasks.aspire_host.validate_action")
    def test_planner_rejection_is_counted_without_simulation_ticks(self, _validate):
        self.host.robot.apply.side_effect = ValueError("rejected")
        self.host.robot.feedback.return_value = Feedback("rejected", "No collision-free plan")
        self.assertEqual(self.host.execute(self.action).status, "rejected")
        self.assertEqual((self.host.decisions, self.host.rejected, self.host.ticks), (1, 1, 0))

    @patch("robot_tasks.aspire_host.EpisodeRecorder")
    def test_fixed_arm_monitor_uses_workflow_policy(self, _recorder):
        config = SimpleNamespace(fixed_arms=("right",), max_steps=0)
        spec = SimpleNamespace(factory=object)
        assessment = Assessment("running", "")
        for policy in ("report", "fail"):
            with self.subTest(policy=policy), patch.object(
                ExecutionSettings, "from_config", return_value=ExecutionSettings(fixed_arm_drift_policy=policy),
            ):
                host = R5Host(config, spec, Path("unused"))
                host.role_monitor.update({"right": ArmState(joint_positions_rad=(0.0,) * 6)}, assessment)
                result = host.role_monitor.update(
                    {"right": ArmState(joint_positions_rad=(0.1,) * 6)}, assessment,
                )
                if policy == "report":
                    self.assertEqual(result.status, "running")
                    self.assertTrue(result.metrics["fixed_arm_drift_exceeded"])
                else:
                    self.assertEqual(result.status, "failed")
