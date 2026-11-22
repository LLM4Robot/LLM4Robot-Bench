"""Offline tests: local HTTP fixture, real upstream policy, no paid requests."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from .settings import DEFAULT_BENCH, POLICY_PYTHON, add_benchmark, harness
add_benchmark(DEFAULT_BENCH)
from robot_tasks.registry import resolve_task, TASKS
from robot_tasks.types import ArmState, Feedback, Observation, PolicyInput, RGBFrame, InvalidPolicyAction
from robot_tasks.runner import EpisodeLimit
from .bridge import Worker, RoboICLPolicy, convert_action, normalized_width, pack_observation
from .fake_api import fake_api
from .metrics import Metrics, markdown


def fixture():
    _, config = resolve_task("L1-01")
    # Realistic but synthetic proprioception: never a task-success fixture.
    pose = (.3, .1, .25, 1., 0., 0., 0.)
    low, high = config.robot.gripper.width_limits_m
    state = {side: ArmState((0.,) * 6, (low + high) / 2, tcp_pose_world_wxyz=pose) for side in ("left", "right")}
    calibration = {"intrinsics_fx_fy_cx_cy": [40., 40., 16., 16.],
        "T_world_camera_pose_wxyz": [1., 0., 1., 1., 0., 0., 0.],
        "camera_axes": "USD: +X right, +Y up, -Z forward"}
    rgb = tuple(RGBFrame(name, 0., 32, 32, bytes([77, 100, 155]) * (32 * 32), calibration) for name in config.cameras)
    observation = Observation(0., rgb, state, Feedback("completed"))
    return config, observation


def packed(observation):
    result = {}
    for side in ("left", "right"):
        result[f"{side}_ee_pose"] = list(observation.robot[side].tcp_pose_world_wxyz)
        result[f"{side}_ee_joint_state"] = [.5]
    return result


class AdapterTests(unittest.TestCase):
    def test_world_pose_and_gripper_units(self):
        config, obs = fixture()
        target = packed(obs)
        target["right_ee_pose"] = [.32, .1, .25, .70710678, 0., 0., .70710678]
        target["right_ee_joint_state"] = [.25]
        action = convert_action(target, obs, config, {"left": .5, "right": .5})
        pose = next(c for c in action.commands if c.arm == "right" and c.kind == "cartesian_pose")
        self.assertEqual(pose.values, tuple(target["right_ee_pose"]))
        self.assertEqual(pose.frame, "world")
        grip = next(c for c in action.commands if c.kind == "gripper")
        low, high = config.robot.gripper.width_limits_m
        self.assertAlmostEqual(grip.values[0], low + .25 * (high - low))
        self.assertFalse(any(c.arm == "left" and c.kind == "gripper" for c in action.commands))

    def test_atomic_permission_rejection(self):
        config, obs = fixture()
        target = packed(obs)
        target["left_ee_joint_state"] = [0.]
        with self.assertRaises(InvalidPolicyAction):
            convert_action(target, obs, config, {"left": .5, "right": .5})
        config = replace(config, observation_arms=())
        target = packed(obs)
        target["left_ee_pose"][0] += .001
        with self.assertRaises(InvalidPolicyAction):
            convert_action(target, obs, config, {"left": .5, "right": .5})

    def test_nonfinite_rejected(self):
        config, obs = fixture()
        target = packed(obs)
        target["right_ee_pose"][0] = float("nan")
        with self.assertRaises(InvalidPolicyAction):
            convert_action(target, obs, config, {"left": .5, "right": .5})

    def test_fixed_arm_passive_drift_does_not_fabricate_command(self):
        config, start = fixture()
        config = replace(config, observation_arms=())
        state = dict(start.robot)
        pose = list(state["left"].tcp_pose_world_wxyz)
        pose[0] += .003
        state["left"] = replace(state["left"], tcp_pose_world_wxyz=tuple(pose))
        current = replace(start, robot=state)
        action = convert_action(packed(start), current, config, {"left": .5, "right": .5}, chunk_observation=start)
        self.assertFalse(any(c.arm == "left" for c in action.commands))

    def test_observation_calibration_and_no_evaluator_leak(self):
        config, obs = fixture()
        wire = pack_observation(obs, config, 0, {})
        self.assertEqual(set(wire), {"vision", "state", "instruction", "astra_meta"})
        self.assertNotIn("evaluation", json.dumps(wire))
        context = wire["astra_meta"]["head_calibration_context"]
        self.assertEqual(context["initial_sample"]["state"], wire["state"])
        self.assertEqual(context["head_reference"]["camera_to_environment"][0][3], 1.)
        self.assertEqual(context["head_reference"]["shape"], [480, 640, 3])
        self.assertEqual(context["head_reference"]["intrinsic_matrix"][0][2], 320.)

    def test_all_task_observation_contracts(self):
        for task in TASKS:
            if not task.startswith("L"):
                continue
            _, config = resolve_task(task)
            self.assertEqual(set(config.cameras), {"overview", "left_wrist", "right_wrist"})
            self.assertEqual(set(config.robot.available_arms), {"left", "right"})
            self.assertEqual(len(config.robot.joint_names), 6)

    def test_missing_usage_and_success_time(self):
        m = Metrics(10, "all_requests")
        m.policy_event({"event": "budget", "data": {"event": "reserved"}})
        self.assertIsNone(m.result({})["input_tokens"])
        m.last_capture = 10.
        m.native_event({"event": "reset"})
        with patch("time.monotonic", return_value=13.):
            m.native_event({"event": "physics", "evaluation": {"status": "succeeded"}})
        with patch("time.monotonic", return_value=20.):
            m.native_event({"event": "physics", "evaluation": {"status": "succeeded"}})
        self.assertEqual(m.result({})["first_frame_to_success_s"], 3.)
        self.assertNotIn("总结", markdown(m.result({}), []))

    def exercise_worker(self, mode):
        config, obs = fixture()
        cap = 1 if mode in {"chunk", "repair_budget"} else 2
        metrics = Metrics(cap, "all_requests")
        def rows(state, payload):
            if mode == "repair_budget":
                return [[9.] * 14] * 2
            return [[0.] * 6 + [.5] + [0.] * 6 + [.5]] * 2
        with tempfile.TemporaryDirectory(prefix="roboicl-offline-") as tmp, fake_api(actions=rows) as (endpoint, api):
            path = Path(tmp) / "harness.json"
            path.write_text(json.dumps(harness(2)))
            options = {"model": "offline-fixture", "endpoint": endpoint, "max_calls": cap,
                "budget_basis": "all_requests", "harness_path": str(path), "roles": config.arm_roles,
                "remaining_s": 60, "effort": "xhigh"}
            with patch.dict(os.environ, {"ASTRA_API_KEY": "offline-only", "ASTRA_NETWORK_MODE": "direct"}):
                worker = Worker(POLICY_PYTHON, options, metrics.policy_event)
            policy = RoboICLPolicy(config, worker, metrics)
            try:
                if mode == "repair_budget":
                    with self.assertRaises(EpisodeLimit):
                        policy.act(PolicyInput(config.instruction, obs, 1))
                    self.assertEqual(api["calls"], 1)
                    self.assertEqual(metrics.tensor_rejections, 1)
                    policy.finish(obs)
                    return
                policy.act(PolicyInput(config.instruction, obs, 1))
                self.assertEqual(metrics.requests, 1)
                if mode == "rejection":
                    result = replace(obs, feedback=Feedback("rejected", "Native IK unreachable"))
                elif mode == "timeout":
                    result = replace(obs, time_s=.5, feedback=Feedback("action_timeout", "Native action deadline"))
                else:
                    result = replace(obs, time_s=.5)
                policy.act(PolicyInput(config.instruction, result, 2))
                self.assertEqual(metrics.requests, 1 if mode == "chunk" else 2)
                if mode == "chunk":
                    with self.assertRaises(EpisodeLimit):
                        policy.act(PolicyInput(config.instruction, replace(obs, time_s=1.), 3))
                    self.assertEqual(policy.steps, 2)
                policy.finish(replace(obs, time_s=1.))
                self.assertEqual(metrics.input_tokens, 101 * metrics.requests)
                self.assertEqual(metrics.output_tokens, 23 * metrics.requests)
                if mode == "rejection":
                    outputs = [x for x in api["payloads"][1]["input"] if x.get("type") == "function_call_output"]
                    receipt = json.loads(outputs[-1]["output"])
                    self.assertEqual(receipt["executed_steps"], 0)
                    self.assertEqual(receipt["controller_events"][0]["type"], "llm4robotbench_action_rejected")
                if mode == "timeout":
                    outputs = [x for x in api["payloads"][1]["input"] if x.get("type") == "function_call_output"]
                    receipt = json.loads(outputs[-1]["output"])
                    self.assertEqual(receipt["executed_steps"], 1)
                    self.assertEqual(receipt["unexecuted_steps"], 1)
                self.assertEqual(set(p.name for p in Path(tmp).iterdir()), {"harness.json"})
            finally:
                worker.close()

    def test_real_upstream_chunk_and_request_budget(self):
        self.exercise_worker("chunk")

    def test_native_rejection_receipt_without_fake_execution(self):
        self.exercise_worker("rejection")

    def test_action_timeout_discards_chunk_suffix(self):
        self.exercise_worker("timeout")

    def test_repair_calls_cannot_bypass_budget(self):
        self.exercise_worker("repair_budget")

    def test_rejected_safety_hold_ends_episode_and_finalizes_once(self):
        # Real upstream correction loop and IPC; local HTTP only. Every proposed
        # action is rejected without advancing the observation or executed step.
        for terminal_in_finish in (False, True):
            with self.subTest(terminal_in_finish=terminal_in_finish):
                config, obs = fixture()
                metrics = Metrics(8, "all_requests")
                events = []
                def record(row):
                    events.append(row)
                    metrics.policy_event(row)
                with tempfile.TemporaryDirectory(prefix="roboicl-rejected-hold-") as tmp, fake_api(grips={"left": .5, "right": .5}) as (endpoint, api):
                    path = Path(tmp) / "harness.json"
                    path.write_text(json.dumps(harness(2)))
                    options = {"model": "offline-fixture", "endpoint": endpoint, "max_calls": 8,
                        "budget_basis": "all_requests", "harness_path": str(path),
                        "roles": config.arm_roles, "remaining_s": 60, "effort": "xhigh"}
                    with patch.dict(os.environ, {"ASTRA_API_KEY": "offline-only", "ASTRA_NETWORK_MODE": "direct"}):
                        worker = Worker(POLICY_PYTHON, options, record)
                    policy = RoboICLPolicy(config, worker, metrics)
                    rejected = replace(obs, feedback=Feedback("rejected", "left: start_collision (fixture)",
                        {"reason_code": "start_collision"}))
                    try:
                        policy.act(PolicyInput(config.instruction, obs, 1))
                        for step in range(2, 5):
                            action = policy.act(PolicyInput(config.instruction, rejected, step))
                        self.assertIn("safety hold", action.note)
                        self.assertEqual(api["calls"], 3)
                        if terminal_in_finish:
                            policy.finish(replace(rejected))
                        else:
                            with self.assertRaisesRegex(EpisodeLimit, "controller_safety_hold_rejected"):
                                policy.act(PolicyInput(config.instruction, rejected, 5))
                        policy.finish(replace(rejected))
                        policy.finish(replace(rejected))
                        self.assertEqual(policy.steps, 0)
                        self.assertIsNone(policy.previous)
                        self.assertFalse(policy.queue)
                        self.assertEqual(policy.terminal_reason, "controller_safety_hold_rejected")
                        self.assertEqual(api["calls"], 3)
                        self.assertEqual(sum(r["event"] == "dialogue_final" for r in events), 1)
                        holds = [r["data"] for r in events if r["event"] == "controller_rejections" and r["data"].get("local_safety_hold")]
                        self.assertEqual(len(holds), 1)
                        self.assertEqual(holds[0]["executed_steps"], 0)
                        self.assertFalse(holds[0]["rejected_action_executed"])
                    finally:
                        worker.close()

    def test_max_messages_ends_after_original_retries_without_extra_actions(self):
        config, obs = fixture()
        metrics = Metrics(8, "all_requests")
        with tempfile.TemporaryDirectory(prefix="roboicl-max-messages-") as tmp, fake_api(
                grips={"left": .5, "right": .5},
                incomplete=lambda state, payload: "max_messages" if state["calls"] > 1 else None) as (endpoint, api):
            path = Path(tmp) / "harness.json"
            path.write_text(json.dumps(harness(2)))
            options = {"model": "offline-fixture", "endpoint": endpoint, "max_calls": 8,
                "budget_basis": "all_requests", "harness_path": str(path),
                "roles": config.arm_roles, "remaining_s": 60, "effort": "xhigh"}
            with patch.dict(os.environ, {"ASTRA_API_KEY": "offline-only", "ASTRA_NETWORK_MODE": "direct"}):
                worker = Worker(POLICY_PYTHON, options, metrics.policy_event)
            policy = RoboICLPolicy(config, worker, metrics)
            try:
                policy.act(PolicyInput(config.instruction, obs, 1))
                policy.act(PolicyInput(config.instruction, replace(obs, time_s=.5), 2))
                final = replace(obs, time_s=1.)
                with self.assertRaisesRegex(EpisodeLimit, "provider_max_messages"):
                    policy.act(PolicyInput(config.instruction, final, 3))
                policy.finish(final)
                policy.finish(final)
                self.assertEqual(api["calls"], 3)  # 1 completed + 2 original transport attempts
                self.assertEqual(api["payloads"][1], api["payloads"][2])
                self.assertEqual(policy.steps, 2)
                self.assertFalse(policy.queue)
                self.assertIsNone(policy.previous)
                self.assertEqual(metrics.completed, 1)
                self.assertEqual(metrics.usage_samples, 1)
                self.assertEqual(metrics.result({})["usage_coverage"], "1/3")
                self.assertEqual(sum(r['event'] == 'policy_termination' for r in metrics.events), 1)
                self.assertIn('max_messages', markdown({'policy_error': policy.policy_error}, metrics.rows))
            finally:
                worker.close()

    def test_other_incomplete_reasons_remain_errors(self):
        config, obs = fixture()
        metrics = Metrics(8, "all_requests")
        with tempfile.TemporaryDirectory(prefix="roboicl-incomplete-") as tmp, fake_api(
                grips={"left": .5, "right": .5}, incomplete="max_output_tokens") as (endpoint, api):
            path = Path(tmp) / "harness.json"
            path.write_text(json.dumps(harness(2)))
            options = {"model": "offline-fixture", "endpoint": endpoint, "max_calls": 8,
                "budget_basis": "all_requests", "harness_path": str(path),
                "roles": config.arm_roles, "remaining_s": 60, "effort": "xhigh"}
            with patch.dict(os.environ, {"ASTRA_API_KEY": "offline-only", "ASTRA_NETWORK_MODE": "direct"}):
                worker = Worker(POLICY_PYTHON, options, metrics.policy_event)
            try:
                policy = RoboICLPolicy(config, worker, metrics)
                with self.assertRaisesRegex(RuntimeError, 'RequestTransportError'):
                    policy.act(PolicyInput(config.instruction, obs, 1))
                self.assertIsNone(policy.terminal_reason)
                self.assertEqual(api["calls"], 1)
            finally:
                worker.close()

    def test_success_rate_keeps_unscored_attempts_and_excludes_debug(self):
        from .report import rate_table
        table = rate_table([{"task_id": "L1-01", "success": True},
                            {"task_id": "L1-01", "success": None},
                            {"task_id": "L1-01", "success": True, "debug_fixture": True}])
        self.assertIn("50.00%", table)
        self.assertIn("| 1 | 2 |", table)

    def test_http_retry_cost_and_completed_generation_budget(self):
        config, obs = fixture()
        metrics = Metrics(1, "completed_generations")
        with tempfile.TemporaryDirectory(prefix="roboicl-offline-") as tmp, fake_api(grips={"left": .5, "right": .5}, failures=(500,)) as (endpoint, api):
            path = Path(tmp) / "harness.json"
            path.write_text(json.dumps(harness(2)))
            options = {"model": "offline-fixture", "endpoint": endpoint, "max_calls": 1,
                "budget_basis": "completed_generations", "harness_path": str(path),
                "roles": config.arm_roles, "remaining_s": 60, "effort": "xhigh"}
            with patch.dict(os.environ, {"ASTRA_API_KEY": "offline-only", "ASTRA_NETWORK_MODE": "direct"}):
                worker = Worker(POLICY_PYTHON, options, metrics.policy_event)
            policy = RoboICLPolicy(config, worker, metrics)
            try:
                policy.act(PolicyInput(config.instruction, obs, 1))
                self.assertEqual(api["calls"], 2)
                self.assertEqual(metrics.requests, 2)
                self.assertEqual(metrics.completed, 1)
                self.assertEqual(metrics.result({})["usage_coverage"], "1/2")
                policy.act(PolicyInput(config.instruction, replace(obs, time_s=.5), 2))
                with self.assertRaises(EpisodeLimit):
                    policy.act(PolicyInput(config.instruction, replace(obs, time_s=1.), 3))
            finally:
                worker.close()

    def test_interrupted_action_does_not_invent_receipt(self):
        from types import SimpleNamespace
        config, obs = fixture()
        calls = []
        worker = SimpleNamespace(process=SimpleNamespace(poll=lambda: None), call=lambda *a, **kw: calls.append((a, kw)))
        policy = RoboICLPolicy(config, worker, Metrics(1, "all_requests"))
        policy.observed = True
        policy.previous = packed(obs)
        policy.action_observation = obs
        policy.finish(obs)
        self.assertEqual(calls, [])
        self.assertEqual(policy.metrics.events[-1]["event"], "final_receipt_unavailable")

    def test_request_timeout_has_unknown_usage_and_no_action(self):
        config, obs = fixture()
        metrics = Metrics(1, "all_requests")
        def slow_response(state, payload):
            time.sleep(1.2)
            return [[0.] * 6 + [.5] + [0.] * 6 + [.5]] * 2
        with tempfile.TemporaryDirectory(prefix="roboicl-offline-") as tmp, fake_api(actions=slow_response) as (endpoint, api):
            path = Path(tmp) / "harness.json"
            h = harness(2)
            h.update(request_timeout_s=1, max_transport_attempts=1)
            path.write_text(json.dumps(h))
            options = {"model": "offline-fixture", "endpoint": endpoint, "max_calls": 1,
                "budget_basis": "all_requests", "harness_path": str(path),
                "roles": config.arm_roles, "remaining_s": 60, "effort": "xhigh"}
            with patch.dict(os.environ, {"ASTRA_API_KEY": "offline-only", "ASTRA_NETWORK_MODE": "direct"}):
                worker = Worker(POLICY_PYTHON, options, metrics.policy_event)
            policy = RoboICLPolicy(config, worker, metrics)
            try:
                with self.assertRaisesRegex(RuntimeError, "timeout"):
                    policy.act(PolicyInput(config.instruction, obs, 1))
                self.assertEqual(metrics.requests, 1)
                self.assertEqual(metrics.request_timeouts, 1)
                self.assertEqual(metrics.completed, 0)
                self.assertIsNone(metrics.result({})["input_tokens"])
                self.assertIsNone(policy.previous)
            finally:
                worker.close()


if __name__ == "__main__":
    unittest.main()
