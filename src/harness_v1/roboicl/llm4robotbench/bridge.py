"""RGB/proprioception/action bridge. Evaluator state never enters this module."""
import base64
from collections import deque
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
from robot_tasks.types import Action, ArmCommand, InvalidPolicyAction
from robot_tasks.runner import EpisodeLimit
from roboicl.policy.action_feedback import TrackingGuard, tracking_receipt
from .settings import ADAPTER_ROOT, ROOT

CAMERAS = {"cam_head": "overview", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}


def normalized_width(width, limits):
    if width is None or not np.isfinite(width):
        raise ValueError("Measured gripper width is required")
    low, high = limits
    # Tiny negative readback can occur at hard stops; never silently fix a
    # seriously out-of-range aperture or an invalid calibration.
    if not low < high or not low - .001 <= width <= high + .001:
        raise ValueError("Gripper readback is outside its calibrated limits")
    return float(np.clip((width - low) / (high - low), 0., 1.))


def state_dict(observation, config, grip_targets):
    result = {}
    for side in ("left", "right"):
        arm = observation.robot[side]
        pose = np.asarray(arm.tcp_pose_world_wxyz, dtype=float)
        joints = np.asarray(arm.joint_positions_rad, dtype=float)
        if pose.shape != (7,) or joints.shape != (6,) or not np.isfinite(pose).all() or not np.isfinite(joints).all():
            raise ValueError(f"Missing finite 6-DOF joints/TCP for {side}")
        if not np.isclose(np.linalg.norm(pose[3:]), 1., atol=1e-3):
            raise ValueError("Invalid observed TCP quaternion")
        if side not in grip_targets:
            grip_targets[side] = normalized_width(arm.gripper_width_m, config.robot.gripper.width_limits_m)
        result.update({f"{side}_ee_pose": pose.tolist(), f"{side}_arm_joint_state": joints.tolist(),
                       f"{side}_ee_joint_state": [grip_targets[side]]})
    return result


def pack_observation(observation, config, step, grip_targets, executed=None, event=None):
    frames = {f.camera: f for f in observation.rgb}
    vision = {}
    transforms = {}
    for target, source in CAMERAS.items():
        frame = frames[source]
        if len(frame.data) != frame.width * frame.height * 3:
            raise ValueError(f"Invalid RGB byte count: {source}")
        # Official RoboICL triptychs require three 640x480 tiles. Letterbox the
        # full benchmark view (no crop/FOV change) and transform K identically.
        scale = min(640 / frame.width, 480 / frame.height)
        width, height = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
        x, y = (640 - width) // 2, (480 - height) // 2
        with Image.frombytes("RGB", (frame.width, frame.height), frame.data) as source_image:
            tile = Image.new("RGB", (640, 480))
            tile.paste(source_image.resize((width, height), Image.Resampling.BILINEAR), (x, y))
            data = tile.tobytes()
        transforms[target] = (width / frame.width, height / frame.height, x, y)
        vision[target] = {"color": base64.b64encode(data).decode(), "shape": [480, 640, 3]}
    state = state_dict(observation, config, grip_targets)
    meta = {"step": step}
    if step == 0 and executed is None:
        from scipy.spatial.transform import Rotation
        frame = frames["overview"]
        calibration = frame.calibration or {}
        if calibration.get("camera_axes") != "USD: +X right, +Y up, -Z forward":
            raise ValueError("Overview calibration must explicitly use USD camera axes")
        fx, fy, cx, cy = calibration["intrinsics_fx_fy_cx_cy"]
        sx, sy, x, y = transforms["cam_head"]
        fx, fy, cx, cy = fx * sx, fy * sy, cx * sx + x, cy * sy + y
        pose = np.asarray(calibration["T_world_camera_pose_wxyz"], dtype=float)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        transform[:3, 3] = pose[:3]
        head = {"intrinsic_matrix": [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]],
                "camera_to_environment": transform.tolist(), "shape": [480, 640, 3]}
        meta["head_calibration_context"] = {"source": "TEST_RUNTIME", "head_reference": head,
            "initial_sample": {"step": 0, "state": state, "head": head},
            "camera_source": "LLM4Robot-Bench simulation calibration; 640x480 full-view letterbox with scaled/offset K; USD axes; world origin"}
    if executed is not None:
        meta["executed_action"] = executed
        meta["controller_event"] = event or {"type": "native_execution_feedback", "feedback": asdict(observation.feedback)}
    return {"vision": vision, "state": state,
            "instruction": config.instruction, "astra_meta": meta}


def convert_action(packed, observation, config, grip_targets, note="", chunk_observation=None):
    """Absolute world TCP targets are already accumulated by upstream RoboICL.

    Do not apply deltas twice, flip quaternion order, or reinterpret camera sides.
    Omit only unchanged channels for arms that cannot receive those commands.
    Reject the complete action if ANY prohibited channel changes.
    """
    commands = []
    low, high = config.robot.gripper.width_limits_m
    for side in ("left", "right"):
        arm = observation.robot[side]
        key = f"{side}_ee_pose"
        kind = "cartesian_pose" if key in packed else "joint_position"
        if kind == "joint_position":
            key = f"{side}_arm_joint_state"
        values = np.asarray(packed[key], dtype=float)
        size = 7 if kind == "cartesian_pose" else 6
        grip = np.asarray(packed[f"{side}_ee_joint_state"], dtype=float)
        if values.shape != (size,) or not np.isfinite(values).all() or grip.shape != (1,) or not np.isfinite(grip).all() or not 0 <= grip[0] <= 1:
            raise InvalidPolicyAction("Invalid packed RoboICL command")
        if kind == "cartesian_pose" and not np.isclose(np.linalg.norm(values[3:]), 1., atol=1e-3):
            raise InvalidPolicyAction("Non-unit TCP quaternion")
        # Fixed-arm zero deltas refer to the chunk's starting pose. Passive
        # readback drift does not turn an unchanged requested target into motion.
        reference = (chunk_observation or observation).robot[side] if side not in config.command_arms else arm
        measured = np.asarray(reference.tcp_pose_world_wxyz if kind == "cartesian_pose" else reference.joint_positions_rad)
        unchanged = np.allclose(values, measured, rtol=0., atol=2e-6)
        if kind == "cartesian_pose":
            unchanged = np.allclose(values[:3], measured[:3], rtol=0., atol=2e-6) and abs(float(np.dot(values[3:], measured[3:]))) >= 1 - 1e-8
        if side not in config.command_arms:
            if not unchanged:
                raise InvalidPolicyAction(f"Fixed arm {side} requested motion")
        else:
            commands.append(ArmCommand(side, kind, tuple(float(x) for x in values), "world"))
        if side not in config.arms:
            if abs(float(grip[0]) - grip_targets[side]) > 2e-6:
                raise InvalidPolicyAction(f"Arm {side} has no gripper permission")
        else:
            commands.append(ArmCommand(side, "gripper", (low + float(grip[0]) * (high - low),)))
    return Action(tuple(commands), config.control_dt_s, note=note)


class Worker:
    def __init__(self, python, options, on_event):
        self.on_event = on_event
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"] = os.pathsep.join((str(ADAPTER_ROOT), str(ROOT)))
        self.process = subprocess.Popen([str(python), "-u", "-m", "llm4robotbench.worker"],
            cwd=ADAPTER_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1)
        try:
            self.call("init", options=options)
        except BaseException:
            self.close()
            raise

    def call(self, op, **kwargs):
        self.process.stdin.write(json.dumps({"op": op, **kwargs}, allow_nan=False) + "\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"RoboICL worker exited during {op}")
            row = json.loads(line)
            if "event" in row:
                if row["event"] == "network_connection":
                    d = row["data"]
                    print(f"ROBOICL_NETWORK {d['event']}: phase=before_request_body; "
                          f"attempt={d['attempt']}; elapsed_s={d['elapsed_s']:.1f}; "
                          f"delay_s={d.get('delay_s', 0)}", flush=True)
                self.on_event(row)
                continue
            if not row["ok"]:
                if row["error_type"] == "BudgetExceeded" and "model_call_limit" in row["error"]:
                    raise EpisodeLimit("model_call_limit")
                raise RuntimeError(f"RoboICL {row['error_type']}: {row['error']}")
            return row["result"]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                stream.close()


class RoboICLPolicy:
    def __init__(self, config, worker, metrics):
        self.config, self.worker, self.metrics = config, worker, metrics
        # Native runner counts action decisions, whereas this adapter budgets API
        # requests in the worker. Disable only that duplicate decision cap.
        self.settings = SimpleNamespace(max_calls=0)
        self.last_exchange = None
        self.generation_failure_calls = 0
        self.reset(config.seed)

    @property
    def calls(self):
        return self.metrics.requests

    def reset(self, seed):
        self.queue = deque()
        self.previous = None
        self.steps = 0
        self.grip_targets = {}
        self.observed = False
        self.note = ""
        self.tracking = TrackingGuard()
        self.action_observation = None
        self.chunk_observation = None
        self.terminal_reason = None
        self.policy_error = None
        self.finalized = False

    def _observe_result(self, observation):
        if not self.observed:
            self.worker.call("observe", observation=pack_observation(observation, self.config, 0, self.grip_targets))
            self.observed = True
            return
        if self.previous is None:
            return
        if observation.feedback.status in {"rejected", "grasp_check_rejected"}:
            receipt = self.worker.call("reject", step=self.steps, feedback=asdict(observation.feedback))
            self.queue.clear()
            self.previous = None
            if receipt.get("termination_reason"):
                self.terminal_reason = receipt["termination_reason"]
                raise EpisodeLimit(self.terminal_reason)
        else:
            self.steps += 1
            for side in self.config.arms:
                self.grip_targets[side] = float(self.previous[f"{side}_ee_joint_state"][0])
            state = state_dict(observation, self.config, self.grip_targets)
            interrupted = self.tracking.observe(tracking_receipt(self.previous, state))
            event = {"type": "native_execution_feedback", "feedback": asdict(observation.feedback)}
            if interrupted or observation.feedback.status in {"action_timeout", "collision_blocked"}:
                event.update(type="chunk_interrupted_native_feedback", discarded_commands=len(self.queue))
                self.queue.clear()
            self.worker.call("observe", observation=pack_observation(observation, self.config, self.steps,
                             self.grip_targets, self.previous, event))
        self.previous = None

    def act(self, context):
        if self.terminal_reason:
            raise EpisodeLimit(self.terminal_reason)
        self.metrics.current_step = context.step
        self._observe_result(context.observation)
        if not self.queue:
            self.metrics.check_limit()
            result = self.worker.call("infer")
            if result.get("termination_reason") == "provider_max_messages":
                self.terminal_reason = result["termination_reason"]
                self.policy_error = result["error"]
                raise EpisodeLimit(self.terminal_reason)
            self.queue.extend(result["actions"])
            self.note = result["note"]
            self.tracking = TrackingGuard()
            self.chunk_observation = context.observation
        packed = self.queue.popleft()
        self.previous = packed
        self.action_observation = context.observation
        return convert_action(packed, context.observation, self.config, self.grip_targets, self.note, self.chunk_observation)

    def finish(self, observation):
        if self.finalized:
            return
        if self.worker.process.poll() is None:
            # Interrupted execution may have no ending capture. Never turn its
            # starting observation into a fabricated execution receipt.
            if self.previous is not None and (observation is None or observation is self.action_observation):
                self.metrics.events.append({"event": "final_receipt_unavailable",
                    "data": {"execution_outcome": "unknown; no post-action observation", "step": self.steps}})
                return
            if observation is not None and observation is not self.action_observation and not self.terminal_reason:
                try:
                    self._observe_result(observation)
                except EpisodeLimit:
                    if not self.terminal_reason:
                        raise
            if self.observed:
                self.worker.call("finalize")
                self.finalized = True

    def cancel_pending(self):
        # Called on wall deadline/interrupt; ends only this episode's worker.
        if self.worker.process.poll() is None:
            self.worker.process.terminate()
