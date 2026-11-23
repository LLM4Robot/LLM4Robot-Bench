"""Run ASPIRE CaP programs or a live System 2 session in LLM4Robot-Bench."""

import argparse
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType
from unittest.mock import patch

import numpy as np

from robot_tasks.backends.settings import SimulationSettings
from robot_tasks.cameras.depth import depth_array, resolve_depth_queries
from robot_tasks.recording import write_json
from robot_tasks.robot_roles import arm_identities
from robot_tasks.robots.audit import require_cartesian_sim_ready
from robot_tasks.robots.control import normalized_to_width, width_to_normalized
from robot_tasks.robots.transforms import pose_transform, transform_pose
from robot_tasks.runner import EpisodeLimit
from robot_tasks.task_ids import public_task_id
from robot_tasks.types import Action, ArmCommand, DepthQuery

from .aspire_host import R5Host

ASPIRE_COMMIT = "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"
EMBODIMENT = "physladder_r5"
GRAVITY_COMPENSATION_TASKS = {"L3-01", "L3-04"}


def upstream_revision(root: Path) -> str:
    """Check a Git checkout or the revision marker in an exported source tree."""
    git_metadata = root / ".git"
    if git_metadata.exists():
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
        ).strip()
    return (root / "UPSTREAM_COMMIT").read_text(encoding="utf-8").strip()


def json_value(obj: object) -> object:
    """Convert ASPIRE program results and tool traces to JSON values."""
    if is_dataclass(obj):
        return {f.name: json_value(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {k: json_value(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [json_value(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        return json_value(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main() -> int:
    """Run a reviewed CaP program or serve a live R5 episode over MCP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Pinned ASPIRE package root")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--program", type=Path, help="Reviewed program source")
    mode.add_argument("--system2-port", type=int, help="Serve live System 2 MCP on loopback")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", help="Public task ID (defaults to L1-03 without --config)")
    parser.add_argument("--config", type=Path, help="Use a benchmark task TOML override")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-decisions", type=int, default=60, help="Maximum submitted motion actions")
    parser.add_argument("--active-gpu", type=int, help="Override the native renderer's GPU index")
    parser.add_argument("--gravity-compensation", action="store_true",
                        help="Enable the historical gravity-compensated L3-01 or L3-04 condition")
    parser.add_argument("--allow-root", action="store_true", help="Allow Isaac Sim to run as root")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.max_decisions < 1:
        parser.error("--max-decisions must be positive")
    if args.active_gpu is not None and args.active_gpu < 0:
        parser.error("--active-gpu must be nonnegative")
    if args.program is not None and not args.program.is_file():
        parser.error(f"Program file does not exist: {args.program}")
    if args.system2_port is not None and (args.smoke or not 1 <= args.system2_port <= 65535):
        parser.error("System 2 requires a TCP port in 1–65535 and cannot be used with --smoke")

    upstream = args.upstream.resolve()
    pin = upstream_revision(upstream)
    if pin != ASPIRE_COMMIT:
        raise ValueError(f"Unexpected ASPIRE revision: {pin}")
    sys.path.insert(0, str(upstream / "src"))
    from cap_harness import contracts as cap
    from cap_harness.errors import ApiError, ErrorCode
    from cap_harness.registry import ToolRegistry
    from cap_harness.runtime import ProgramExecutor

    cap.JOINT_DIMENSIONS = MappingProxyType({**cap.JOINT_DIMENSIONS, EMBODIMENT: 6})
    from robot_tasks.registry import resolve_task

    task_id = args.task or ("L1-03" if args.config is None else None)
    spec, config = resolve_task(task_id, args.config, depth=True)
    if not spec.implemented or spec.factory is None:
        parser.error(f"{config.experiment_id} has no implemented R5 simulation task")
    task_code = public_task_id(config.experiment_id)
    config = spec.factory.prepare_config(config)
    require_cartesian_sim_ready(config.robot)
    simulation = dict(config.raw["simulation"])
    if args.gravity_compensation:
        if task_code not in GRAVITY_COMPENSATION_TASKS:
            parser.error("--gravity-compensation is supported for the original L3-01 and L3-04 tasks")
        if simulation.get("robot_gravity_compensation") is not False:
            parser.error("Expected the native gravity-compensation setting to be disabled")
        simulation["robot_gravity_compensation"] = True
    if args.active_gpu is not None:
        simulation.update(active_gpu=args.active_gpu, physics_gpu=0)
    config = replace(config, seed=args.seed, raw={
        **config.raw, "runtime": {**config.raw["runtime"], "seed": args.seed},
        "simulation": simulation,
    })
    identities = arm_identities(config)
    if not identities:
        parser.error("The ASPIRE adapter requires an R5 task with calibrated Tuojing cameras and arm roles")
    host = R5Host(config, spec, args.output)
    arms = {role["prompt_arm"]: name for name, role in identities.items()}
    cameras = {"overview": "overview", **{
        f"{side}_wrist": identities[arm]["wrist_camera"] for side, arm in arms.items()
    }}
    task = cap.TaskContext(
        suite="LLM4Robot-Bench", task_id=int(config.task_id[1] + config.task_id[-2:]),
        task_name=spec.name, language=config.instruction, family=config.task_id.split("-")[0],
        metadata={"task_code": task_code, "seed": args.seed, "motion_decision_limit": args.max_decisions,
                  "manipulation_arms": tuple(side for side, arm in arms.items() if arm in config.arms)},
    )

    def get_task_context():
        """Return task instruction, identity and allowed manipulation arms."""
        return task

    def get_robot_state():
        """Read measured R5 state in world coordinates, using robot-perspective arms."""
        state = {side: sample for side, arm in arms.items()
                 for sample in [host.robot.state()[arm]]}
        return cap.RobotState(
            joint_positions={side: s.joint_positions_rad for side, s in state.items()},
            joint_velocities={side: s.joint_velocities_rad_s for side, s in state.items()},
            end_effector_poses={side: cap.Pose(s.tcp_pose_world_wxyz[:3], s.tcp_pose_world_wxyz[3:], "world")
                               for side, s in state.items()},
            gripper_positions={side: float(np.clip(width_to_normalized(config.robot, s.gripper_width_m), 0, 1))
                               for side, s in state.items()},
            base_frame="world", joint_names=config.robot.joint_names,
            timestamp_s=host.backend.time_s(), embodiment=EMBODIMENT,
        )

    def get_observation(camera_names=None):
        """Read calibrated RGB-D observations, with 0 depth for missing returns."""
        observation = host.observe()
        by_name = {f.camera: f for f in observation.rgb}
        selected = tuple(cameras) if camera_names is None else tuple(camera_names)
        result = {}
        for name in selected:
            frame = by_name[cameras[name]]
            calibration = frame.calibration
            if any(calibration.get("distortion", ())):
                raise ValueError("The ASPIRE RGB-D contract requires a rectified pinhole camera")
            fx, fy, cx, cy = calibration["intrinsics_fx_fy_cx_cy"]
            world_from_opencv = (
                pose_transform(calibration["T_world_camera_pose_wxyz"])
                @ np.diag((1., -1., -1., 1.))
            )
            pose = transform_pose(world_from_opencv)
            result[name] = cap.CameraObservation(
                rgb=np.frombuffer(frame.data, dtype=np.uint8).reshape(frame.height, frame.width, 3),
                depth_m=np.nan_to_num(depth_array(frame), nan=0.0),
                intrinsics=np.array(((fx, 0, cx), (0, fy, cy), (0, 0, 1))),
                frame=name, camera_pose=cap.Pose(pose[:3], pose[3:], "world"),
                timestamp_s=frame.timestamp_s,
            )
        return cap.Observation(result, get_robot_state(), task, observation.time_s)

    def pixel_to_world(camera_name, u, v):
        """Read a visible surface point using the paired public depth and camera calibration."""
        observation = host.observe()
        frame = next(f for f in observation.rgb if f.camera == cameras[camera_name])
        query = DepthQuery(frame.camera, u, v, frame.width, frame.height)
        return resolve_depth_queries((frame,), (query,))[0]["point_world_m"]

    def get_feedback():
        """Return the last public execution status and message."""
        return {"status": host.feedback.status, "message": host.feedback.message}

    def execute_commands(commands):
        before = host.ticks
        try:
            if host.decisions >= args.max_decisions and not host.task_terminal:
                host.termination_reason = host.termination_reason or "motion_decision_limit"
                raise EpisodeLimit(host.termination_reason)
            feedback = host.execute(Action(commands, config.control_dt_s))
        except EpisodeLimit as exc:
            return cap.ExecutionResult(
                False, host.ticks - before, truncated=True,
                error=ApiError(ErrorCode.TRUNCATED, str(exc), recoverable=False),
            )
        count = host.ticks - before
        if feedback.status == "completed" or (host.check_success() and count > 0):
            return cap.ExecutionResult(True, count)
        codes = {
            "rejected": ErrorCode.PLANNING_FAILED,
            "collision_blocked": ErrorCode.SAFETY_INTERLOCK,
            "action_timeout": ErrorCode.TIMEOUT,
        }
        terminal = host.task_terminal
        return cap.ExecutionResult(
            False, count, terminated=terminal,
            error=ApiError(ErrorCode.TERMINATED if terminal else codes.get(feedback.status, ErrorCode.EXECUTION_FAILED),
                           feedback.message or feedback.status, recoverable=not terminal,
                           details={"benchmark_status": feedback.status}),
            diagnostics={key: feedback.metrics[key] for key in (
                "repeated_target_without_progress", "cancelled_gripper_arms",
            ) if key in feedback.metrics},
        )

    def execute(command):
        return execute_commands((command,))

    def move_to_joints(target_joints: list[float], *, arm: str = "left"):
        """Move to an absolute six-joint target in radians via official R5 planning."""
        values = tuple(float(q) for q in target_joints)
        if len(values) != 6:
            raise ValueError("R5 requires six joint targets")
        return execute(ArmCommand(arms[arm], "joint_position", values))

    def pose_command(arm, target_pose):
        if not isinstance(target_pose, cap.Pose) or target_pose.frame != "world":
            raise ValueError("Use Pose(position, quaternion_wxyz, 'world')")
        return ArmCommand(arms[arm], "cartesian_pose",
                          tuple(float(q) for q in (*target_pose.position, *target_pose.quaternion_wxyz)))

    def move_to_pose(target_pose, *, arm: str = "left", strategy=None):
        """Move the TCP to a world-frame Pose in metres and wxyz via official R5 planning."""
        if strategy is not None and strategy.ik_solver != "curobo":
            raise ValueError("This station uses the native cuRobo planner")
        return execute(pose_command(arm, target_pose))

    def move_synchronized(poses):
        """Send both world-frame TCP goals as one native R5 action."""
        if not isinstance(poses, Mapping) or set(poses) != {"left", "right"}:
            raise ValueError("Provide one world-frame Pose for each of 'left' and 'right'")
        return execute_commands(tuple(pose_command(arm, poses[arm]) for arm in ("left", "right")))

    def set_gripper(position: float, *, arm: str = "left"):
        """Set normalized gripper opening, with 0 closed and 1 open."""
        width = normalized_to_width(config.robot, position)
        return execute(ArmCommand(arms[arm], "gripper", (width,)))

    tools = (get_task_context, get_robot_state, get_observation, pixel_to_world,
             get_feedback, move_to_joints, move_to_pose, set_gripper)
    if task_code == "L3-03":
        tools += (move_synchronized,)
    registry = ToolRegistry(shared_public_names=tuple(tool.__name__ for tool in tools))
    for tool in tools:
        registry.register(tool, layer="shared_atomic", capability="r5_simulation", public=True)

    original = SimulationSettings.application_config

    def application_config(self):
        settings = original(self)
        if args.allow_root:
            settings["extra_args"].append("--allow-root")
        return settings

    with patch.object(SimulationSettings, "application_config", application_config):
        try:
            write_json(args.output / "aspire-config.json", {
                "mode": "system2" if args.system2_port is not None else "cap",
                "upstream_commit": pin, "motion_decision_limit": args.max_decisions,
            })
            host.reset()
            if args.system2_port is not None:
                from .aspire_system2 import serve

                serve(host, registry, get_observation, pixel_to_world, args.system2_port)
                if host.decisions >= args.max_decisions and not host.task_terminal:
                    host.termination_reason = host.termination_reason or "motion_decision_limit"
                host.close(status="finished", reason="system2_session_closed")
                return 0
            source = args.program.read_text(encoding="utf-8")
            (args.output / "program.py").write_text(source, encoding="utf-8")
            response = ProgramExecutor(registry).execute_program(source)
            report = {
                "upstream_commit": pin, "task": task_code, "seed": args.seed,
                "program_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "program_ok": response.ok, "program_result": json_value(response.result),
                "program_error": json_value(response.error), "tool_calls": json_value(response.calls),
                "stdout": response.stdout, "controller_actions_applied": host.executed,
                "official_task_success": host.check_success() if not args.smoke else None,
                "engineering_check": args.smoke, "motion_decision_limit": args.max_decisions,
            }
            (args.output / "aspire-run.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            print(json.dumps({k: v for k, v in report.items() if k != "tool_calls"}, ensure_ascii=False), flush=True)
        except EpisodeLimit as exc:
            host.close(status="finished", reason=str(exc))
            return 0
        except Exception as exc:
            host.close(status="error", reason="host_error", error=str(exc))
            raise
        if host.decisions >= args.max_decisions and not host.task_terminal:
            host.termination_reason = host.termination_reason or "motion_decision_limit"
        host.close(
            status="engineering_check" if args.smoke else "finished" if response.ok or host.termination_reason else "error",
            reason="program_complete" if response.ok else "program_error",
            error=str(response.error) if response.error else None,
        )
    return 0 if response.ok or host.termination_reason else 2


if __name__ == "__main__":
    raise SystemExit(main())
