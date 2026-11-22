"""Native benchmark lifecycle, with process-local instrumentation only."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
import hashlib
import os
from pathlib import Path
import time

from .settings import add_benchmark, harness, experiment_protocol
from .metrics import Metrics, markdown


def run(options):
    add_benchmark(options["benchmark"])
    from robot_tasks.registry import resolve_task
    from robot_tasks.config import ExecutionSettings
    from robot_tasks.backends.isaacsim import IsaacSimBackend
    from robot_tasks.robots.adapters import R5Adapter
    from robot_tasks.robots.audit import require_cartesian_sim_ready
    from robot_tasks.robots.preparation import preparation_action
    from robot_tasks.robot_roles import arm_identities
    from robot_tasks.task_ids import public_task_id
    from robot_tasks.recording import EpisodeRecorder
    from robot_tasks import runner
    from .bridge import Worker, RoboICLPolicy, normalized_width
    from .fake_api import fake_api

    spec, config = resolve_task(options["task"])
    if not spec.implemented:
        raise ValueError("Task is not implemented")
    prepare = getattr(spec.factory, "prepare_config", None)
    if prepare:
        config = prepare(config)
    require_cartesian_sim_ready(config.robot)
    native_execution = ExecutionSettings.from_config(config)
    cap = options.get("max_calls") or native_execution.max_decisions or 150
    wall = options.get("wall_time_s") or config.max_wall_time_s
    basis = native_execution.model_budget_basis
    metrics = Metrics(cap, basis)
    scratch = Path(options["work"])
    raw = deepcopy(config.raw)
    # Per-model budgets are enforced inside the upstream request loop, including
    # repair/retry calls. The native runner still enforces physics/time/roles.
    raw.setdefault("execution", {})["max_decisions"] = 0
    raw["simulation"].update(active_gpu=options["gpu"], physics_gpu=options["gpu"])
    if options.get("gravity_compensation") is not None:
        raw["simulation"]["robot_gravity_compensation"] = options["gravity_compensation"]
    config = replace(config, raw=raw, max_wall_time_s=wall,
                     seed=options.get("seed", config.seed), save_rgb=bool(options["persist"]))
    h = harness(options["horizon"])
    h["reasoning_effort"] = options["effort"]
    (scratch / "harness.json").write_text(json.dumps(h))
    roles = {"permissions": config.arm_roles, "identities": arm_identities(config)}
    deadline = options["started"] + wall if wall else float("inf")
    os.environ["GPT_BENCHMARK_WALL_DEADLINE_MONOTONIC"] = str(deadline)
    # Protect other experiments' generated caches and historical artifacts.
    os.environ["GPT_BENCHMARK_ASSET_CACHE"] = str(scratch / "assets")
    os.environ["GPT_BENCHMARK_PLANNER_CACHE"] = str(scratch / "planner")
    grips = {}
    def fake_actions(state, payload):
        row = [0.] * 6 + [grips["left"]] + [0.] * 6 + [grips["right"]]
        rows = [row[:] for _ in range(options["horizon"])]
        # A small vertical target change tests real world/TCP conversion and IK.
        # The final action returns to the observed starting target when possible.
        offset = 0 if config.arms[0] == "left" else 7
        rows[0][offset + 2] = .01
        if len(rows) > 1:
            rows[-1][offset + 2] = -.01
        return rows
    api_context = fake_api(grips, fake_actions) if options["smoke"] else nullcontext((options["endpoint"], None))
    policy = None
    last_observation = None
    evaluation_at = None
    initial_tcp = {}
    peak_tcp_displacement = 0.

    class Backend(IsaacSimBackend):
        def capture_rgb(self):
            frames = super().capture_rgb()
            metrics.last_capture = time.monotonic()
            return frames

    class Recorder(EpisodeRecorder):
        def observation(self, observation, step, **kwargs):
            nonlocal last_observation, peak_tcp_displacement
            if kwargs.get("reference_arm") is None:
                last_observation = observation
                for arm in config.arms:
                    pose = observation.robot[arm].tcp_pose_world_wxyz
                    if pose is not None:
                        initial_tcp.setdefault(arm, pose[:3])
                        displacement = sum((x-y)**2 for x, y in zip(pose[:3], initial_tcp[arm]))**.5
                        peak_tcp_displacement = max(peak_tcp_displacement, displacement)
            return super().observation(observation, step, **kwargs)

        def event(self, value):
            metrics.native_event(value)
            if (value.get("evaluation", {}).get("status") == "succeeded"
                    and metrics.first_success is not None and evaluation_at is not None):
                metrics.first_success = min(metrics.first_success, evaluation_at)
            if options["persist"]:
                super().event({**value, "monotonic": time.monotonic()})

        def finish(self, result):
            # Formal reports contain only measurements and per-action evidence.
            # Debug output is printed by the native runner, never retained.
            (scratch / "completion.json").write_text(json.dumps(result))
            if options["persist"]:
                (self.directory / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
                (self.directory / "metrics.md").write_text(markdown(result, metrics.rows), encoding="utf-8")
                (self.directory / "api_events.json").write_text(json.dumps(metrics.events, ensure_ascii=False))

    class Policy(RoboICLPolicy):
        def act(self, context):
            if options["smoke"] and not grips:
                for side in ("left", "right"):
                    grips[side] = normalized_width(context.observation.robot[side].gripper_width_m,
                                                   config.robot.gripper.width_limits_m)
            return super().act(context)

    def summarize(result):
        if policy is not None:
            try:
                policy.finish(last_observation)
            except Exception as exc:
                result.update(status="error", success=None, task_evaluated=False,
                              termination_reason="policy_finalize_error", error=f"{result.get('error') or ''}; {exc}")
        if policy is not None and policy.terminal_reason:
            result["policy_stop_reason"] = policy.terminal_reason
            result["policy_error"] = policy.policy_error
        result = metrics.result(result)
        result.update(record_id=config.experiment_id, task_id=public_task_id(config.experiment_id),
                      seed=config.seed, model=options["model"], protocol=experiment_protocol(options.get("gravity_compensation")),
                      robot_gravity_compensation=raw["simulation"].get("robot_gravity_compensation", True),
                      horizon=options["horizon"], debug_fixture=options["smoke"],
                      native_max_decisions=native_execution.max_decisions,
                      wall_time_cap_s=wall, action_execution="native_target_completion",
                      native_ik_guard=True, robodojo_joint_increment_guard=False,
                      reasoning_effort=options["effort"], peak_tcp_displacement_m=peak_tcp_displacement,
                      task_config_sha256=hashlib.sha256(config.source.read_bytes()).hexdigest(),
                      harness_sha256=hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest())
        if result.get("success") is True and result.get("decisions") == 0:
            result["first_frame_to_success_s"] = 0.
        if options["smoke"]:
            result.update(success=None, task_evaluated=False, evaluation_validity="debug_fixture",
                          first_frame_to_success_s=None)
        # Parent reads this before deleting its TemporaryDirectory. It is not a
        # retained experiment result; also survives Isaac's fast process exit.
        return result

    task = spec.factory()
    native_evaluate = task.evaluate
    def evaluate(state, feedback):
        nonlocal evaluation_at
        value = native_evaluate(state, feedback)
        evaluation_at = time.monotonic()
        return value
    task.evaluate = evaluate
    with api_context as (endpoint, _):
        if options["smoke"]:
            os.environ["ASTRA_API_KEY"] = "offline-fixture-only"
            os.environ["ASTRA_NETWORK_MODE"] = "direct"
        worker_options = {"model": options["model"], "endpoint": endpoint, "max_calls": cap,
            "budget_basis": basis, "harness_path": str(scratch / "harness.json"),
            "roles": roles, "effort": options["effort"],
            "remaining_s": max(1., deadline - time.monotonic()) if wall else 0}
        worker = Worker(options["policy_python"], worker_options, metrics.policy_event)
        policy = Policy(config, worker, metrics)
        policy.run_metadata = {"implementation": "RoboICL/llm4robotbench", "harness": h,
                               "roles": roles, "model": options["model"], "shots": 0}
        previous_recorder = runner.EpisodeRecorder
        runner.EpisodeRecorder = Recorder
        try:
            return runner.run_episode(config, Backend(), R5Adapter(), task, policy, scratch / "episodes",
                record_video=bool(options["persist"] and raw["recording"].get("save_video", False)),
                preparation=getattr(spec.factory, "preparation_action", preparation_action)(config),
                summarize=summarize)
        finally:
            runner.EpisodeRecorder = previous_recorder
            worker.close()
