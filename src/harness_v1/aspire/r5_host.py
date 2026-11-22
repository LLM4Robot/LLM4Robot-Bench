"""Run one official PhysLadder episode behind a synchronous policy interface."""

import time
from dataclasses import asdict
from pathlib import Path

from robot_tasks.backends.isaacsim import IsaacSimBackend
from robot_tasks.config import ExecutionSettings
from robot_tasks.recording import EpisodeRecorder, write_json
from robot_tasks.robot_roles import FixedArmMonitor
from robot_tasks.robots.adapters import R5Adapter
from robot_tasks.robots.preparation import preparation_action
from robot_tasks.runner import EpisodeLimit, validate_action
from robot_tasks.types import Action, Assessment, EvaluationState, Feedback, Observation


TERMINAL = {"succeeded", "failed", "invalid"}


class R5Host:
    """Use native actions, observations, scoring, and motion planning.

    The caller supplies the official task's prepared config. All methods run
    on the simulator thread. Keep this host and its evaluator on the trusted
    side of the transport and expose only the intended observation data.
    """

    def __init__(self, config, spec, output):
        if spec.factory is None:
            raise ValueError(f"Task {config.experiment_id} has no simulator factory")
        self.config = config
        self.options = ExecutionSettings.from_config(config)
        self.backend = IsaacSimBackend()
        self.robot = R5Adapter()
        self.task = spec.factory()
        self.output = Path(output)
        self.recorder = EpisodeRecorder(
            self.output.parent, config, "simulation", config.max_steps, run_directory=self.output
        )
        self.backend.run_directory = self.output
        self.role_monitor = FixedArmMonitor(config, self.options.fixed_arm_tolerance_rad)
        self.assessment = Assessment("not_evaluated", "Episode has not been evaluated")
        self.feedback = Feedback("not_initialized")
        self.ticks = self.decisions = self.executed = self.rejected = self.timeouts = 0
        self.initial = {}
        self._started = None
        self._ready = self._closed = False
        self._observation = None

    def reset(self) -> Observation:
        if self._started is not None or self._closed:
            raise RuntimeError("Use a fresh R5Host for each simulator episode")
        self._started = time.monotonic()
        self.backend.open(self.config)
        self.robot.initialize(self.backend, self.config)
        self.task.build_scene(self.backend, self.config)
        self.backend.reset(self.config.seed)
        self.task.reset(self.backend, self.config.seed)
        self.robot.reset(self.config.seed)
        self.feedback = self.robot.feedback()
        for _ in range(self.options.settle_steps):
            self._tick(phase="settle", score=False)
        self._prepare()
        initialize = getattr(self.task, "initialize_episode", None)
        if initialize is not None:
            self.recorder.event({"event": "task_initialization_start", "model_generated": False})
            initialize(self.backend, self.robot, self._tick)
            self.recorder.event({"event": "task_initialization_complete", "model_generated": False})
        self.initial = self._robot_record()
        self._evaluate()
        if self.backend.scene_report:
            write_json(self.output / "scene.json", self.backend.scene_report)
            write_json(self.output / "import.json", self.backend.import_report)
            self.backend.save_scene(self.output / "scene.usda")
        self._ready = True
        observation = self.observe()
        self.recorder.event({"event": "reset", "observation": self.recorder.observation(observation, 0)})
        return observation

    def _check_budget(self):
        if self.config.max_wall_time_s > 0 and time.monotonic() - self._started >= self.config.max_wall_time_s:
            raise EpisodeLimit("wall_time_limit")
        if self.config.max_steps and self.ticks >= self.config.max_steps:
            raise EpisodeLimit("max_steps")

    def _prepare(self):
        self._check_budget()
        action = preparation_action(self.config)
        validate_action(action, self.config)
        self.recorder.event({"event": "preparation_start", "action": asdict(action), "model_generated": False})
        self.robot.apply(action)
        if not self._settle_action(self.options.max_action_steps, phase="preparation", score=False):
            self.robot.on_action_timeout()
            raise RuntimeError("Fixed startup preparation did not settle")
        self.recorder.event({"event": "preparation_complete", "time_s": self.backend.time_s(),
                             "feedback": asdict(self.feedback), "robot": self._robot_record()})

    def _robot_record(self):
        return {arm: asdict(state) for arm, state in self.robot.state().items()}

    def _evaluate(self):
        robot_state = self.robot.state()
        state = EvaluationState({
            **self.backend.evaluation_state().values,
            "simulation_time_s": self.backend.time_s(),
            "robot": robot_state,
        })
        assessment = self.task.evaluate(state, self.robot.feedback())
        self.assessment = self.role_monitor.update(robot_state, assessment)

    def _tick(self, *, phase="execution", score=True):
        self._check_budget()
        self.backend.step(self.config.control_dt_s)
        self.ticks += 1
        self.feedback = self.robot.feedback()
        self._observation = None
        if self.feedback.status == "error":
            raise RuntimeError(f"Robot execution failed: {self.feedback.message}")
        if score:
            self._evaluate()
        self.recorder.event({"event": "physics", "tick": self.ticks, "phase": phase,
                             "time_s": self.backend.time_s(), "feedback": asdict(self.feedback),
                             "robot": self._robot_record(), "evaluation": asdict(self.assessment)})

    def _settle_action(self, ticks, *, phase="execution", score=True, wait=False):
        stable = 0
        for _ in range(ticks):
            self._tick(phase=phase, score=score)
            if score and self.assessment.status in TERMINAL:
                break
            if self.feedback.status == "collision_blocked":
                self.recorder.event({"event": "collision_blocked", "step": self.decisions,
                                     "collision": self.robot.collision_stop})
                break
            stable = stable + 1 if self.feedback.status == "completed" else 0
            if not wait and stable >= self.options.completion_samples:
                return True
        return False

    def observe(self) -> Observation:
        self._require_ready()
        if self._observation is None:
            self._observation = Observation(
                self.backend.time_s(),
                self.backend.capture_rgb(),
                self.robot.state() if self.config.include_robot_state else {},
                self.feedback if self.config.include_feedback else Feedback("not_provided"),
            )
        return self._observation

    def _require_ready(self):
        if not self._ready or self._closed:
            raise RuntimeError("Reset the simulator host before using the episode")

    def execute(self, action: Action) -> Feedback:
        self._require_ready()
        validate_action(action, self.config)
        if action.request_stop or action.depth_queries:
            raise ValueError("Use observation and success APIs separately from motion and wait actions")
        if self.assessment.status in TERMINAL:
            return Feedback("episode_terminal", "The task evaluator has ended this episode")
        self._check_budget()
        self.decisions += 1
        self.recorder.event({"event": "decision", "step": self.decisions, "action": asdict(action)})
        self._observation = None
        try:
            self.robot.apply(action)
        except ValueError:
            self.feedback = self.robot.feedback()
            if self.feedback.status != "rejected":
                raise
            self.rejected += 1
            self._record_observation("action_rejected", action)
            return self.feedback

        plan = self.robot.last_plan
        if isinstance(plan, dict) and plan.get("paths"):
            self.recorder.event({"event": "motion_plan", "step": self.decisions, **plan})
        self.executed += bool(action.commands)
        ticks = self.options.max_action_steps if action.commands else self.options.wait_steps
        complete = self._settle_action(ticks, wait=not action.commands)
        if (action.commands and not complete and self.feedback.status == "executing"
                and self.assessment.status not in TERMINAL):
            self.timeouts += 1
            self.robot.on_action_timeout()
            self.feedback = Feedback(
                "action_timeout", "Target did not settle within the per-action budget",
                {**self.feedback.metrics, "last_status": self.feedback.status},
            )
        self._record_observation("transition", action)
        return self.feedback

    def _record_observation(self, event, action):
        self.recorder.event({"event": event, "step": self.decisions, "action": asdict(action),
                             "observation": self.recorder.observation(self.observe(), self.decisions),
                             "evaluation": asdict(self.assessment)})

    def check_success(self) -> bool:
        return self.assessment.status == "succeeded"

    def close(self, *, status="finished", reason="host_closed", error=None):
        """Write final evidence before Kit shutdown and release the planner."""
        if self._closed:
            return
        try:
            if self.assessment.status == "invalid" and status == "finished":
                status = "invalid"
            evaluated = self._ready and status == "finished" and self.assessment.status != "not_evaluated"
            self.recorder.finish({
                "task_id": self.config.experiment_id, "mode": "simulation", "status": status,
                "termination_reason": reason, "completed_steps": self.ticks, "decisions": self.decisions,
                "executed_actions": self.executed, "rejected_actions": self.rejected,
                "action_timeouts": self.timeouts, "task_evaluated": evaluated,
                "evaluation_validity": "invalid" if status == "invalid" else "valid" if evaluated else "not_evaluated",
                "evaluation_protocol": "synchronous_policy_host", "assessment": asdict(self.assessment),
                "success": self.check_success() if evaluated else None, "error": error,
                "wall_time_s": time.monotonic() - self._started if self._started is not None else 0.0,
                "simulation_time_s": self.backend.time_s(), "initial_robot": self.initial,
                "final_robot": self._robot_record() if self._ready else {},
                "video_status": "not_requested", "videos": {},
            })
        finally:
            self._closed = True
            try:
                self.robot.close()
            finally:
                self.backend.close()
