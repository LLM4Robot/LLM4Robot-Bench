"""Simulation bridge: the ONLY layer that imports robot_tasks / Isaac Sim.

It translates a controller.MotionIntent into native robot_tasks Actions and
drives the simulator.  No key handling, pose math or speed logic lives here, so
editing the control chain never touches this file (or any robot_tasks code).

To target a different simulator, replace this bridge and keep the controller.
"""

from dataclasses import replace
from pathlib import Path


class R5Bridge:
    def __init__(self, config_path, *, gui=False, timeout_s=0.0, jog_ticks=24,
                 gpu=None, stream_port=0, stream_address="", stream_media_port=0):
        self.config_path = Path(config_path).expanduser().resolve()
        self.gui = gui
        self.timeout_s = timeout_s
        self.jog_ticks = jog_ticks
        self.gpu = gpu
        self.stream_port = stream_port
        self.stream_address = stream_address
        self.stream_media_port = stream_media_port
        self.config = None
        self.spec = None
        self.backend = None
        self.robot = None
        self.task = None
        self._types = None

    # ---- lifecycle ------------------------------------------------------- #
    def open(self):
        from robot_tasks.config import load_config
        from robot_tasks.registry import get_spec
        from robot_tasks.backends.isaacsim import IsaacSimBackend
        from robot_tasks.robots.adapters import R5Adapter
        from robot_tasks.robots.control import normalized_to_width
        from robot_tasks.robots.preparation import preparation_action
        from robot_tasks.runner import validate_action
        from robot_tasks.types import Action, ArmCommand

        self._types = (Action, ArmCommand)
        self._normalized_to_width = normalized_to_width
        self._validate_action = validate_action

        config = load_config(self.config_path)
        sim_overrides = {}
        if self.gui:
            sim_overrides["headless"] = False
        if self.gpu is not None:
            # Runtime-only GPU selection via config override; never edits files.
            sim_overrides["active_gpu"] = self.gpu
            sim_overrides["physics_gpu"] = 0
        if self.stream_port > 0:
            # Runtime-only livestream enable; the settings fields are parsed by
            # SimulationSettings.from_config and consumed by application_config.
            sim_overrides["livestream_port"] = self.stream_port
            sim_overrides["livestream_public_address"] = self.stream_address
            if self.stream_media_port > 0:
                sim_overrides["livestream_media_port"] = self.stream_media_port
        if sim_overrides:
            raw = {**config.raw, "simulation": {**config.raw["simulation"], **sim_overrides}}
            config = replace(config, raw=raw)
        spec = get_spec(config)
        if not spec.factory:
            raise ValueError(f"Task {config.task_id} has no scene factory; pick an R5 config")
        self.config, self.spec = config, spec

        backend = IsaacSimBackend()
        robot = R5Adapter()
        backend.open(config)
        try:
            robot.initialize(backend, config)
            task = spec.factory()
            task.build_scene(backend, config)
            backend.reset(config.seed)
            task.reset(backend, config.seed)
            robot.reset(config.seed)
        except Exception:
            robot.close()
            backend.close()
            raise
        self.backend, self.robot, self.task = backend, robot, task

        prep = preparation_action(config)
        self._validate_action(prep, config)
        robot.apply(prep)
        for _ in range(20):
            backend.step(config.control_dt_s)
            if robot.feedback().status == "completed":
                break
        return self

    @property
    def control_dt(self):
        return self.config.control_dt_s

    def command_arms(self):
        return self.config.command_arms

    def measured_pose(self, arm):
        pose = self.robot.state()[arm].tcp_pose_world_wxyz
        return tuple(float(v) for v in pose) if pose is not None else None

    def capture_rgb(self):
        """Return the framed RGBFrame tuple from the simulator's cameras."""
        return self.backend.capture_rgb()

    # ---- actuation ------------------------------------------------------- #
    def apply(self, intent):
        """Apply a MotionIntent; returns a short log string or None."""
        Action, ArmCommand = self._types
        arm = intent.arm
        if arm is None:
            return None
        commands = []
        if intent.target_pose is not None:
            commands.append(ArmCommand(arm, "cartesian_pose", intent.target_pose, "world"))
        if intent.grip is not None:
            width = self._normalized_to_width(self.config.robot, intent.grip)
            commands.append(ArmCommand(arm, "gripper", (width,)))
        if not commands:
            return None
        # A single unreachable/unsafe jog target must not tear down the whole
        # teleop session. The adapter retains the previous targets on rejection
        # (see adapters.py: "Retain previous targets for BOTH arms"), so skipping
        # this one step and advancing physics is safe. PlanningFailure subclasses
        # ValueError, so catching ValueError here covers IK/collision/reach
        # rejections without swallowing unrelated errors.
        try:
            self.robot.apply(Action(tuple(commands), self.config.control_dt_s))
        except ValueError as exc:
            diagnostic = getattr(exc, "diagnostic", None)
            code = diagnostic.get("code", "invalid_target") if isinstance(diagnostic, dict) else type(exc).__name__
            self.backend.step(self.config.control_dt_s)  # keep scene alive
            return f"REJECT arm={arm} code={code} ({str(exc)[:80]})"
        for _ in range(self.jog_ticks):
            self.backend.step(self.config.control_dt_s)
            if self.robot.feedback().status in ("completed", "collision_blocked"):
                break
        pos = tuple(round(float(x), 3) for x in intent.target_pose[:3]) if intent.target_pose else None
        return f"arm={arm} tcp={pos} grip={intent.grip}"

    def idle_step(self):
        """Advance physics with no command so the scene stays live."""
        self.backend.step(self.config.control_dt_s)

    def close(self):
        try:
            if self.robot is not None:
                self.robot.close()
        finally:
            if self.backend is not None:
                self.backend.close()
            self.robot = self.backend = None
