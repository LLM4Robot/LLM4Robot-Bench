"""Shared task lifecycle; all manipulation decisions remain with the model."""

from dataclasses import replace

from .arm_selection import resolve_bench_spec
from .l2_protocol import uses_native_l2_protocol


class BenchTask:
    @staticmethod
    def prepare_config(config):
        from ...video_delivery import enabled, robot_profile
        if enabled(config):
            config = replace(config, robot=robot_profile(config.robot, config.scene_id))
        spec = resolve_bench_spec(config.raw["task"], config.robot)
        from ..completion import completion_instruction

        notes = ""
        if "arm_selection" in spec.parameters:
            notes = (f"\nEpisode arm assignment: use the {spec.arms[0].upper()} arm for manipulation "
                     f"and the {spec.observers[0].upper()} arm for observation only. "
                     "The manipulator was selected by initial proximity to the task object. "
                     "Keep these roles for this episode; the observation arm may move its camera "
                     "but must not touch or support props. Proximity is not proof of reachability; "
                     "use current observations and planner feedback to choose feasible actions.")
        from .english_reference import uses_reference
        reference = (uses_reference(config.raw["task"])
                     or config.raw["task"].get("prompt_protocol") in {
                         "user_jelly_variant_20261016_v1", "feishu_jelly_20261016_v1"})
        if uses_native_l2_protocol(config.task_id) and not reference:
            from .l2_protocol import OPERATING_NOTES

            notes = OPERATING_NOTES
        if (
            (config.task_id.startswith("L1-") or uses_native_l2_protocol(config.task_id))
            and config.raw.get("simulation", {}).get("environment") != "tuojing_lab_v4"
        ):
            raise ValueError(
                f"{config.task_id} uses the Tuojing laboratory layout; use its current task config"
            )
        if config.arms != spec.arms or config.observation_arms != spec.observers:
            raise ValueError(
                f"{config.task_id} requires manipulation={spec.arms}, observation={spec.observers}"
            )
        from .legacy_config import V1_EMPTY_HANDS, grasp_mode
        return replace(
            config,
            instruction=config.instruction + (
                "" if reference or spec.facts in config.instruction
                else "\nDeclared prop facts and guidance:\n" + spec.facts
            ) + notes + completion_instruction(config),
            grasp_check_mode=grasp_mode(config.task_id),
            initial_state_description=V1_EMPTY_HANDS,
        )

    def build_scene(self, backend, config):
        from .scene import BenchScene

        self.config = config
        self.spec = resolve_bench_spec(config.raw["task"], config.robot)
        if config.arms != self.spec.arms or config.observation_arms != self.spec.observers:
            raise ValueError("Scene arm roles differ from the prepared task configuration")
        from ...video_delivery import enabled
        if self.spec.mechanism == "native_fem_jelly_lift":
            from .jelly import JellyScene
            self.scene = JellyScene(backend, config, self.spec)
        elif enabled(config) and self.spec.mechanism != "native_fem_orange_lift":
            from .delivered_scene import DeliveredScene, DeliveredWipingScene
            cls = DeliveredWipingScene if config.task_id == "L2-07" else DeliveredScene
            self.scene = cls(backend, config, self.spec)
        elif self.spec.mechanism == "native_fem_orange_lift":
            from .orange_scene import OrangeScene

            self.scene = OrangeScene(backend, config, self.spec)
        elif self.spec.mechanism == "native_contact_wiping":
            from .wiping_scene import WipingScene

            self.scene = WipingScene(backend, config, self.spec)
        elif "native_instances" in self.spec.parameters:
            from .native_l2 import NativeL2Scene

            self.scene = NativeL2Scene(backend, config, self.spec)
        else:
            self.scene = BenchScene(backend, config, self.spec)
        if uses_native_l2_protocol(config.task_id):
            from .l2_protocol import PROTOCOL, protocol_metadata

            backend.scene_report["household"]["test_protocol"] = {
                **protocol_metadata(config), "scoring_version": self.spec.parameters.get(
                    "scoring_protocol", PROTOCOL["scoring_version"])}

    def reset(self, backend, seed):
        from .evaluation import BenchEvaluator

        from ...score_trace import ScoreRules
        self.score_rules = ScoreRules.from_config(self.config)
        self.last_sample = None
        self.scene.reset(seed)
        from .observer_contact import ObserverContactMonitor

        self.observer_monitor = ObserverContactMonitor()
        self._last_evaluation_time = self._last_assessment = None
        if self.spec.mechanism in {"native_fem_orange_lift", "native_fem_jelly_lift"}:
            from .orange_evaluation import OrangeEvaluator

            self.evaluator = OrangeEvaluator(self.spec)
        else:
            self.evaluator = BenchEvaluator(self.spec, self.scene.initial)

    def initialize_episode(self, backend, robot, tick):
        from .english_reference import initial_state_issue
        if self.spec.parameters.get("rose_source_cup"):
            issue = initial_state_issue(self.spec, self.scene.measure())
            if issue:
                raise RuntimeError(issue)
            from .startup_settling import settle_cup_flower

            backend.scene_report["household"]["initial_prop_settling"] = settle_cup_flower(self.scene, tick)
            issue = initial_state_issue(self.spec, self.scene.measure())
            if issue:
                raise RuntimeError(issue)
        if (self.spec.design.task_id == "L1-05"
                and not self.spec.parameters.get("rose_source_cup")):
            from .startup_settling import settle_rose

            backend.scene_report["household"]["initial_prop_settling"] = settle_rose(self.scene, tick)

    def evaluate(self, state, feedback):
        now = state.values["simulation_time_s"]
        # Cache the whole assessment, including observer-role checks. Polling a
        # paused frame must not re-run either stateful evaluator.
        if now == self._last_evaluation_time:
            return self._last_assessment
        from ...score_trace import measure_sample, evaluate_sample

        self.last_sample = measure_sample(self.scene, now, state.values["robot"])
        self._last_assessment = evaluate_sample(self.evaluator, self.observer_monitor,
                                                self.last_sample, self.score_rules)
        self._last_evaluation_time = now
        return self._last_assessment
