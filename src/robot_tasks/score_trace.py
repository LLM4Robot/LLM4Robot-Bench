"""Streaming evidence from the scoring boundary. This channel is private to evaluation."""

from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path

import numpy as np

from .config import ExecutionSettings
from .robot_roles import FixedArmMonitor
from .tasks.bench.observer_contact import ObserverContactMonitor
from .tasks.completion import check_home
from .types import ArmState


@dataclass(frozen=True)
class ScoreRules:
    completion: dict
    homes: dict
    fixed_arms: tuple
    tolerance: float
    enforce: bool

    @classmethod
    def from_config(cls, config):
        execution = ExecutionSettings.from_config(config)
        return cls(config.raw.get("completion", {}), {m.name: m.home_positions_rad
                   for m in config.robot.mounts}, config.fixed_arms,
                   execution.fixed_arm_tolerance_rad, execution.fixed_arm_drift_policy == "fail")


def measure_sample(scene, now, robot, *, observer=True):
    measurements = scene.measure()
    contacts = getattr(scene, "observer_evidence", None) if observer else None
    return {"time_s": now, "objects": measurements, "observer": contacts() if contacts else {},
            "joints": {arm: state.joint_positions_rad for arm, state in robot.items()}}


def robot_state(sample):
    return {arm: ArmState(joint_positions_rad=tuple(q)) for arm, q in sample["joints"].items()}


def evaluate_sample(evaluator, observer, sample, rules):
    now = sample["time_s"]
    physical = evaluator.update(now, sample["objects"])
    assessed = check_home(physical, robot_state(sample), rules.completion, rules.homes)
    return observer.update(now, sample["observer"], assessed) if observer is not None else assessed


def json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported evidence type: {type(value).__name__}")


def restore_spec(data):
    from .tasks.bench.spec import BenchSpec, Joint
    from .tasks.l1.specs import Article, Design, Part

    design = dict(data["design"])
    design["articles"] = tuple(Article(**{**a, "parts": tuple(Part(**p) for p in a["parts"])})
                               for a in design["articles"])
    design["fixtures"] = tuple(Part(**p) for p in design["fixtures"])
    return BenchSpec(**{**data, "design": Design(**design), "arms": tuple(data["arms"]),
                        "joints": tuple(Joint(**j) for j in data["joints"])})


class ScoreTrace:
    def __init__(self, directory, task, experiment_id):
        header = {"schema": 1, "task": experiment_id, "spec": asdict(task.evaluator.spec),
                  "rules": asdict(task.score_rules), "initial": getattr(task.scene, "initial", {}),
                  "evaluator": type(task.evaluator).__name__}
        self.handle = gzip.open(directory / "score_evidence.jsonl.gz", "xt", compresslevel=1)
        self.count = 0
        self.last_time = None
        try:
            self.write({"header": header})
        except Exception:
            self.handle.close()
            raise

    def write(self, row):
        self.handle.write(json.dumps(row, default=json_value, allow_nan=False,
                                     separators=(",", ":")) + "\n")

    def sample(self, sample):
        if sample is not None and self.last_time != sample["time_s"]:
            self.write(sample)
            self.last_time = sample["time_s"]
            self.count += 1

    def close(self):
        try:
            self.write({"samples": self.count})
        finally:
            self.handle.close()


def replay(directory):
    """Re-evaluate a completed trace using the same evaluator and runner role checks."""
    from .tasks.bench.evaluation import BenchEvaluator
    from .tasks.bench.orange_evaluation import OrangeEvaluator
    from .tasks.screw.nut import NutEvaluator

    result = json.loads((directory / "result.json").read_text())
    if not result.get("task_evaluated") or result.get("recovery"):
        raise ValueError("Expected a complete, evaluated standalone episode")
    with gzip.open(directory / "score_evidence.jsonl.gz", "rt") as stream:
        first = stream.readline()
        if not first:
            raise ValueError("Empty evidence trace")
        header = json.loads(first)["header"]
        if header["schema"] != 1 or header["task"] != result["task_id"]:
            raise ValueError("Trace and result identity mismatch")
        rules = ScoreRules(**header["rules"])
        fixed = FixedArmMonitor(rules, rules.tolerance, enforce=rules.enforce)
        spec = restore_spec(header["spec"])
        kind = header["evaluator"]
        if kind == "BenchEvaluator":
            evaluator = BenchEvaluator(spec, header["initial"])
        elif kind == "OrangeEvaluator":
            evaluator = OrangeEvaluator(spec)
        elif kind == "NutEvaluator":
            evaluator = NutEvaluator(spec)
        else:
            raise ValueError(f"Unsupported evaluator {kind}")
        observer = None if kind == "NutEvaluator" else ObserverContactMonitor()
        assessment = None
        count = 0
        for line in stream:
            sample = json.loads(line)
            if "samples" in sample:
                if sample["samples"] != count or stream.readline():
                    raise ValueError("Incorrect trace footer")
                break
            assessment = evaluate_sample(evaluator, observer, sample, rules)
            assessment = fixed.update(robot_state(sample), assessment)
            count += 1
        else:
            raise ValueError("Incomplete evidence trace")
    if assessment is None:
        raise ValueError("No scored observations")
    final = finish_assessment(assessment, True, result["termination_reason"])
    normalized = json.loads(json.dumps(asdict(final), default=json_value, allow_nan=False))
    success = final.status == "succeeded"
    return {"task": header["task"], "samples": count, "last_sample_status": assessment.status,
            "termination_reason": result["termination_reason"], "success": success,
            "matches_record": normalized == result["assessment"] and success == result["success"]}


def finish_assessment(assessment, evaluated, reason):
    from .types import Assessment
    if evaluated and assessment.status == "running":
        return Assessment("failed", f"Episode ended before success: {reason}", assessment.metrics)
    return assessment
