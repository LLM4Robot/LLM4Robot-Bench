"""Scene-owned V2 task contracts. Discovery reads metadata only; no Isaac or asset I/O."""

import json
import tomllib
from pathlib import Path

from .paths import PROJECT_ROOT

ROOT = PROJECT_ROOT / "configs/scenarios"
SIMULATION_OVERRIDES = {"camera_position", "camera_target", "camera_resolution",
                        "camera_intrinsics", "camera_reference_frame", "environment"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index(root=None):
    root = ROOT if root is None else root
    entries = {}
    for path in sorted(root.glob("*/tasks/*.json")):
        data = read(path)
        scene_id = path.parent.parent.name
        key = data["id"]
        if key != f"{scene_id}.{path.stem}" or key in entries:
            raise ValueError(f"Invalid or duplicate scenario ID {key} in {path}")
        entries[key] = (path, data)
    return entries


def describe(key, root=None):
    root = ROOT if root is None else root
    entries = index(root)
    if key not in entries:
        raise ValueError(f"Unknown scene task: {key}")
    path, task = entries[key]
    scene = read(path.parent.parent / "scene.json")
    platforms = read(root / "platforms.json")
    assets = read(root / "assets.json")
    criteria = read(root / "criteria.json")
    if scene["id"] != path.parent.parent.name:
        raise ValueError(f"{key}: scene ID differs from directory")
    missing = set(scene["assets"]) - assets.keys()
    if missing:
        raise ValueError(f"{key}: unknown scene assets {sorted(missing)}")
    platform = platforms[scene["platform"]]
    with (PROJECT_ROOT / platform["workflow"]).open("rb") as stream:
        defaults = tomllib.load(stream)
    stages = task.get("stages", [])
    if task["kind"] == "sequence":
        if not stages or len(stages) != len(set(stages)):
            raise ValueError(f"{key}: expected distinct ordered stages")
        for stage in stages:
            child = entries.get(stage)
            if not child or child[0].parent != path.parent or child[1]["kind"] != "operation":
                raise ValueError(f"{key}: invalid stage {stage}")
    elif task["kind"] != "operation" or stages or task.get("level") not in ("L1", "L2", "L3"):
        raise ValueError(f"{key}: invalid operation metadata")
    required = task["required"]
    if not required or len(required) != len(set(required)) or set(required) - criteria.keys():
        raise ValueError(f"{key}: invalid scoring criteria")
    if not set(task.get("assets", [])) <= set(scene["assets"]):
        raise ValueError(f"{key}: asset outside scene")
    settings = dict(defaults["simulation"])
    for owner in (scene, task):
        override = owner.get("overrides", {})
        if set(override) - SIMULATION_OVERRIDES:
            raise ValueError(f"{key}: unsupported simulation override")
        settings.update(override)
    return {"task": task, "scene": scene, "platform": platform, "simulation": settings,
            "assets": {k: assets[k] for k in task.get("assets", scene["assets"])},
            "criteria": {k: criteria[k] for k in required},
            "budget": {"max_calls": defaults["execution"]["max_decisions"],
                       "wall_time_s": defaults["runtime"]["max_wall_time_s"]}}


def runtime_binding(key):
    """Resolve a selected, implemented contract to its repository-owned adapter."""
    from importlib import import_module
    from .registry import TaskSpec

    entries = index()
    if key not in entries:
        raise ValueError(f"Unknown task ID: {key}")
    path, task = entries[key]
    if task["status"] != "implemented":
        raise ValueError(f"{key}: scene contract only; physical implementation pending")
    # Module names come only from the installed scenario's directory and file stem.
    scene = path.parent.parent.name
    module = path.stem.replace("-", "_")
    if not scene.isidentifier() or not module.isidentifier():
        raise ValueError(f"{key}: invalid adapter name")
    adapter = import_module(f"robot_tasks.tasks.scenarios.{scene}.{module}").Task
    config_path = path.parent.parent / "runtime" / (path.stem + ".toml")
    return TaskSpec(key, task["name"], adapter, (1, 2), True, task["success"], config_path)


def apply_contract(raw, details):
    """Fill scientific fields from the task contract; reject conflicting frozen copies."""
    task = details["task"]
    platform = details["platform"]
    for field in ("name", "instruction"):
        if field in raw["task"] and raw["task"][field] != task[field]:
            raise ValueError(f"{task['id']}: {field} differs from the scene contract")
        raw["task"][field] = task[field]
    raw.setdefault("workflow_profile", str(PROJECT_ROOT / platform["workflow"]))
    raw["robot"].setdefault("profile", str(PROJECT_ROOT / platform["robot"]))
    sim = raw.setdefault("simulation", {})
    sim.setdefault("camera_profile", str(PROJECT_ROOT / platform["camera"]))
    for owner in (details["scene"], task):
        for field in owner.get("overrides", {}):
            value = details["simulation"][field]
            if field in sim and sim[field] != value:
                raise ValueError(f"{task['id']}: {field} differs from the scene contract")
            sim[field] = value


def verdict(required, observations):
    """Each observable is True, False, or unknown. Missing evidence stays unknown."""
    values = [observations.get(key) for key in required]
    if not values or any(value is not None and type(value) is not bool for value in values):
        raise ValueError("Expected a nonempty set of boolean or missing observations")
    if False in values:
        return "failed"
    return "insufficient_evidence" if None in values else "succeeded"


class SequenceProgress:
    """One instance per continuous episode. Stage and terminal evidence are distinct."""

    def __init__(self, key, episode_id, root=ROOT):
        self.task = describe(key, root)["task"]
        if self.task["kind"] != "sequence" or not episode_id:
            raise ValueError("Expected a sequence and a nonempty episode ID")
        self.stages = [(stage, describe(stage, root)["task"]["required"])
                       for stage in self.task["stages"]]
        self.episode_id = episode_id
        self.completed = []
        self.last_time = None
        self.finished = False

    def observe(self, episode_id, time_s, evidence, *, final=False):
        from math import isfinite

        if self.finished:
            raise ValueError("Sequence already ended")
        if episode_id != self.episode_id or not isfinite(time_s) or (
                self.last_time is not None and time_s <= self.last_time):
            raise ValueError("Sequence observations must advance in the same episode")
        self.last_time = time_s
        if len(self.completed) < len(self.stages):
            stage, required = self.stages[len(self.completed)]
            if verdict(required, evidence) == "succeeded":
                self.completed.append(stage)
        status = "running"
        if final:
            self.finished = True
            status = verdict(self.task["required"], evidence)
            if len(self.completed) != len(self.stages) and status == "succeeded":
                status = "insufficient_evidence"
        return {"stages_completed": tuple(self.completed), "status": status}
