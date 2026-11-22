"""Explicit adapter settings; no credentials are stored here."""
from pathlib import Path
import json
import os
import sys

ADAPTER_DIR = Path(__file__).resolve().parent
ADAPTER_ROOT = ADAPTER_DIR.parent
DEFAULT_BENCH = Path(os.environ.get("ROBOICL_BENCHMARK", ADAPTER_DIR.parents[3])).expanduser().resolve()
ROOT = Path(os.environ.get("ROBOICL_ROOT", DEFAULT_BENCH.parent / "RoboICL")).expanduser().resolve()
POLICY_PYTHON = Path(os.environ.get("ROBOICL_POLICY_PYTHON", ROOT / ".venv-policy/bin/python")).expanduser()


def add_benchmark(path):
    path = Path(path).resolve()
    if not (path / "src/robot_tasks/runner.py").is_file():
        raise ValueError(f"Not an LLM4Robot-Bench checkout: {path}")
    sys.path.insert(0, str(path / "src"))
    return path


def harness(horizon=5):
    if type(horizon) is not int or not 1 <= horizon <= 64:
        raise ValueError("horizon must be in [1, 64]")
    try:
        shared = json.loads((ROOT / "configs/shared_harness.json").read_text(encoding="utf-8"))
        protocol = json.loads((ROOT / "configs/protocols/zero_shot_b25.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Set ROBOICL_ROOT to the pinned RoboICL checkout: {ROOT}") from exc
    shared.update(protocol["harness_overrides"])
    # RoboDojo's task-horizon map does not contain LLM4Robot tasks. This is an
    # explicit adapter setting, never an inferred equivalence between tasks.
    shared.update(predict_horizon=horizon, execute_horizon=horizon,
                  ik_continuity_guard=False, max_turns=None, max_seconds=None)
    return shared


def experiment_protocol(gravity_compensation=None):
    base = 'roboicl-zero-shot-b25-llm4robotbench-v1'
    if gravity_compensation is None:
        return base
    return base + ('-gravity-on' if gravity_compensation else '-gravity-off')


def batch_selection(all_tasks, selection='', gravity='native'):
    tasks = selection.split() if selection.strip() else list(all_tasks)
    if len(tasks) != len(set(tasks)) or any(task not in all_tasks for task in tasks):
        raise ValueError('Batch tasks must be unique public task IDs from the checked suite')
    if gravity not in {'native', 'on', 'off'}:
        raise ValueError('ROBOICL_BATCH_GRAVITY must be native, on or off')
    return tasks, {'native': None, 'on': True, 'off': False}[gravity]
