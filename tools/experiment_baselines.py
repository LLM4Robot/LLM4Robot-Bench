#!/usr/bin/env python3
"""Plan/no-op or run the two no-skill baselines with three same-seed repeats.

GPT Direct uses the stock batch runner. ASPIRE System2 uses the pinned upstream
adapter and is launched one episode per (task, repeat); the caller supplies the
external model client that connects to the MCP port. No skill library is loaded
in either condition.
"""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

WORKFLOW = ROOT / "configs/workflows/gpt_90min_150calls.toml"
MODEL = ROOT / "configs/models/gpt.toml"
UPSTREAM = ROOT.parent / "upstream_ASPIRE"
WALL_TIME_S = 5400.0
MAX_CALLS = 150
SEED = 0
REPEATS = 3
ASP_COMMIT = "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"


def _registry():
    """Import the registry once; assets are required for task construction."""
    from robot_tasks.registry import TASKS
    from robot_tasks.task_ids import public_task_id
    return TASKS, public_task_id


def task_config_path(task):
    """Resolve a public task ID to the registry's default config."""
    TASKS, public = _registry()
    for spec in TASKS.values():
        if public(spec.task_id) == task:
            return spec.default_config
    raise ValueError(f"No task config for {task}")


def baseline_tasks():
    """All implemented benchmark tasks (original + variant01), excluding the dev check task."""
    TASKS, public = _registry()
    return sorted(public(spec.task_id) for spec in TASKS.values()
                  if spec.implemented and public(spec.task_id).startswith("L"))


def gpt_commands(tasks, output):
    commands = []
    for repeat in range(1, REPEATS + 1):
        for task in tasks:
            commands.append({
                "condition": "gpt_direct_no_skill",
                "task": task,
                "repeat": repeat,
                "argv": [sys.executable, str(ROOT / "tools/batch_run.py"),
                         "--tasks", task,
                         "--model-config", str(MODEL),
                         "--max-calls", str(MAX_CALLS),
                         "--wall-time-s", str(int(WALL_TIME_S)),
                         "--seed", str(SEED),
                         "--output", str(output / "gpt_direct_no_skill" / f"repeat{repeat}" / task)],
            })
    return commands


def aspire_commands(tasks, output):
    """ASPIRE has no wall-time CLI flag; pin a task config with the 90-min profile."""
    commands = []
    config_dir = output / "configs_aspire"
    config_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        source = task_config_path(task)
        text = source.read_text(encoding="utf-8")
        # Resolve all file references against the source directory so the
        # generated TOML can live in the experiment output directory.
        import re
        for key in ("workflow_profile", "profile", "camera_profile", "model_config"):
            pattern = re.compile(rf'(?m)^({key}\s*=\s*)"([^"]+)"')
            text = pattern.sub(
                lambda match, k=key: (f'{match.group(1)}"{WORKFLOW.as_posix()}"'
                                      if k == "workflow_profile" else
                                      f'{match.group(1)}"{(source.parent / match.group(2)).resolve().as_posix()}"'),
                text)
        # A task-level [runtime] overrides the profile; force 90 minutes there too.
        if re.search(r'(?m)^\[runtime\]\s*$', text):
            text = re.sub(r'(?m)^(max_wall_time_s\s*=\s*)[0-9.]+',
                          rf'\g<1>{WALL_TIME_S}', text)
        else:
            text += f'\n[runtime]\nmax_wall_time_s = {WALL_TIME_S}\n'
        (config_dir / f"{task}.toml").write_text(text, encoding="utf-8")
    for repeat in range(1, REPEATS + 1):
        for task in tasks:
            config = config_dir / f"{task}.toml"
            commands.append({
                "condition": "aspire_system2_no_skill",
                "task": task,
                "repeat": repeat,
                "argv": [sys.executable, "-m", "robot_tasks.aspire",
                         "--upstream", str(UPSTREAM),
                         "--system2-port", str(8765 + repeat - 1),
                         "--config", str(config),
                         "--seed", str(SEED),
                         "--max-decisions", str(MAX_CALLS),
                         "--output", str(output / "aspire_system2_no_skill" / f"repeat{repeat}" / task)],
            })
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", help="Task IDs; default all implemented L tasks")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=("gpt", "aspire"),
                        default=["gpt", "aspire"])
    parser.add_argument("--execute", action="store_true",
                        help="Execute the commands. Without it, only print the plan.")
    args = parser.parse_args()

    tasks = args.tasks or baseline_tasks()
    if not tasks:
        parser.error("No implemented tasks selected")
    known = set(baseline_tasks())
    unknown = sorted(set(tasks) - known)
    if unknown:
        parser.error(f"Unknown benchmark tasks: {unknown}")
    args.output.mkdir(parents=True, exist_ok=True)
    commands = []
    if "gpt" in args.conditions:
        commands += gpt_commands(tasks, args.output)
    if "aspire" in args.conditions:
        if not UPSTREAM.is_dir():
            parser.error(f"Pinned ASPIRE checkout missing: {UPSTREAM}")
        head = subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
        if head != ASP_COMMIT:
            parser.error(f"Unexpected ASPIRE revision {head}; expected {ASP_COMMIT}")
        commands += aspire_commands(tasks, args.output)

    plan = {
        "schema_version": 1,
        "seed": SEED, "repeats": REPEATS,
        "wall_time_s": WALL_TIME_S, "max_calls": MAX_CALLS,
        "workflow": str(WORKFLOW), "model": str(MODEL),
        "upstream": str(UPSTREAM) if UPSTREAM.is_dir() else None,
        "commands": [{**row, "shell": shlex.join(row["argv"])} for row in commands],
    }
    (args.output / "experiment_plan.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for row in plan["commands"]:
        print(row["shell"], flush=True)
    if not args.execute:
        return 0
    failed = False
    for row in commands:
        print(f"BASELINE_RUN {row['condition']} {row['task']} repeat={row['repeat']}", flush=True)
        code = subprocess.call(row["argv"], cwd=ROOT)
        failed = failed or code != 0
        if code in (130, -2):
            return 130
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
