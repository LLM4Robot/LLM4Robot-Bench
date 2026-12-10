#!/usr/bin/env python3
"""Plan or run GPT Direct on frozen benchmark tasks, with three same-seed repeats."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robot_tasks.budget import default_budget
from robot_tasks.suites import release_members

MODEL = ROOT / "configs/models/gpt.toml"
MAX_CALLS, WALL_TIME_S = default_budget()
SEED = 0
REPEATS = 3


def baseline_tasks():
    return [row["id"] for row in release_members("all")]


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", help="Task IDs; default all implemented L tasks")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=("gpt",),
                        default=["gpt"])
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
    commands = gpt_commands(tasks, args.output)

    plan = {
        "schema_version": 1,
        "seed": SEED, "repeats": REPEATS,
        "wall_time_s": WALL_TIME_S, "max_calls": MAX_CALLS,
        "model": str(MODEL),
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
