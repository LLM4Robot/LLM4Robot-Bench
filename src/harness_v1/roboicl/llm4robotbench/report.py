"""Numeric success-rate tables from explicit formal run directories only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from .metrics import cell

GROUP_FIELDS = ("task_id", "model", "protocol", "horizon", "reasoning_effort", "model_call_cap",
                "model_budget_basis", "wall_time_cap_s", "task_config_sha256", "harness_sha256", "robot_gravity_compensation")


def rate_table(records):
    groups = defaultdict(list)
    for result in records:
        if result.get("debug_fixture"):
            continue
        groups[tuple(result.get(k) for k in GROUP_FIELDS)].append(result)
    lines = ["| 任务 | 模型 | 协议 | 动作长度 | 思考强度 | 调用上限/口径 | 时间上限(s) | 配置SHA/策略SHA | 重力补偿 | 成功数 | 执行数 | 原生成功率 | 未取得有效任务结果数 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, results in groups.items():
        successes = sum(r.get("success") is True for r in results)
        unscored = sum(r.get("success") is None for r in results)
        # All retained attempts remain in the denominator. Unscored infrastructure
        # errors/interruptions are visible; no hidden exclusion inflates success.
        values = [*key[:5], f"{key[5]}/{key[6]}", key[7], f"{key[8]}/{key[9]}", key[10],
                  successes, len(results), f"{successes / len(results):.2%}", unscored]
        lines.append("| " + " | ".join(map(cell, values)) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Formal output roots or completion.json files")
    parser.add_argument("--output", type=Path, help="Optional new Markdown file; otherwise print")
    args = parser.parse_args()
    paths = set()
    for path in args.runs:
        found = [path] if path.is_file() else list(path.rglob("completion.json"))
        if not found:
            parser.error(f"No completion records in {path}; unrecorded attempts cannot be counted")
        paths.update(p.resolve() for p in found)
    table = rate_table([json.loads(path.read_text()) for path in sorted(paths)])
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(table)
    else:
        print(table, end="")


if __name__ == "__main__":
    main()
