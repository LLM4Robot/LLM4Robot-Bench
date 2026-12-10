"""Frozen public experiments, separate from the development task catalogue."""

import json

from .paths import PROJECT_ROOT


def release_members(suite):
    filename = "v2.json" if suite == "v2" else "experiments.json"
    if suite not in {"original", "variant01", "all", "v2"}:
        raise ValueError(f"Unknown suite: {suite}")
    members = json.loads((PROJECT_ROOT / "configs/benchmark" / filename).read_text())["experiments"]
    if len({row["id"] for row in members}) != len(members):
        raise ValueError(f"Duplicate release entry in {filename}")
    if suite in {"original", "variant01"}:
        variant = suite == "variant01"
        members = [row for row in members if row["id"].endswith("_variant01") == variant]
    return sorted(members, key=lambda row: row["record_id"])
