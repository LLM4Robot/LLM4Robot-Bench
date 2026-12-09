"""Read the shared production episode budget from the Direct workflow."""

import tomllib
from functools import lru_cache

from .paths import PROJECT_ROOT


@lru_cache(maxsize=1)
def default_budget():
    with (PROJECT_ROOT / "configs/workflows/gpt_default.toml").open("rb") as stream:
        workflow = tomllib.load(stream)
    return workflow["execution"]["max_decisions"], workflow["runtime"]["max_wall_time_s"]
