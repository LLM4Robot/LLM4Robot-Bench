#!/usr/bin/env bash
# Launcher for the keyboard teleop test mode.
# Can be run from ANY directory: it cd's to the repo root on its own.
# Usage:  bash /path/to/tools/teleop.sh [cli args...]
# Example: bash tools/teleop.sh --arm right --gui --step-m 0.008 --timeout-s 120
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Pick the Python that actually has Isaac Sim + numpy. Do NOT blindly fall back
# to /usr/bin/python3: on this machine it has neither and import fails.
# Override explicitly with TELEOP_PYTHON=/path/to/python.
has_isaac() { "$1" -c "import isaacsim, numpy" >/dev/null 2>&1; }
CANDIDATES=(
  "${TELEOP_PYTHON:-}"
  "/data/isaac/venv51/bin/python"
  "$(command -v python 2>/dev/null || true)"
  "$(command -v python3 2>/dev/null || true)"
)
PY=""
for c in "${CANDIDATES[@]}"; do
  [[ -n "$c" && -x "$c" ]] || continue
  if has_isaac "$c"; then PY="$c"; break; fi
done
if [[ -z "$PY" ]]; then
  echo "[teleop] ERROR: no Python with isaacsim+numpy found. Tried: ${CANDIDATES[*]}" >&2
  echo "[teleop] Set TELEOP_PYTHON=/path/to/isaac/python and retry." >&2
  exit 1
fi
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1

# Lower cuRobo seed counts for responsive jogging. Only affects the planner
# subprocess launched by this teleop run, never the benchmark experiments.
# Override with GPT_BENCHMARK_IK_SEEDS / GPT_BENCHMARK_TRAJOPT_SEEDS if needed.
export GPT_BENCHMARK_IK_SEEDS="${GPT_BENCHMARK_IK_SEEDS:-6}"
export GPT_BENCHMARK_TRAJOPT_SEEDS="${GPT_BENCHMARK_TRAJOPT_SEEDS:-2}"

# The motion planner runs as a SEPARATE subprocess and needs its own Python
# with cuRobo installed (the Isaac runtime Python does not have cuRobo).
# Set by tools/setup_curobo.sh at /home/chenbo/llm4robot/runtime/r5-curobo.
# Override with GPT_BENCHMARK_PLANNER_PYTHON if yours lives elsewhere.
CUROBO_PY="/home/chenbo/llm4robot/runtime/r5-curobo/bin/python"
if [[ -z "${GPT_BENCHMARK_PLANNER_PYTHON:-}" && -x "$CUROBO_PY" ]]; then
  export GPT_BENCHMARK_PLANNER_PYTHON="$CUROBO_PY"
fi

# Default must be a standard benchmark task config (get_spec() recognizes it),
# and must have BOTH arms in command_arms. L2-02 has arms=(left,right).
# configs/checks/tuojing_lab.toml is integrationtest-only and get_spec() rejects it.
DEFAULT_CONFIG="configs/tasks/l2_02_middle_book_extraction.toml"
has_config=0
for a in "$@"; do [ "$a" = "--config" ] && has_config=1; done
ARGS=()
if [ "$has_config" -eq 0 ]; then
  ARGS+=("--config" "$DEFAULT_CONFIG")
fi

echo "[teleop] repo    = $REPO_ROOT"
echo "[teleop] python  = $PY  (Isaac Sim + robot_tasks)"
echo "[teleop] planner = ${GPT_BENCHMARK_PLANNER_PYTHON:-<unset: uses main python>}  (cuRobo)"
echo "[teleop] config  = ${DEFAULT_CONFIG} (override with --config)"
echo "[teleop] control chain: tools/teleop/controller.py  (no robot_tasks dependency)"
echo "[teleop] sim bridge:    tools/teleop/r5_bridge.py   (only robot_tasks importer)"

exec "$PY" tools/teleop_keyboard.py "${ARGS[@]}" "$@"
