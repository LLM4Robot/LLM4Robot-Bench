#!/usr/bin/env bash
# Serial full suite. Source the benchmark runtime environment before invoking.
# Credentials are inherited from the terminal, never written to the manifest.
set -euo pipefail
if [[ $# -gt 2 || ( $# -eq 2 && "${2:-}" != "--resume-interrupted" ) ]]; then
    echo "Usage: run_all.sh [output-directory [--resume-interrupted]]" >&2
    exit 2
fi

adapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
benchmark_root="${ROBOICL_BENCHMARK:-$adapter_dir/../../../..}"
ROBOICL_BENCHMARK="$(cd -- "$benchmark_root" && pwd -P)"
ROBOICL_ROOT="$(cd -- "${ROBOICL_ROOT:-$ROBOICL_BENCHMARK/../RoboICL}" && pwd -P)"
export ROBOICL_BENCHMARK ROBOICL_ROOT
runtime_env="$ROBOICL_BENCHMARK/.runtime/env.sh"
if [[ -f "$runtime_env" ]]; then
    source "$runtime_env"
fi
export PYTHONPATH="$adapter_dir/..:$ROBOICL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1
: "${ASTRA_API_KEY:?Set ASTRA_API_KEY in this tmux terminal}"
: "${ASTRA_ENDPOINT:?Set the complete HTTPS Responses API endpoint}"
: "${ROBOICL_MODEL:?Set the exact API model ID}"
export PYTHONDONTWRITEBYTECODE=1
export ROBOICL_BATCH_GPU="${ROBOICL_BATCH_GPU:-0}"
export ROBOICL_BATCH_SEED="${ROBOICL_BATCH_SEED:-0}"
export ROBOICL_BATCH_HORIZON="${ROBOICL_BATCH_HORIZON:-5}"
export ROBOICL_PLANNER_GPU="$ROBOICL_BATCH_GPU"
export ROBOICL_PLANNER_PYTHON_REAL="${ROBOICL_PLANNER_PYTHON_REAL:-${GPT_BENCHMARK_PLANNER_PYTHON:-$ROBOICL_BENCHMARK/.runtime/r5-curobo/bin/python}}"
export GPT_BENCHMARK_PLANNER_PYTHON="$adapter_dir/planner_python.sh"
export ROBOICL_BATCH_OUTPUT="${1:-$ROBOICL_ROOT/results/llm4robotbench/full_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}"
POLICY_PYTHON="${ROBOICL_POLICY_PYTHON:-$ROBOICL_ROOT/.venv-policy/bin/python}"
export ROBOICL_BATCH_GRAVITY="${ROBOICL_BATCH_GRAVITY:-native}"
gravity_args=()
case "$ROBOICL_BATCH_GRAVITY" in
    native) ;;
    on) gravity_args=(--gravity-compensation) ;;
    off) gravity_args=(--no-gravity-compensation) ;;
    *) echo 'ROBOICL_BATCH_GRAVITY must be native, on or off' >&2; exit 2 ;;
esac

# The existing benchmark runtime ships an encoder outside the default PATH.
if ! command -v ffmpeg >/dev/null 2>&1; then
    export PATH="$ROBOICL_BENCHMARK/.runtime/replay-bin:$PATH"
fi
command -v ffmpeg >/dev/null 2>&1 || { echo 'ffmpeg is required for formal video recording.' >&2; exit 2; }
ffmpeg -version >/dev/null

"$POLICY_PYTHON" -m llm4robotbench.preflight

"$POLICY_PYTHON" - <<'PY'
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from llm4robotbench.settings import DEFAULT_BENCH, add_benchmark, batch_selection, experiment_protocol
add_benchmark(DEFAULT_BENCH)
from robot_tasks.registry import TASKS, resolve_task
from robot_tasks.task_ids import public_task_id
from robot_tasks.config import ExecutionSettings
endpoint = urlsplit(os.environ['ASTRA_ENDPOINT'])
if endpoint.scheme != 'https' or not endpoint.hostname or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
    raise SystemExit('Use a complete HTTPS Responses endpoint without embedded credentials/query parameters.')
tasks = sorted({public_task_id(k) for k, v in TASKS.items() if k.startswith('L') and v.implemented})
if len(tasks) != 32:
    raise SystemExit(f'Expected the checked 32-setting suite; found {len(tasks)}. Review before running.')
tasks, gravity = batch_selection(tasks, os.environ.get('ROBOICL_BATCH_TASKS', ''), os.environ['ROBOICL_BATCH_GRAVITY'])
gpu = int(os.environ['ROBOICL_BATCH_GPU'])
seed = int(os.environ['ROBOICL_BATCH_SEED'])
horizon = int(os.environ['ROBOICL_BATCH_HORIZON'])
if gpu < 0 or seed < 0 or not 1 <= horizon <= 64:
    raise SystemExit('Invalid GPU, seed or horizon.')
manifest = {'model': os.environ['ROBOICL_MODEL'], 'endpoint': os.environ['ASTRA_ENDPOINT'],
    'effort': 'xhigh', 'horizon': horizon, 'seed': seed, 'gpu': gpu,
    'protocol': experiment_protocol(gravity), 'tasks': tasks, 'budgets': {}}
if gravity is not None:
    manifest['robot_gravity_compensation'] = gravity
for task in tasks:
    _, config = resolve_task(task)
    execution = ExecutionSettings.from_config(config)
    manifest['budgets'][task] = {'max_calls': execution.max_decisions,
        'wall_time_s': config.max_wall_time_s, 'basis': execution.model_budget_basis}
root = Path(os.environ['ROBOICL_BATCH_OUTPUT']).resolve()
root.mkdir(parents=True, exist_ok=True)
path = root / 'batch.json'
if path.exists():
    if json.loads(path.read_text()) != manifest:
        raise SystemExit('Existing batch settings differ; select a new output directory.')
else:
    if any(root.iterdir()):
        raise SystemExit('Output directory is not empty and has no batch manifest.')
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
(root / 'tasks.txt').write_text('\n'.join(tasks) + '\n')
print(f'{len(tasks)} settings; one episode per setting; model={manifest["model"]}; effort=xhigh; GPU={gpu}; seed={seed}; horizon={horizon}; gravity_compensation={gravity if gravity is not None else "native"}')
print(f'Output: {root}', flush=True)
PY

# The lock is inherited by children; a second invocation cannot overlap this batch.
exec 9>"$ROBOICL_BATCH_OUTPUT/.batch.lock"
flock -n 9 || { echo 'This batch is already running.' >&2; exit 2; }
if [[ "${2:-}" == "--resume-interrupted" ]]; then
    "$POLICY_PYTHON" -m llm4robotbench.resume "$ROBOICL_BATCH_OUTPUT" --prepare
fi
while IFS= read -r task; do
    episode_output="$ROBOICL_BATCH_OUTPUT/$task"
    if [[ -f "$episode_output/completion.json" ]]; then
        echo "SKIP recorded attempt: $task"
        continue
    fi
    if [[ -e "$episode_output" ]]; then
        echo "Incomplete existing attempt: $episode_output. Preserve it and choose a new batch directory." >&2
        exit 2
    fi
    echo "RUN $task"
    status=0
    "$POLICY_PYTHON" -u -m llm4robotbench run --task "$task" \
        --gpu "$ROBOICL_BATCH_GPU" --seed "$ROBOICL_BATCH_SEED" \
        --horizon "$ROBOICL_BATCH_HORIZON" --effort xhigh \
        --model "$ROBOICL_MODEL" --endpoint "$ASTRA_ENDPOINT" \
        "${gravity_args[@]}" --output "$episode_output" </dev/null >"$ROBOICL_BATCH_OUTPUT/$task.log" 2>&1 || status=$?
    if [[ -f "$episode_output/completion.json" ]]; then
        "$POLICY_PYTHON" -m llm4robotbench.report "$ROBOICL_BATCH_OUTPUT" >"$ROBOICL_BATCH_OUTPUT/success_rates.md"
    fi
    echo "DONE $task: exit=$status; log=$ROBOICL_BATCH_OUTPUT/$task.log"
    if [[ "$status" -ne 0 ]]; then
        "$POLICY_PYTHON" - "$episode_output/completion.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if p.is_file():
    r = json.loads(p.read_text())
    for key in ('termination_reason', 'error', 'model_calls', 'completed_generations', 'executed_actions'):
        print(f'{key}: {r.get(key)}', flush=True)
else:
    print('No completion record; inspect the log shown above.', flush=True)
PY
        echo 'Queue stopped on an API/runtime error or interruption. Task failures with a completed evaluation do not stop the queue.' >&2
        exit "$status"
    fi
done <"$ROBOICL_BATCH_OUTPUT/tasks.txt"
"$POLICY_PYTHON" -m llm4robotbench.report "$ROBOICL_BATCH_OUTPUT" >"$ROBOICL_BATCH_OUTPUT/success_rates.md"
echo "All selected settings processed: $ROBOICL_BATCH_OUTPUT/success_rates.md"
