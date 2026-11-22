# RoboICL on LLM4Robot-Bench

This adapter runs the RoboICL zero-shot policy on the native LLM4Robot-Bench
simulation runner. It uses the upstream `zero_shot_b25` profile with 25
anchored interaction-memory chunks, including the latest interaction. The
adaptation provides no demonstration input. LLM4Robot-Bench tasks use an
explicit horizon of 5 by default.

`llm4robotbench/bridge.py` converts the three RGB views, camera calibration,
proprioception and arm roles to the RoboICL observation format. It maps
validated output chunks to benchmark world-TCP actions with `wxyz`
quaternions and calibrated gripper apertures. The benchmark runner retains
its native controller, collision checks and evaluator. Policy memory uses
observations and execution receipts. Evaluator progress is recorded by the
runner for reporting.

## Setup

Use Python 3.11 or later for the policy process. A GPU rollout needs a
configured native Isaac Sim and cuRobo runtime, benchmark assets and FFmpeg
for formal recordings. Configure that runtime using the
[benchmark installation guide](../../../docs/release/INSTALL.md).

Keep a separate checkout of [RoboICL](https://github.com/Mosi-AI/RoboICL/tree/1b89788aa0c4527ad946771c7dbc123cbcca91cf)
at revision `1b89788aa0c4527ad946771c7dbc123cbcca91cf`. Initialize its pinned
submodules for the check and batch preflight commands. Install the policy
dependencies into your policy environment, then run from the benchmark checkout.

```bash
export ROBOICL_ROOT=/absolute/path/to/RoboICL
export ROBOICL_POLICY_PYTHON=/absolute/path/to/policy-venv/bin/python
"$ROBOICL_POLICY_PYTHON" -m pip install -r "$ROBOICL_ROOT/setup/requirements-policy.txt"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src/harness_v1/roboicl:$ROBOICL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

"$ROBOICL_POLICY_PYTHON" -m llm4robotbench check --task L1-01
"$ROBOICL_POLICY_PYTHON" -m unittest discover \
  -s src/harness_v1/roboicl/llm4robotbench -t src/harness_v1/roboicl -v
```

`check` validates the task, effective horizon and upstream submodules. The
unit tests exercise the adapter, scheduler, measurements and resume behavior
with local HTTP/TLS fixtures and mocks. The shell lock test requires the
`flock` CLI. `--benchmark` or `ROBOICL_BENCHMARK` can point the launcher at
another checked-out benchmark revision.

## Run an episode

Load the benchmark's native runtime environment if your installation provides
`.runtime/env.sh`. A smoke test uses the GPU simulator and a loopback fixture.
Its synthetic tokens and movements check integration, and the result is
excluded from success-rate reports.

```bash
"$ROBOICL_POLICY_PYTHON" -m llm4robotbench smoke --task L1-01 --gpu 0 --horizon 2
```

For a formal run, set `ASTRA_API_KEY` in the local environment and use a complete
HTTPS Responses endpoint. Set a model ID supported by the provider.

```bash
export ASTRA_ENDPOINT=https://api.openai.com/v1/responses
export ROBOICL_MODEL=gpt-6.2-sol
"$ROBOICL_POLICY_PYTHON" -m llm4robotbench run --task L1-01 --gpu 0 \
  --seed 0 --horizon 5 --effort xhigh --output /absolute/path/to/new/episode
"$ROBOICL_POLICY_PYTHON" -m llm4robotbench.report /absolute/path/to/results
```

The output directory must be new. An omitted `--output` uses temporary
storage. The runner uses the task's native time and model budget by default.
`--sim-python`, `--max-calls`, `--wall-time-s` and
`--gravity-compensation` are explicit overrides. The report groups matching
protocols and configs. Per-episode metrics distinguish provider request and
token usage, actions and rejections, time to the first frame, and task time
to native success. Missing provider usage stays unknown. The exit code
reports process completion, and `completion.json` contains the task outcome.

## Batch runs

`llm4robotbench/run_all.sh` runs the 32 supported task settings. It uses the
native runtime rooted at the benchmark checkout, Linux `flock`, and an API
metadata preflight for the official endpoint. Set `ROBOICL_BATCH_GPU`,
`ROBOICL_BATCH_SEED`, `ROBOICL_BATCH_HORIZON` or `ROBOICL_BATCH_TASKS` to
configure a batch.

- `run_first9_gravity.sh` runs the first nine settings with explicit gravity
  compensation. Gravity overrides create separate report groups.
- `python -m llm4robotbench.parallel OUTPUT --all-seeds` schedules eight
  selected tasks at seeds 0, 1 and 2. Add `--plan-only` to inspect the jobs
  without starting them.
- `python -m llm4robotbench.resume OUTPUT` reuses the saved batch settings,
  preserves completed attempts and restarts supported interrupted attempts
  from reset. Interrupted records retain known request and token totals.

The Bench adapter stays in this directory. The RoboICL policy, upstream
simulator dependencies and assets are provided by their own checkouts.
