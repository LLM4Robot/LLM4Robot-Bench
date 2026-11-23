# ASPIRE in LLM4Robot-Bench simulation

The adapter runs either a reviewed Python Code-as-Policy (CaP) program or a live
System 2 MCP session. Both modes use the native R5 controller, cuRobo planner,
and task evaluator. The adapter comes from the project's `harness_dev` revision
`be281d2487da98ab87f81478a5e59623b8bf8e30`.

## Setup

Configure Isaac Sim, the pinned benchmark assets, and the separate planner
runtime using [Installation](INSTALL.md). Use the simulator's Python and keep
upstream ASPIRE in a separate checkout.

```bash
git clone https://github.com/NVlabs/ASPIRE.git /path/to/ASPIRE
git -C /path/to/ASPIRE checkout --detach fa00f0ef2bc1d91d594b9aa502c22133c9f538f7
export ASPIRE_ROOT=/path/to/ASPIRE
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$GPT_BENCHMARK_PYTHON" -m pip install "$ASPIRE_ROOT" 'mcp==1.26.0' 'fastapi>=0.115' 'uvicorn>=0.34'
```

## System 2

```bash
"$GPT_BENCHMARK_PYTHON" -m robot_tasks.aspire \
  --upstream "$ASPIRE_ROOT" --task L3-04 --seed 0 --max-decisions 60 \
  --system2-port 8765 --output runs/aspire-sweep-system2
```

In a separate terminal, discover the tools and inspect the episode.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MCP_URL=http://127.0.0.1:8765/mcp/
python -m robot_tasks.aspire_client --url "$MCP_URL" list
python -m robot_tasks.aspire_client --url "$MCP_URL" call r5_task
python -m robot_tasks.aspire_client --url "$MCP_URL" call observe \
  '{"cameras":["overview","left_wrist"]}' --images runs/aspire-observations
```

For a zero-shot run, start with a fresh simulator episode and a fresh model
session. Give the model the task, tools, and observations from this episode.
An external client supplies the model and tracks model requests and tokens.
`--max-decisions` counts submitted simulator motion actions, including planner
rejections. `--gravity-compensation` explicitly selects the historical physics
condition for original L3-01 or L3-04. By default the task's physics are used.

Tool calls use `r5_task` arm names. Pose targets are world-frame TCP positions
in metres with unit `wxyz` quaternions. Gripper opening is 0 (closed) to 1
(open). Pass original image pixel coordinates to `r5_pixel_to_world` using
the dimensions in the observation metadata. A single synchronous dual-arm
pose tool is available for original L3-03.

When motion settles outside the target tolerance, the `settled` workflow
returns `target_not_reached` in the motion error's `benchmark_status` so the
model can replan from measured state. A motion tool's result describes that
motion. `result.json` reports the native task verdict when the episode closes.
Use a fresh output directory for each episode. System 2 records its tool trace
in `system2-tools.jsonl` and closes on SIGINT, SIGTERM, or the wall-time limit.

## Code-as-Policy

```bash
"$GPT_BENCHMARK_PYTHON" -m robot_tasks.aspire \
  --upstream "$ASPIRE_ROOT" --task L2-02 --seed 0 --max-decisions 60 \
  --program /path/to/reviewed_policy.py --output runs/aspire-book-cap
```

The supplied program can read task context, RGB-D and measured robot state,
then invoke the registered motion tools. Running an existing program makes no
model calls. `aspire-run.json` records program execution separately from the
native task verdict. `--smoke` labels a CaP run as an engineering check.
