# PyRUA-Lean adapter

This adapter runs [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) persistent Python cells in LLM4Robot-Bench simulation. Cells can inspect public RGB-D views and measured robot state, call native motion and gripper primitives, and branch on their results. The adapter uses the shared [R5 host](../aspire/r5_host.py) for motion execution and native scoring. Synchronized two-arm poses are available for L3-03.

## Setup

Follow the benchmark's [simulator and planner installation](../../../docs/release/INSTALL.md#simulator-and-planner). Use the Isaac Sim 5.1 Python runtime, the benchmark's locked assets, and the separately configured cuRobo planner. Install the upstream Python package into the interpreter that will run the adapter. The upstream Python sources used in the evaluation match commit `20dbb21e823030077ff4ddd4463cb91e36277515`.

```bash
git clone https://github.com/DAGroup-PKU/PyRUA-Lean.git /path/to/PyRUA-Lean
git -C /path/to/PyRUA-Lean checkout 20dbb21e823030077ff4ddd4463cb91e36277515
"$GPT_BENCHMARK_PYTHON" -m pip install /path/to/PyRUA-Lean 'mcp>=1.8,<2' uvicorn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Run adapter commands from the benchmark checkout. An import and argument check can also be run with ordinary benchmark Python after installing PyRUA-Lean.

```bash
python -m harness_v1.pyrua_lean.run_pyrualean_r5 --help
```

## Run an episode

For the Codex CLI runtime, configure an authorized local Codex session. The evaluation used `gpt-6.2-sol` with `xhigh` reasoning. Set `PYRUALEAN_CODEX_BIN` or `PYRUALEAN_CODEX_HOME` if using a dedicated binary or session directory.

```bash
"$GPT_BENCHMARK_PYTHON" -m harness_v1.pyrua_lean.run_pyrualean_r5 \
  --task L2-02 --seed 0 --runtime codex --model gpt-6.2-sol --reasoning xhigh \
  --max-decisions 60 --budget-s 5400 --output build/pyrua_lean/L2-02_seed0_run1
```

Use a fresh output path per run. On a multi-GPU host, set `SWEEP_RTX_INDEX` to the intended physical render device and expose the same device with `CUDA_VISIBLE_DEVICES` so the physics process sees it at logical index 0. For an OpenAI-compatible endpoint, install `httpx` in the adapter runtime and select `--runtime openai --base-url "$OPENAI_BASE_URL" --api-key-env OPENAI_API_KEY`. These runtime choices should be recorded for comparison.

Add `--smoke` and use a fresh output path for a model-free GPU check. It captures the overview RGB-D, commands the current gripper opening, and records an engineering check. The other model-free check, `--help`, requires no GPU.

The evaluated task set was L1-03, L2-01, L2-02, L2-06, L3-01, L3-02, L3-03 and L3-04. L3-01 and L3-04 enable gravity compensation. The historical L2-01 runs used a task-specific marker payload overlay. The public command loads the branch's task config by default. For a matching alternate configuration, pass its TOML via `--config` and provision the matching assets. When comparing historical L3-03 or L3-04 runs, match that round's decision and wall-time limits.

## Episode records

- `result.json` contains the benchmark's native assessment and termination.
- `metrics.json` contains the decision, execution, rejection and timeout counts, first-frame timing and model telemetry coverage. Model requests, Python cells and robot actions are counted independently.
- `generation.json` contains runtime settings and available request, latency and token data. Request latency includes provider and transport overhead. Missing measurements remain null.

The historical launcher, model credentials, run logs and replay media are stored separately from this adapter.
