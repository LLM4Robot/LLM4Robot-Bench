# ASPIRE on LLM4Robot-Bench

This adapter connects ASPIRE Code-as-Policy (CaP) and System 2 to the benchmark's R5 simulator. Both modes use the same native observations, arm roles, cuRobo planning, and task evaluator. Policies receive RGB-D, robot state, task instructions, and execution feedback. Scorer state and results are recorded on the simulator side.

- `run_r5.py` maps the benchmark's calibrated observations and motion commands to the ASPIRE registry. CaP runs a supplied Python program through the pinned ASPIRE program executor. System 2 serves a loopback MCP endpoint so an external agent can choose each action from current observations and tool feedback.
- `system2_r5.py` runs simulator calls on Isaac's owner thread and records the tool trace. The original L3-03 task exposes a synchronized world-frame TCP command for its two manipulation arms. It submits both targets in a single native action under the shared motion budget.
- `r5_host.py` runs and records a native benchmark episode. It retains native collision checks, execution feedback, and scoring.

## Runtime

Follow the [benchmark installation guide](../../../docs/release/INSTALL.md) for the locked assets, Isaac Sim 5.1, and the separate cuRobo runtime. Use the simulator Python environment for the runner. Obtain the [pinned ASPIRE source](https://github.com/NVlabs/ASPIRE/tree/fa00f0ef2bc1d91d594b9aa502c22133c9f538f7) separately.

```bash
git clone https://github.com/NVlabs/ASPIRE.git /path/to/ASPIRE
git -C /path/to/ASPIRE checkout --detach fa00f0ef2bc1d91d594b9aa502c22133c9f538f7
export ASPIRE_ROOT=/path/to/ASPIRE

"$GPT_BENCHMARK_PYTHON" -m pip install "$ASPIRE_ROOT"
# Install these additional dependencies for the System 2 endpoint.
"$GPT_BENCHMARK_PYTHON" -m pip install 'mcp==1.26.0' 'fastapi>=0.115' 'uvicorn>=0.34'
export PYTHONPATH="$PWD/src"
```

Run the commands from the benchmark checkout, with a new output directory for each episode.

## CaP with a reviewed program

```bash
"$GPT_BENCHMARK_PYTHON" -m harness_v1.aspire.run_r5 \
  --upstream "$ASPIRE_ROOT" --task L2-02 --seed 0 --max-decisions 60 \
  --program /path/to/reviewed_policy.py --output runs/aspire-book-cap
```

The upstream runtime provides tools such as `get_task_context`, `get_observation`, and `move_to_pose` to the script. The runner records its source, hash, tool calls, and outcome. Running an existing program requires no model call.

## System 2 with live observations

```bash
"$GPT_BENCHMARK_PYTHON" -m harness_v1.aspire.run_r5 \
  --upstream "$ASPIRE_ROOT" --task L3-04 --seed 0 --max-decisions 60 \
  --gravity-compensation --system2-port 8765 --output runs/aspire-sweep-system2
```

In a separate terminal use the [shared MCP client](../system2_client.py) to inspect the current task and observations.

```bash
python src/harness_v1/system2_client.py --url http://127.0.0.1:8765/mcp/ list
python src/harness_v1/system2_client.py --url http://127.0.0.1:8765/mcp/ call r5_task
python src/harness_v1/system2_client.py --url http://127.0.0.1:8765/mcp/ \
  call observe '{"cameras":["overview","left_wrist"]}' --images runs/aspire-observations
```

An external model client can use the same tools. Model access and reasoning effort belong to that client. The simulator records motion decisions and tool latency. Request counts, token use, and model latency come from the model client.

Use `--active-gpu` when overriding the native renderer's GPU index and match CUDA visibility to the assigned device. The example uses the historical gravity-compensated configuration for L3-04. The `--gravity-compensation` option also reproduces that condition for original L3-01. Record this option with the result because it changes the dynamics. Historical measurements used different run conditions and trace sources, so compare the effective configuration files when reproducing them.
