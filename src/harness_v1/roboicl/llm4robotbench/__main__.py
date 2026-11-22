"""Launcher owns temporary debug files and the simulator process group."""
import argparse
from contextlib import nullcontext
import json
import hashlib
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time

from .settings import ADAPTER_ROOT, DEFAULT_BENCH, POLICY_PYTHON, ROOT, add_benchmark, harness, experiment_protocol


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("check", "smoke", "run", "_worker"))
    p.add_argument("--benchmark", type=Path, default=DEFAULT_BENCH)
    p.add_argument("--task", default="L1-01")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gravity-compensation", action=argparse.BooleanOptionalAction, default=None,
                   help="Explicit robot gravity compensation override; default uses the native task profile")
    p.add_argument("--max-calls", type=int)
    p.add_argument("--wall-time-s", type=int)
    p.add_argument("--model", default=os.environ.get("ROBOICL_MODEL"))
    p.add_argument("--endpoint", default=os.environ.get("ASTRA_ENDPOINT"))
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="xhigh")
    p.add_argument("--policy-python", type=Path, default=POLICY_PYTHON)
    p.add_argument("--sim-python", type=Path)
    p.add_argument("--output", type=Path, help="Explicit opt-in to persistent formal results; must not exist")
    p.add_argument("--options", type=Path, help=argparse.SUPPRESS)
    return p


def terminate(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command == "_worker":
        from .runtime import run
        run(json.loads(args.options.read_text()))
        return 0
    bench = add_benchmark(args.benchmark)
    from robot_tasks.registry import resolve_task
    from robot_tasks.task_ids import public_task_id
    from robot_tasks.config import ExecutionSettings
    spec, config = resolve_task(args.task)
    h = harness(args.horizon)
    for key in ("max_calls", "wall_time_s"):
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if args.gpu < 0:
        p.error("--gpu must be nonnegative")
    if args.command == "check":
        from roboicl.upstream import verify_submodules
        # Validate the effective profile in memory through the dataclass loader's
        # equivalent tuple normalization, without invoking any model constructor.
        from roboicl.policy.dialogue_policy import DialogueConfig
        for key in ("demo_cameras", "feedback_cameras", "endpoint_cameras", "demo_frame0_cameras", "reference_instruction_aliases"):
            if key in h:
                h[key] = tuple(h[key])
        DialogueConfig(**h)
        verify_submodules()
        print(json.dumps({"task": args.task, "implemented": spec.implemented, "roles": config.arm_roles,
            "cameras": config.cameras, "horizon": args.horizon,
            "max_calls": ExecutionSettings.from_config(config).max_decisions,
            "wall_time_s": config.max_wall_time_s, "policy_python_exists": args.policy_python.is_file()}, ensure_ascii=False))
        return 0
    smoke = args.command == "smoke"
    if smoke and args.output:
        p.error("smoke never retains results; omit --output")
    if not smoke:
        from .preflight import configure_network
        try:
            configure_network()
        except ValueError as exc:
            p.error(str(exc))
        if not args.model or not args.endpoint:
            p.error("run requires --model and --endpoint (or ROBOICL_MODEL / ASTRA_ENDPOINT)")
        if not os.environ.get("ASTRA_API_KEY"):
            p.error("Set ASTRA_API_KEY locally before a real run")
        from urllib.parse import urlsplit
        endpoint = urlsplit(args.endpoint)
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            p.error("Endpoint must not contain credentials, query parameters or fragments")
        if endpoint.scheme != "https":
            p.error("Use an HTTPS Responses API endpoint")
    if not args.policy_python.is_file():
        p.error("Policy interpreter does not exist")
    if args.output and config.raw.get("recording", {}).get("save_video", False):
        if shutil.which("ffmpeg") is None:
            os.environ["PATH"] = str(bench / ".runtime/replay-bin") + os.pathsep + os.environ.get("PATH", "")
        if shutil.which("ffmpeg") is None:
            p.error("Formal recording requires ffmpeg; add the encoder directory to PATH")
        subprocess.run(["ffmpeg", "-version"], check=True, stdout=subprocess.DEVNULL)
    sim_python = (args.sim_python or bench / ".runtime/isaac51/bin/python").absolute()
    if not sim_python.is_file():
        p.error("Specify --sim-python pointing to the benchmark Isaac environment")
    if args.output:
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=False)
    directory = nullcontext(str(args.output)) if args.output else tempfile.TemporaryDirectory(prefix="roboicl-llm4robotbench-")
    with directory as work:
        options = {**vars(args), "benchmark": str(bench), "policy_python": str(args.policy_python.absolute()),
            "model": args.model or "offline-fixture", "work": work, "persist": bool(args.output),
            "smoke": smoke, "started": time.monotonic()}
        options["max_calls"] = args.max_calls or (1 if smoke else None)
        options["wall_time_s"] = args.wall_time_s or (600 if smoke else config.max_wall_time_s)
        options = {k: str(v) if isinstance(v, Path) else v for k, v in options.items()}
        option_path = Path(work) / "launch.json"
        option_path.write_text(json.dumps(options))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", OMNI_KIT_ALLOW_ROOT="1")
        env["PYTHONPATH"] = os.pathsep.join((str(ADAPTER_ROOT), str(ROOT), str(bench / "src")))
        env.setdefault("GPT_BENCHMARK_PLANNER_PYTHON", str(bench / ".runtime/r5-curobo/bin/python"))
        env.setdefault("GPT_BENCHMARK_PLANNER_REFERENCE", str(bench / "assets/r5/planner_reference/geometry.json"))
        process = subprocess.Popen([str(sim_python), "-u", "-m", "llm4robotbench", "_worker",
                                    "--options", str(option_path)], env=env, cwd=bench, start_new_session=True)
        interrupted = timed_out = False
        try:
            process.wait(timeout=options["wall_time_s"] + 45)
        except KeyboardInterrupt:
            interrupted = True
            terminate(process)
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate(process)
        finally:
            terminate(process)
        completed = Path(work) / "completion.json"
        if not completed.is_file():
            print(f"Simulator exited without a completion record (exit {process.returncode}).", file=sys.stderr)
            execution = ExecutionSettings.from_config(config)
            h["reasoning_effort"] = args.effort
            result = {"task_id": public_task_id(spec.task_id), "record_id": spec.task_id, "seed": args.seed, "model": options["model"],
                "protocol": experiment_protocol(args.gravity_compensation), "horizon": args.horizon,
                "robot_gravity_compensation": args.gravity_compensation if args.gravity_compensation is not None else config.raw.get("simulation", {}).get("robot_gravity_compensation", True),
                "reasoning_effort": args.effort, "model_call_cap": options["max_calls"] or execution.max_decisions or 150,
                "model_budget_basis": execution.model_budget_basis, "wall_time_cap_s": options["wall_time_s"],
                "task_config_sha256": hashlib.sha256(config.source.read_bytes()).hexdigest(),
                "harness_sha256": hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest(),
                "success": None, "task_evaluated": False, "debug_fixture": smoke,
                "status": "cancelled" if interrupted else "error",
                "termination_reason": "user_interrupt" if interrupted else "watchdog_timeout" if timed_out else "infrastructure_error",
                "error": f"No native completion record; worker exit={process.returncode}; request/token totals unknown"}
            if args.output:
                from .metrics import markdown
                completed.write_text(json.dumps(result, indent=2, ensure_ascii=False))
                (Path(work) / "metrics.md").write_text(markdown(result, []), encoding="utf-8")
            return 130 if interrupted else 2
        result = json.loads(completed.read_text())
        if smoke:
            passed = (result.get("status") == "finished" and result.get("model_calls") == options["max_calls"]
                      and result.get("executed_actions", 0) > 0 and result.get("model_thread_cleanup_complete") is True
                      and result.get("rejected_actions") == 0 and result.get("action_timeouts") == 0
                      and result.get("peak_tcp_displacement_m", 0.) > .004)
            print(json.dumps({"smoke_passed": passed, "model_calls": result.get("model_calls"),
                "executed_actions": result.get("executed_actions"), "rejected_actions": result.get("rejected_actions"),
                "action_timeouts": result.get("action_timeouts"), "error": result.get("error"),
                "peak_tcp_displacement_m": result.get("peak_tcp_displacement_m"),
                "robot_gravity_compensation": result.get("robot_gravity_compensation"),
                "results_retained": False}, ensure_ascii=False))
            return 0 if passed else 2
        return 130 if interrupted else 0 if result.get("status") == "finished" else 2


if __name__ == "__main__":
    raise SystemExit(main())
