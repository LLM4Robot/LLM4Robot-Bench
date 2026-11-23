"""Attach the official ASPIRE System 2 session and MCP tools to R5."""

from collections.abc import Mapping
from concurrent.futures import Future
from enum import Enum
import math
from functools import wraps
import json
from queue import Empty, Queue
import signal
from threading import Thread
import time

import numpy as np


class SimulatorThread:
    """Dispatch MCP motion and depth reads on Isaac Sim's owning thread."""

    def __init__(self):
        self.requests = Queue()

    def submit(self, function, *args, **kwargs):
        answer = Future()
        self.requests.put((function, args, kwargs, answer))
        return answer.result()

    def poll(self):
        try:
            function, args, kwargs, answer = self.requests.get(timeout=0.1)
        except Empty:
            return
        try:
            answer.set_result(function(*args, **kwargs))
        except Exception as exc:
            answer.set_exception(exc)


class R5Station:
    default_camera = "overview"
    configured_providers = {"segmentation": [], "ik": ["curobo"], "pose_planning": ["curobo"]}

    def __init__(self, host, observe):
        self.host = host
        self.observe = observe
        self.refresh()

    def refresh(self):
        observation = self.observe()
        state = observation.robot_state
        data = {
            "ok": True,
            "observation_seq": self.host.ticks,
            "timestamp_s": time.time(),
            "cameras": {name: view.rgb for name, view in observation.cameras.items()},
            "camera_metadata": {
                name: {
                    "simulation_time_s": view.timestamp_s,
                    "native_width": view.rgb.shape[1],
                    "native_height": view.rgb.shape[0],
                    "stale": False,
                    "missing": False,
                }
                for name, view in observation.cameras.items()
            },
            "state": {
                key: np.asarray(values)
                for arm, pose in state.end_effector_poses.items()
                for key, values in (
                    (f"{arm}_tcp_position_m", pose.position),
                    (f"{arm}_tcp_quaternion_wxyz", pose.quaternion_wxyz),
                    (f"{arm}_joints_rad", state.joint_positions[arm]),
                    (f"{arm}_gripper_opening", [state.gripper_positions[arm]]),
                )
            },
        }
        self.snapshot = state, data

    def monitor_snapshot(self):
        return self.snapshot[1]

    def get_robot_state(self):
        return self.snapshot[0]


def synchronized_input_schema():
    """Exact public dual-TCP input; no strategy, joint or scorer parameters."""
    pose = {
        "type": "object",
        "properties": {
            "position": {"type": "array", "minItems": 3, "maxItems": 3,
                         "items": {"type": "number"}},
            "quaternion_wxyz": {"type": "array", "minItems": 4, "maxItems": 4,
                               "items": {"type": "number"},
                               "description": "Unit [w,x,y,z]; no implicit normalization."},
            "frame": {"type": "string", "enum": ["world"]},
        },
        "required": ["position", "quaternion_wxyz", "frame"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"poses": {
            "type": "object", "properties": {"left": pose, "right": pose},
            "required": ["left", "right"], "additionalProperties": False,
        }},
        "required": ["poses"], "additionalProperties": False,
    }


def parse_synchronized_poses(arguments, pose_type):
    """Validate all input before any owner submission or native motion."""
    if not isinstance(arguments, Mapping) or set(arguments) != {"poses"}:
        raise ValueError("Provide exactly the poses object")
    poses = arguments["poses"]
    if not isinstance(poses, Mapping) or set(poses) != {"left", "right"}:
        raise ValueError("Provide exactly one pose for left and right")
    parsed = {}
    for arm in ("left", "right"):
        pose = poses[arm]
        if not isinstance(pose, Mapping) or set(pose) != {"position", "quaternion_wxyz", "frame"}:
            raise ValueError(f"{arm} requires exactly position, quaternion_wxyz and frame")
        if pose["frame"] != "world":
            raise ValueError("Both TCP poses must use frame=world")
        vectors = []
        for key, count in (("position", 3), ("quaternion_wxyz", 4)):
            values = pose[key]
            if not isinstance(values, (list, tuple)) or len(values) != count:
                raise ValueError(f"{arm}.{key} requires {count} finite numbers")
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in values):
                raise ValueError(f"{arm}.{key} requires {count} finite numbers")
            vectors.append(tuple(float(value) for value in values))
        position, quaternion = vectors
        if abs(math.sqrt(sum(value * value for value in quaternion)) - 1.0) > 1e-6:
            raise ValueError(f"{arm}.quaternion_wxyz must be unit length")
        parsed[arm] = pose_type(position, quaternion, "world")
    return parsed


def public_json(value):
    """JSON conversion for known PUBLIC outcome/robot fields, never host state."""
    if isinstance(value, Enum):
        return public_json(value.value)
    if value is None or isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): public_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [public_json(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.ndim > 1 or value.size > 32:
            raise ValueError("Unexpected non-state array in public result")
        return public_json(value.tolist())
    if isinstance(value, np.generic):
        return public_json(value.item())
    raise TypeError(f"Unsupported public value type: {type(value).__name__}")


def public_execution_outcome(result):
    """Select only public execution fields, without introspecting host state."""
    error = getattr(result, "error", None)
    public_error = None if error is None else {
        key: public_json(getattr(error, key, None))
        for key in ("code", "message", "recoverable", "details")
    }
    return {
        "ok": bool(result.ok),
        "status": public_json(getattr(result, "status", None)),
        "steps_executed": int(result.steps_executed),
        "terminated": bool(getattr(result, "terminated", False)),
        "truncated": bool(getattr(result, "truncated", False)),
        "error": public_error,
    }


def synchronized_public_payload(result, snapshot, refresh_error=None):
    """Keep actual execution feedback even if post-action observation fails."""
    outcome = public_execution_outcome(result)
    if snapshot is None:
        return {"ok": outcome["ok"], "result": outcome, "observation": None,
                "image_cameras": [], "state_refresh_required": True,
                "observation_error": refresh_error}
    data = snapshot[1]
    observation = {
        "observation_seq": data["observation_seq"],
        "timestamp_s": data["timestamp_s"],
        "stale": False,
        "monitor_error": None,
        "camera_metadata": data["camera_metadata"],
        "state": data["state"],
    }
    return public_json({"ok": outcome["ok"], "result": outcome,
                        "observation": observation,
                        "image_cameras": list(data["cameras"])})


def submit_synchronized(owner, station, function, poses):
    """Use one registry action and the shared decision budget on Isaac's owning thread."""
    def execute():
        result = function(poses)
        try:
            station.refresh()
        except Exception as exc:
            return result, None, f"{type(exc).__name__}: {exc}"
        return result, station.snapshot, None
    return owner.submit(execute)


def serve(host, registry, observe, backproject, port):
    import asyncio
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.types import Tool, CallToolResult, TextContent, ImageContent
    from starlette.routing import Mount
    import uvicorn

    from cap_harness.agent.embedded import EmbeddedAgentRuntime
    from cap_harness.agent.mcp import CapMcpBridge, _encode_jpeg
    from cap_harness.contracts import Pose
    from cap_harness.registry import ToolRegistry

    owner = SimulatorThread()
    station = R5Station(host, observe)
    read_state = registry.get_spec("get_robot_state")
    get_task = registry.get_spec("get_task_context").function
    # Optional and task-scoped: absent registries keep the exact original tools.
    sync_spec = None
    task = get_task()
    if (task.metadata.get("task_code") == "L3-03"
            and set(task.metadata.get("manipulation_arms", ())) == {"left", "right"}):
        try:
            candidate = registry.get_spec("move_synchronized")
        except KeyError:
            candidate = None
        if candidate is not None and candidate.public:
            sync_spec = candidate
    motions = ("move_to_joints", "move_to_pose", "set_gripper")
    online = ToolRegistry(shared_public_names=(read_state.name, *motions))
    online.register(station.get_robot_state, layer="shared_atomic", capability="metadata", public=True)

    def wrap_motion(function):
        @wraps(function)
        def command(*args, **kwargs):
            def execute():
                result = function(*args, **kwargs)
                station.refresh()
                return result

            return owner.submit(execute)

        return command

    for name in motions:
        spec = registry.get_spec(name)
        online.register(wrap_motion(spec.function), layer="shared_atomic",
                        capability="r5_simulation", public=True)

    log_path = host.output / "system2-tools.jsonl"
    runtime = EmbeddedAgentRuntime(station, online)
    bridge = CapMcpBridge(runtime.session)

    @asynccontextmanager
    async def lifespan(_app):
        async with manager.run():
            yield

    mcp = Server("aspire-r5-system2")

    @mcp.list_tools()
    async def list_tools():
        specs = [spec for spec in bridge.tool_specs() if spec.name != "cap_program_go_home"] + [
            Tool(name="r5_task", description="Read the original task instruction and arm roles.",
                 inputSchema={"type": "object", "additionalProperties": False}),
            Tool(
                name="r5_pixel_to_world",
                description="Backproject a native camera pixel using aligned depth. "
                            "Use native resolution from observe camera_metadata, not JPEG coordinates.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "camera": {"type": "string"},
                        "u": {"type": "integer", "minimum": 0},
                        "v": {"type": "integer", "minimum": 0},
                    },
                    "required": ["camera", "u", "v"],
                    "additionalProperties": False,
                },
            ),
        ]

        if sync_spec is not None:
            specs.append(Tool(
                name="r5_move_synchronized",
                description="Move BOTH public left/right TCPs as one native synchronized R5 action. "
                            "Provide absolute finite xyz and unit wxyz for both in world. "
                            "Uses native planning, collision checks and the shared motion decision limit; "
                            "returns the actual outcome and fresh public RGB/robot observation.",
                inputSchema=synchronized_input_schema(),
            ))
        return specs

    @mcp.call_tool()
    async def call_tool(name, arguments):
        started = time.monotonic()
        response = None
        if name == "r5_move_synchronized":
            submitted = False
            try:
                if sync_spec is None:
                    raise ValueError("Synchronized dual TCP is unavailable in this task registry")
                poses = parse_synchronized_poses(arguments, Pose)
                submitted = True
                outcome, snapshot, refresh_error = await asyncio.to_thread(
                    submit_synchronized, owner, station, sync_spec.function, poses
                )
                value = synchronized_public_payload(outcome, snapshot, refresh_error)
                frames = {} if snapshot is None else snapshot[1]["cameras"]
                images = []
                image_errors = {}
                for camera, frame in frames.items():
                    try:
                        images.append((camera, _encode_jpeg(frame)))
                    except Exception as exc:
                        image_errors[camera] = f"{type(exc).__name__}: {exc}"
                value["image_cameras"] = [camera for camera, _data in images]
                if image_errors:
                    value["image_errors"] = image_errors
                content = [TextContent(type="text", text=json.dumps(value, allow_nan=False))]
                for camera, data in images:
                    content.append(TextContent(type="text", text=f"camera: {camera}"))
                    content.append(ImageContent(type="image", data=data, mimeType="image/jpeg"))
                response = CallToolResult(content=content, structuredContent=value,
                                          isError=not value["ok"])
            except Exception as exc:
                value = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                         "submitted": submitted}
                if submitted:
                    value["execution_outcome_unknown"] = True
                    value["state_refresh_required"] = True
                response = CallToolResult(
                    content=[TextContent(type="text", text=json.dumps(value))],
                    structuredContent=value, isError=True,
                )
        elif name == "r5_task":
            task = get_task()
            value = {"instruction": task.language, "task": task.metadata["task_code"],
                     "manipulation_arms": list(task.metadata["manipulation_arms"])}
        elif name == "r5_pixel_to_world":
            point = await asyncio.to_thread(
                owner.submit, backproject, arguments["camera"], arguments["u"], arguments["v"]
            )
            value = {"point_world_m": point}
        elif name == "cap_program_go_home":
            raise ValueError("The R5 task uses its configured initial robot pose")
        else:
            response = await asyncio.to_thread(bridge.call, name, arguments)
            value = response.structuredContent
        row = {"tool": name, "arguments": arguments, "result": value,
               "elapsed_s": time.monotonic() - started}
        with log_path.open("a") as log:
            log.write(json.dumps(row) + "\n")
        return value if name in {"r5_task", "r5_pixel_to_world"} else response

    manager = StreamableHTTPSessionManager(app=mcp, stateless=True, json_response=True)
    app = FastAPI(lifespan=lifespan)
    app.router.routes.append(Mount("/mcp", app=manager.handle_request))

    @app.get("/health")
    def health():
        return {"ok": True, "observation_seq": station.monitor_snapshot()["observation_seq"]}

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = Thread(target=server.run, name="r5-mcp", daemon=True)
    previous = {}

    def stop(_signum, _frame):
        server.should_exit = True

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.signal(signum, stop)
    try:
        thread.start()
        while thread.is_alive():
            owner.poll()
            if host.wall_time_expired():
                server.should_exit = True
        if not server.started:
            raise RuntimeError(f"System 2 MCP could not start on loopback port {port}")
    finally:
        runtime.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
