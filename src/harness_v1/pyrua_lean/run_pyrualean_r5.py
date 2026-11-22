"""Run official PyRUA-Lean cells against the native LLM4Robot-Bench R5 host."""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from dataclasses import asdict, dataclass, replace
import io
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
from threading import Event, Thread
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from pyrualean._backend import EpisodeFinished, Ledger
from pyrualean._robot import RobotBase
from pyrualean.arms import ArmToolkit, arm_contract, robot_words
from pyrualean.prompt import TaskCard, api_reference
from robot_tasks.backends.settings import SimulationSettings
from robot_tasks.cameras.depth import depth_array, resolve_depth_queries
from robot_tasks.registry import resolve_task
from robot_tasks.robot_roles import arm_identities
from robot_tasks.robots.control import normalized_to_width, width_to_normalized
from robot_tasks.runner import EpisodeLimit
from robot_tasks.types import Action, ArmCommand, DepthQuery

from ..aspire.r5_host import R5Host, TERMINAL
from .episode_metrics import EpisodeMetrics, summarize_codex

CAMERAS = ('overview', 'left_wrist', 'right_wrist')
MOTION_TOOLS = ('move_to', 'move_joints', 'gripper', 'move_synchronized')


class TimedHost(R5Host):
    def __init__(self, config, spec, output, metrics, deadline):
        super().__init__(config, spec, output)
        self.metrics = metrics
        self.deadline = deadline
        self.limit = None

    def _check_budget(self):
        try:
            super()._check_budget()
            if time.perf_counter() >= self.deadline:
                raise EpisodeLimit('process_wall_time_limit')
        except EpisodeLimit as exc:
            self.limit = str(exc)
            raise

    def observe(self):
        observation = super().observe()
        self.metrics.frame(observation.time_s)
        if self.metrics.last_assessment is None:
            self.record_assessment()
        return observation

    def _evaluate(self):
        super()._evaluate()
        if self.assessment.status in TERMINAL and self.metrics.first_frame is not None:
            self.record_assessment()

    def record_assessment(self):
        self.metrics.assessment(asdict(self.assessment), self.backend.time_s(), self.ticks)


class SimDispatcher:
    """Run simulator primitives on the owning thread; model and cell loops can wait elsewhere."""

    def __init__(self):
        self.queue = Queue()
        self.stopped = Event()

    def call(self, fn, *args):
        if self.stopped.is_set():
            raise EpisodeFinished('cancelled')
        result = Future()
        self.queue.put((result, fn, args))
        return result.result()

    def poll(self):
        try:
            result, fn, args = self.queue.get(timeout=0.05)
        except Empty:
            return
        try:
            result.set_result(fn(*args))
        except BaseException as exc:
            result.set_exception(exc)


@dataclass(frozen=True)
class State:
    """Measured per-arm TCP, six joints, gripper opening and current native status."""

    task: str
    tcp: dict
    joints_rad: dict
    opening: dict
    time_s: float
    step: int
    decisions: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Move:
    """Native controller outcome. Inspect `ok`, `status` and `message` before continuing."""

    ok: bool
    status: str
    message: str
    steps_used: int
    terminated: bool


class R5Backend:
    def __init__(self, host, sim, instruction, task, limit):
        self.host = host
        self.sim = sim
        self.instruction = instruction
        self.task = task
        self.limit = limit
        self.cancelled = Event()
        identities = arm_identities(host.config)
        self.arms = {role['prompt_arm']: arm for arm, role in identities.items()}
        self.cameras = {'overview': 'overview', **{
            f'{side}_wrist': identities[arm]['wrist_camera'] for side, arm in self.arms.items()
        }}
        self.png = {}
        self.png_observation = None

    def solved(self):
        return self.host.check_success()

    def env_steps(self):
        return self.host.ticks

    def cancel(self):
        self.cancelled.set()

    def episode_over(self):
        return (self.cancelled.is_set() or self.host.limit is not None
                or self.host.assessment.status in TERMINAL or self.host.decisions >= self.limit)

    def _state(self):
        samples = self.host.robot.state()
        state = {side: samples[arm] for side, arm in self.arms.items()}
        return dict(
            task=self.instruction,
            tcp={side: dict(xyz=tuple(map(float, s.tcp_pose_world_wxyz[:3])),
                            quat_wxyz=tuple(map(float, s.tcp_pose_world_wxyz[3:])))
                 for side, s in state.items()},
            joints_rad={side: tuple(map(float, s.joint_positions_rad)) for side, s in state.items()},
            opening={side: float(np.clip(width_to_normalized(self.host.config.robot, s.gripper_width_m), 0, 1))
                     for side, s in state.items()},
            time_s=self.host.backend.time_s(), step=self.host.ticks, decisions=self.host.decisions,
            terminated=self.solved(), truncated=(self.episode_over() and not self.solved()),
        )

    def _image_frame(self, camera):
        native_name = self.cameras[camera]
        observation = self.host.observe()
        return next(frame for frame in observation.rgb if frame.camera == native_name)

    def artifact(self, name, step=-1):
        if step != -1 or name not in {f'{camera}.png' for camera in self.cameras}:
            raise ValueError('Use a named camera and the latest observation (step=-1).')
        return self.sim.call(self.initial_png, name.removesuffix('.png'))

    def initial_png(self, camera):
        observation = self.host.observe()
        if observation is not self.png_observation:
            self.png.clear()
            self.png_observation = observation
        if camera not in self.png:
            frame = self._image_frame(camera)
            array = np.frombuffer(frame.data, dtype=np.uint8).reshape(frame.height, frame.width, 3)
            file = io.BytesIO()
            Image.fromarray(array).save(file, format='PNG')
            self.png[camera] = file.getvalue()
        return self.png[camera]

    def execute_tool(self, name, args):
        return self.sim.call(self._execute_tool, name, args)

    def _execute_tool(self, name, args):
        if name == 'view_env_state':
            if args['step'] != -1:
                raise ValueError('Only the latest measured state is available (step=-1).')
            return {'state': self._state()}
        if name == 'pixel_to_world':
            frame = self._image_frame(args['camera'])
            query = DepthQuery(frame.camera, args['u'], args['v'], frame.width, frame.height)
            return {'point': resolve_depth_queries((frame,), (query,))[0].get('point_world_m')}
        if name == 'depth':
            return {'depth': np.nan_to_num(depth_array(self._image_frame(args['camera'])).copy(), nan=0.0)}
        if name not in MOTION_TOOLS:
            raise ValueError(f'Unknown primitive: {name}')
        if self.episode_over():
            raise EpisodeFinished('terminated' if self.solved() else 'truncated')
        before = self.host.ticks
        if name == 'move_synchronized':
            if self.task != 'L3-03':
                raise ValueError('Synchronized two-arm goals are available for L3-03 only.')
            commands = tuple(self._pose(side, *args[side]) for side in ('left', 'right'))
        elif name == 'move_to':
            commands = (self._pose(args['arm'], args['xyz'], args['quat_wxyz']),)
        elif name == 'move_joints':
            commands = (ArmCommand(self.arms[args['arm']], 'joint_position', self._values(args['joints_rad'], 6)),)
        else:
            opening = float(args['opening'])
            if not 0 <= opening <= 1:
                raise ValueError('Gripper opening is normalized to [0, 1].')
            width = normalized_to_width(self.host.config.robot, opening)
            commands = (ArmCommand(self.arms[args['arm']], 'gripper', (width,)),)
        try:
            feedback = self.host.execute(Action(commands, self.host.config.control_dt_s))
        except EpisodeLimit as exc:
            raise EpisodeFinished('truncated') from exc
        finally:
            self.host.record_assessment()
        result = dict(ok=feedback.status == 'completed' or self.solved(), status=feedback.status,
                      message=feedback.message or '', steps_used=self.host.ticks - before, terminated=self.solved())
        return dict(state=self._state(), log={'result': result})

    @staticmethod
    def _values(value, length):
        items = tuple(float(x) for x in value)
        if len(items) != length or not np.isfinite(items).all():
            raise ValueError(f'Expected {length} finite numbers.')
        return items

    def _pose(self, arm, xyz, quat_wxyz):
        return ArmCommand(self.arms[arm], 'cartesian_pose',
                          self._values(xyz, 3) + self._values(quat_wxyz, 4))


class R5Robot(RobotBase):
    """R5 dual-arm simulator with public RGB-D cameras and world-frame TCP goals."""

    CAMERAS = CAMERAS
    IMAGE_ARTIFACTS = {(camera, 'high'): f'{camera}.png' for camera in CAMERAS}
    ON_MOTION_IMAGES = ()
    ABSENT_MEMBERS = frozenset({'world_map'})
    RESULT_TYPES = (State, Move)
    SUMMARY_KEYS = ('ok', 'status', 'message', 'steps_used', 'terminated')

    def _state_from_envelope(self, envelope):
        return State(**envelope['state'])

    def _summary_dict(self):
        return asdict(self._current_state())

    def depth(self, camera: str):
        """Return current public camera depth in metres as a 2-D numpy array; zero is missing."""
        return self._readonly('depth', {'camera': camera})['depth']

    def pixel_to_world(self, camera: str, u: int, v: int):
        """Back-project the native-size pixel (column u, row v) to world XYZ in metres, or None."""
        return self._readonly('pixel_to_world', dict(camera=camera, u=int(u), v=int(v)))['point']

    def move_to(self, arm: str, xyz, quat_wxyz) -> Move:
        """Move the given arm's TCP to an absolute world position in metres and WXYZ quaternion."""
        return self._stateful('move_to', dict(arm=arm, xyz=xyz, quat_wxyz=quat_wxyz), lambda d: Move(**d))

    def move_joints(self, arm: str, joints_rad) -> Move:
        """Move to six absolute joint angles in radians through the native motion planner."""
        return self._stateful('move_joints', dict(arm=arm, joints_rad=joints_rad), lambda d: Move(**d))

    def gripper(self, arm: str, opening: float) -> Move:
        """Set normalized gripper opening. 0 is closed and 1 is open; check the resulting grasp separately."""
        return self._stateful('gripper', dict(arm=arm, opening=opening), lambda d: Move(**d))

    def move_synchronized(self, left, right) -> Move:
        """For L3-03 only, send left and right (xyz, quat_wxyz) pairs as one native bimanual action."""
        return self._stateful('move_synchronized', dict(left=left, right=right), lambda d: Move(**d))

    def world_map(self, *args, **kwargs):
        raise ValueError('Use the native depth and pixel_to_world APIs.')


class LoggedToolkit(ArmToolkit):
    def __init__(self, *args, metrics, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics = metrics
        self.active = Event()

    def execute_tool(self, name, input_dict):
        self.active.set()
        try:
            with self.metrics.tool(name, input_dict) as measurement:
                output = super().execute_tool(name, input_dict)
                measurement['tool_ok'] = not ('error' in output.result or 'exception' in output.result)
                return output
        finally:
            self.active.clear()


def configure(args):
    spec, config = resolve_task(args.task, args.config, depth=True)
    instruction = config.raw['task']['instruction']
    config = spec.factory.prepare_config(config)
    runtime = {**config.raw['runtime'], 'seed': args.seed}
    raw = {**config.raw, 'runtime': runtime}
    overrides = {}
    if args.task in ('L3-01', 'L3-04'):
        raw['simulation'] = {**raw['simulation'], 'robot_gravity_compensation': True}
    if args.native_wall_s is not None:
        runtime['max_wall_time_s'] = args.native_wall_s
        overrides['max_wall_time_s'] = args.native_wall_s
    return spec, replace(config, instruction=instruction, seed=args.seed, raw=raw, **overrides)


def make_prompt(args, config, backend):
    images = {}
    for camera in backend.cameras:
        path = args.output / 'initial' / f'{camera}.png'
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(backend.initial_png(camera))
        images[camera] = str(path)
    card = TaskCard('LLM4Robot-Bench', args.task, args.seed, config.instruction, [], robot='r5', images=images,
                    max_env_steps=config.max_steps, facts={
                        'Initial measured state': backend._state(),
                        'Motion decision limit': args.max_decisions,
                        'Manipulation arms': ', '.join(side for side, arm in backend.arms.items() if arm in config.arms),
                    })
    (args.output / 'task_card.json').write_text(card.to_json())
    reference = api_reference(R5Robot)
    contract = arm_contract('cells', budget_s=int(args.budget_s), max_env_steps=config.max_steps,
                            max_programs=None, images='on-demand', feedback='rich', robot=robot_words(SimpleNamespace(
                                robot_cls=R5Robot, blurb='the LLM4Robot-Bench R5 simulation robot',
                                show_examples="`robo.show('overview')` or `robo.show('right_wrist')`")))
    prompt = '\n\n'.join((contract, reference, card.render(),
        'The three images are native-size RGB. Localize with `robo.pixel_to_world(camera, u, v)` using '
        '(column, row) coordinates, and use `robo.state()` for the measured TCP orientation. '
        'The native planner may decline or time out a move. Check each Move before continuing. '
        'For contact-rich actions work in small increments and inspect the object response. '
        'Issue independent motions within a single cell when checks permit. Always use the provided Python tool.'))
    if args.use_remaining_budget:
        prompt += (
            '\n\nIf the benchmark has not reported success, keep using the remaining motion budget '
            'while a feasible recovery or a different approach exists. After a failed action, use '
            'fresh observations and change the approach instead of repeating the same motion. '
            'Finish when native success is reported, the budget is exhausted, or no feasible '
            'recovery remains.'
        )
    (args.output / 'prompt.txt').write_text(prompt)
    return prompt, list(images.values())


def run_codex(args, toolkit, backend, workspace, prompt, images, deadline):
    from pyrualean.mcp_server import ArmMcpServer
    from pyrualean.play import _agent_environment, _audit_events, _codex_argv, _usage_from_rollouts

    from .codex_telemetry import collect, summarize

    server = ArmMcpServer(toolkit, annotations={'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False})
    try:
        url = server.start()
        codex_home = (os.environ.get('PYRUALEAN_CODEX_HOME') or os.environ.get('CODEX_HOME')
                      or str(Path.home() / '.codex'))
        env = _agent_environment(codex_home=codex_home, api_key_env=args.api_key_env)
        argv = _codex_argv(codex_bin=args.codex_bin, model=args.model, reasoning_effort=args.reasoning,
                          mcp_url=url, workspace=workspace, last_message=workspace / 'last_message.md',
                          images=images, base_url=args.base_url, api_key_env=args.api_key_env)
        argv[2:2] = ['-c', 'approval_policy="never"', '-c', 'mcp_servers.pyrualean.required=true']
        events = args.output / 'codex_events.jsonl'
        with collect(args.output) as telemetry_flags, events.open('wb') as stdout, (
                args.output / 'codex_stderr.txt').open('wb') as stderr:
            argv[2:2] = telemetry_flags
            with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env,
                                  start_new_session=True) as process:
                process.stdin.write(prompt.encode())
                process.stdin.close()
                while process.poll() is None and time.perf_counter() < deadline:
                    if not toolkit.active.is_set() and (backend.episode_over() or toolkit.finish is not None):
                        break
                    time.sleep(0.1)
                if process.poll() is None and toolkit.finish is not None:
                    try:
                        process.wait(timeout=min(10, max(0, deadline-time.perf_counter())))
                    except subprocess.TimeoutExpired:
                        pass
                reason = None
                if process.poll() is None:
                    if backend.episode_over():
                        reason = 'native_terminal_or_budget'
                    elif toolkit.finish is not None:
                        reason = 'agent_finish'
                    else:
                        reason = 'deadline'
                    backend.cancel()
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=3)
                    except ProcessLookupError:
                        pass
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        generation = _audit_events(events)
        recovered = _usage_from_rollouts(codex_home, generation.get('thread_ids', [])) or {}
        for key, value in recovered.items():
            generation.setdefault(key, value)
        generation['model_telemetry'] = summarize(
            args.output, summarize_codex(codex_home, generation.get('thread_ids', [])))
        for key in ('input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_output_tokens'):
            if generation['model_telemetry'].get(key) is None:
                generation['model_telemetry'][key] = generation.get(key)
        generation.update(runtime='codex', returncode=process.returncode, stop_reason=reason,
                          status='timeout' if reason == 'deadline' else 'completed' if reason or process.returncode == 0 else 'error')
        return generation
    finally:
        server.stop()


def run_model(args, toolkit, backend, workspace, prompt, images, deadline):
    if args.smoke:
        arm = next(side for side, native in backend.arms.items() if native in backend.host.config.arms)
        result = toolkit.execute_tool('python', {'code': '\n'.join((
            "state = robo.state()",
            "assert robo.image('overview').shape[:2] == robo.depth('overview').shape",
            f"motion = robo.gripper({arm!r}, state.opening[{arm!r}])",
            "assert motion.ok, motion",
            "robo.show('overview')",
            "print(motion)",
        ))})
        if not result.images or 'error' in result.result or 'exception' in result.result:
            raise RuntimeError(f'PyRUA-Lean native observation/motion smoke failed: {result.result}')
        (args.output / 'smoke_tool_result.json').write_text(json.dumps(result.result, default=str, indent=2))
        return {'runtime': 'none', 'status': 'engineering_check'}
    if args.runtime == 'codex':
        return run_codex(args, toolkit, backend, workspace, prompt, images, deadline)
    from pyrualean.openai_runtime import httpx_transport, run_openai_agent

    api_key = os.environ.get(args.api_key_env or 'OPENAI_API_KEY')
    return run_openai_agent(prompt, images, toolkit, model=args.model, base_url=args.base_url, api_key=api_key,
                           max_turns=None, budget_s=max(0, deadline - time.perf_counter()), out_dir=args.output,
                           max_tokens=None, extra_body={'reasoning_effort': args.reasoning} if args.reasoning else {},
                           transport=backend.host.metrics.model_transport(httpx_transport(api_key)),
                           on_timeout=lambda: toolkit.robo._stop_episode('timeout'), should_stop=backend.episode_over)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--config', type=Path, help='Optional benchmark task TOML matching --task.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--reasoning', default=os.environ.get('PYRUALEAN_REASONING', 'xhigh'))
    parser.add_argument('--runtime', choices=('codex', 'openai'), default=os.environ.get('PYRUALEAN_RUNTIME', 'codex'))
    parser.add_argument('--base-url', default=os.environ.get('PYRUALEAN_BASE_URL') or os.environ.get('OPENAI_BASE_URL'))
    parser.add_argument('--api-key-env', default=os.environ.get('PYRUALEAN_API_KEY_ENV'))
    parser.add_argument('--codex-bin', default=os.environ.get('PYRUALEAN_CODEX_BIN', 'codex'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-decisions', type=int, default=60)
    parser.add_argument('--budget-s', type=float, default=5400)
    parser.add_argument('--native-wall-s', type=int)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--use-remaining-budget', action='store_true')
    args = parser.parse_args()
    if args.runtime == 'openai' and not args.base_url and not args.smoke:
        parser.error('The OpenAI-compatible runtime needs --base-url.')
    if args.budget_s <= 0 or args.max_decisions <= 0:
        parser.error('Wall budget and motion decision budget must be positive.')
    args.output = args.output.resolve()
    return args


def main():
    args = arguments()
    spec, config = configure(args)
    args.output.mkdir(parents=True, exist_ok=False)
    metrics = EpisodeMetrics(args.output)
    deadline = time.perf_counter() + args.budget_s
    host = TimedHost(config, spec, args.output, metrics, deadline)
    original_config = SimulationSettings.application_config

    def application_config(self):
        settings = original_config(self)
        settings.update(active_gpu=int(os.environ.get('SWEEP_RTX_INDEX', '0')), physics_gpu=0, multi_gpu=False)
        settings['extra_args'].append('--allow-root')
        return settings

    sim = SimDispatcher()
    ledger = Ledger()
    toolkit = None
    generation = {}
    status, reason, error = 'error', 'startup_error', None
    try:
        with patch.object(SimulationSettings, 'application_config', application_config):
            host.reset()
        backend = R5Backend(host, sim, config.instruction, args.task, args.max_decisions)
        workspace = args.output / 'workspace'
        workspace.mkdir()
        prompt, images = make_prompt(args, config, backend)
        toolkit = LoggedToolkit(R5Robot(backend, ledger=ledger), arm='cells', workspace=workspace,
                                images='on-demand', feedback='rich', metrics=metrics)
        result = Future()

        def policy():
            try:
                result.set_result(run_model(args, toolkit, backend, workspace, prompt, images, deadline))
            except BaseException as exc:
                result.set_exception(exc)

        worker = Thread(target=policy, daemon=True, name='pyrua-model')
        worker.start()
        while not result.done() and time.perf_counter() < deadline + 12:
            sim.poll()
        if result.done():
            generation = result.result()
        else:
            backend.cancel()
            generation = {'runtime': args.runtime, 'status': 'timeout', 'stop_reason': 'runtime_shutdown_timeout'}
        if generation['status'] == 'engineering_check':
            status, reason = 'engineering_check', 'observation_motion_smoke'
        elif host.assessment.status == 'invalid':
            status, reason = 'invalid', 'native_invalid'
        elif generation['status'] == 'error' and not host.check_success():
            status, reason = 'error', 'model_runtime_error'
        elif host.executed == 0:
            status, reason = 'zero_actions', generation.get('stop_reason') or 'no_actions_applied'
        else:
            status = 'finished'
            reason = ('native_' + host.assessment.status if host.assessment.status in TERMINAL
                      else host.limit or ('motion_decision_limit' if host.decisions >= args.max_decisions else None)
                      or generation.get('stop_reason') or generation['status'])
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    finally:
        sim.stopped.set()
        metrics.mark_result()
        metrics.event('episode_outcome', status=status, reason=reason)
        metrics.agent_end = metrics.result_time
        sim_time = host.backend.time_s() if host._ready else None
        generation.update(model_requested=args.model, reasoning_effort=args.reasoning)
        (args.output / 'generation.json').write_text(json.dumps(generation, ensure_ascii=False, indent=2, default=str))
        (args.output / 'tool_turns.json').write_text(json.dumps(toolkit.turns if toolkit else [], indent=2))
        ledger.write_jsonl(args.output / 'calls.jsonl')
        if host._ready:
            host.record_assessment()
        summary = metrics.finish(host_counts={
            'decisions': host.decisions, 'executed_actions': host.executed, 'rejected_actions': host.rejected,
            'action_timeouts': host.timeouts, 'simulation_steps': host.ticks,
            'python_cells': sum(turn['tool'] == 'python' for turn in toolkit.turns) if toolkit else 0,
        }, simulation_time_s=sim_time, status=status, model_telemetry=generation.get('model_telemetry'))
        summary['termination_reason'] = reason
        (args.output / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        host.close(status=status, reason=reason, error=error)
    print(json.dumps({'task': args.task, 'status': status, 'reason': reason, 'error': error}))
    return 2 if status == 'error' else 0


if __name__ == '__main__':
    raise SystemExit(main())
