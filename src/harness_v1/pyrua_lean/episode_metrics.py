"""Per-episode measurements. Scorer data is never exposed to the policy."""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path


TOKEN_FIELDS = ('input_tokens', 'output_tokens', 'cached_input_tokens', 'reasoning_output_tokens')


def load_events(path):
    if path is not None and Path(path).is_file():
        with Path(path).open(encoding='utf-8', errors='replace') as file:
            for line in file:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A process killed by the episode budget can leave a partial line.
                    continue


def nonnegative_number(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


def summarize_samples(values):
    measured = [v for value in values if (v := nonnegative_number(value)) is not None]
    return (sum(measured) if measured else None, len(measured))


def provider_usage(response):
    usage = response.get('usage') or {}
    details_in = usage.get('prompt_tokens_details') or {}
    details_out = usage.get('completion_tokens_details') or {}
    return {
        'input_tokens': nonnegative_number(usage.get('prompt_tokens')),
        'output_tokens': nonnegative_number(usage.get('completion_tokens')),
        'cached_input_tokens': nonnegative_number(details_in.get('cached_tokens')),
        'reasoning_output_tokens': nonnegative_number(details_out.get('reasoning_tokens')),
    }


def provider_inference_time(response):
    """Accept fields explicitly labeled inference time, with an explicit unit."""
    for source in (response, response.get('usage') or {}, response.get('timings') or {}):
        if not isinstance(source, dict):
            continue
        for key, factor in (('server_inference_time_s', 1), ('inference_time_s', 1),
                            ('server_inference_time_ms', 0.001), ('inference_time_ms', 0.001)):
            value = nonnegative_number(source.get(key))
            if value is not None:
                return value * factor
    return None


def summarize_codex_rollout(rollout_path):
    """Count unique completed responses backed by increasing cumulative usage.

    Codex rollout token_count notifications repeat around tool calls and UI
    updates. Request start/failed attempts and network latency do not appear in
    these notifications, so they cannot be recovered from token usage.
    """
    last_total = None
    last_snapshot = {}
    observed = 0
    models = set()
    efforts = set()
    response_events = []
    for event in load_events(rollout_path):
        payload = event.get('payload') or {}
        if event.get('type') == 'turn_context':
            if payload.get('model'):
                models.add(payload['model'])
            if payload.get('effort'):
                efforts.add(payload['effort'])
        if event.get('type') != 'event_msg' or payload.get('type') != 'token_count':
            continue
        info = payload.get('info') or {}
        cumulative = info.get('total_token_usage') or {}
        recent = info.get('last_token_usage') or {}
        total = nonnegative_number(cumulative.get('total_tokens'))
        if total is None:
            prompt = nonnegative_number(cumulative.get('input_tokens'))
            completion = nonnegative_number(cumulative.get('output_tokens'))
            total = prompt + completion if prompt is not None and completion is not None else None
        if total is None or (last_total is not None and total <= last_total):
            continue
        last_total = total
        last_snapshot = {key: nonnegative_number(cumulative.get(key)) for key in TOKEN_FIELDS}
        if any(
            (nonnegative_number(recent.get(key)) or 0) > 0
            for key in ('input_tokens', 'output_tokens', 'total_tokens')
        ):
            observed += 1
            response_events.append({
                'timestamp': event.get('timestamp'),
                'last_token_usage': recent,
                'total_token_usage': cumulative,
            })
    return {
        'model_telemetry_source': 'codex_rollout_token_count',
        'models': sorted(models),
        'reasoning_efforts': sorted(efforts),
        'gpt_request_attempts': None,
        'gpt_successful_responses': observed if observed else None,
        'gpt_response_coverage': 'responses with nonzero last usage and increased cumulative usage',
        'model_request_wall_s': None,
        'model_request_latency_coverage': None,
        'server_inference_time_s': None,
        'server_inference_coverage': None,
        'model_compute_only_s': None,
        'usage_complete': None,
        'usage_coverage': None,
        'response_events': response_events,
        **{key: last_snapshot.get(key) if observed else None for key in TOKEN_FIELDS},
    }


def summarize_codex(codex_home, thread_ids):
    """Read only the rollout matching this episode's unique Codex thread."""
    thread_ids = sorted(set(thread_ids))
    rollout = None
    if codex_home and len(thread_ids) == 1:
        sessions = Path(codex_home).expanduser() / 'sessions'
        candidates = list(sessions.rglob(f'rollout-*-{thread_ids[0]}.jsonl'))
        if len(candidates) == 1:
            rollout = candidates[0]
    summary = summarize_codex_rollout(rollout)
    summary['codex_thread_ids'] = thread_ids
    summary['codex_rollout_found'] = rollout is not None
    summary['codex_rollout_path'] = str(rollout) if rollout is not None else None
    return summary


class EpisodeMetrics:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.start = time.perf_counter()
        self.first_frame = None
        self.first_frame_simulation_time_s = None
        self.first_success = None
        self.first_success_simulation_time_s = None
        self.agent_end = None
        self.result_time = None
        self.model_requests = []
        self.tools = []
        self.last_assessment = None

    def event(self, kind, **values):
        record = {
            'event': kind,
            'utc_unix_s': time.time(),
            'session_elapsed_s': time.perf_counter() - self.start,
            **values,
        }
        with (self.directory / 'metrics_events.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
        return record

    def frame(self, simulation_time_s):
        if self.first_frame is None:
            self.first_frame = time.perf_counter()
            self.first_frame_simulation_time_s = simulation_time_s
            self.event('first_frame', simulation_time_s=simulation_time_s)

    def assessment(self, assessment, simulation_time_s, tick):
        self.last_assessment = assessment
        if assessment.get('status') == 'succeeded' and self.first_success is None:
            self.first_success = time.perf_counter()
            self.first_success_simulation_time_s = simulation_time_s
            self.event('first_native_success', simulation_time_s=simulation_time_s, tick=tick)
        self.event('native_assessment', assessment=assessment,
                   simulation_time_s=simulation_time_s, tick=tick)

    def mark_result(self):
        """Mark when the episode outcome is known, before simulator teardown."""
        if self.result_time is None:
            self.result_time = time.perf_counter()
            self.event('episode_result')

    @contextmanager
    def tool(self, name, arguments):
        start = time.perf_counter()
        item = dict(name=name, arguments=arguments, ok=False)
        self.event('tool_start', **item)
        try:
            yield item
            item['ok'] = True
        except BaseException as exc:
            item['error'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            item['elapsed_s'] = time.perf_counter() - start
            self.tools.append(item)
            self.event('tool_end', **item)

    def model_transport(self, transport):
        """Record raw provider usage, including absent fields, for the official loop."""
        def post(url, body, timeout_s):
            start = time.perf_counter()
            item = dict(request_index=len(self.model_requests), model=body.get('model'),
                        status='pending', usage=None, server_inference_time_s=None)
            self.model_requests.append(item)
            self.event('model_request_start', **item)
            try:
                status, response = transport(url, body, timeout_s)
                item.update(http_status=status, status='completed' if status == 200 else 'http_error')
                if isinstance(response, dict):
                    item['returned_model'] = response.get('model')
                    item['usage'] = provider_usage(response)
                    item['server_inference_time_s'] = provider_inference_time(response)
                return status, response
            except Exception as exc:
                item.update(status='transport_error', error=type(exc).__name__)
                raise
            finally:
                item['elapsed_s'] = time.perf_counter() - start
                self.event('model_request_end', **item)
        return post

    def openai_summary(self):
        event_path = self.directory / 'openai_events.jsonl'
        attempts = [event for event in load_events(event_path) if event.get('type') == 'request']
        event_file_present = event_path.is_file()
        success = sum(event.get('ok') is True for event in attempts)
        latency, latency_coverage = summarize_samples(event.get('latency_s') for event in attempts)
        compute, compute_coverage = summarize_samples(
            request['server_inference_time_s'] for request in self.model_requests
        )
        totals = {}
        coverage = {}
        for key in TOKEN_FIELDS:
            totals[key], coverage[key] = summarize_samples(
                (r['usage'] or {}).get(key) for r in self.model_requests
            )
        return dict(
            model_telemetry_source='openai_events.jsonl, provider responses',
            gpt_request_attempts=len(attempts) if event_file_present else None,
            gpt_successful_responses=success if event_file_present else None,
            model_request_wall_s=latency,
            model_request_latency_coverage=latency_coverage,
            provider_transport_attempts_logged=len(self.model_requests),
            provider_response_records=sum('http_status' in request for request in self.model_requests),
            usage_coverage=coverage,
            usage_complete=(
                bool(success) and len(attempts) == len(self.model_requests)
                and all(
                    all((request['usage'] or {}).get(key) is not None for key in TOKEN_FIELDS[:2])
                    for event, request in zip(attempts, self.model_requests)
                    if event.get('ok') is True
                )
            ),
            server_inference_time_s=compute,
            server_inference_coverage=compute_coverage,
            model_compute_only_s=compute,
            **totals,
        )

    def finish(self, *, host_counts, simulation_time_s, status, codex_rollout=None,
               model_telemetry=None):
        end = time.perf_counter()
        if model_telemetry is None:
            if codex_rollout is not None:
                model_telemetry = summarize_codex_rollout(codex_rollout)
            else:
                model_telemetry = self.openai_summary()
        summary = dict(
            status=status,
            session_wall_s=end-self.start,
            first_frame_to_end_s=end-self.first_frame if self.first_frame is not None else None,
            first_frame_to_result_s=(
                self.result_time-self.first_frame
                if self.result_time is not None and self.first_frame is not None else None
            ),
            result_to_session_end_s=end-self.result_time if self.result_time is not None else None,
            first_frame_to_first_success_s=(
                max(0.0, self.first_success-self.first_frame)
                if self.first_success is not None and self.first_frame is not None else None
            ),
            first_frame_simulation_time_s=self.first_frame_simulation_time_s,
            first_success_simulation_time_s=self.first_success_simulation_time_s,
            simulation_time_from_first_frame_s=(
                simulation_time_s-self.first_frame_simulation_time_s
                if simulation_time_s is not None and self.first_frame_simulation_time_s is not None
                else None
            ),
            simulation_time_s=simulation_time_s,
            model_latency_definition='each request send to full response or failure; excludes retry sleeps',
            tool_elapsed_s=sum(tool['elapsed_s'] for tool in self.tools),
            tools=self.tools,
            actions=host_counts,
            final_assessment=self.last_assessment,
            **model_telemetry,
        )
        path = self.directory / 'metrics.json'
        temp = path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
        temp.replace(path)
        return summary
