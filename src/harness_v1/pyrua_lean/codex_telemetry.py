"""Collect the CLI's allowlisted model telemetry locally for one experiment."""

from contextlib import contextmanager
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import gzip
import json
import math
from pathlib import Path
from threading import Thread


MODEL_EVENTS = {
    "codex.api_request", "codex.websocket_request", "codex.sse_event",
    "codex.websocket_event", "codex.conversation_starts",
}
MODEL_FIELDS = {
    "event.name", "event.kind", "event.timestamp", "model", "slug", "model_reasoning_effort",
    "input_token_count", "output_token_count", "cached_token_count",
    "cache_write_token_count", "reasoning_token_count", "duration_ms",
    "http.status_code", "success", "attempt", "ttft_ms", "api.path",
    "request.path", "endpoint", "transport", "websocket.warmup", "request_id",
    "http.response.status_code",
}
TOKEN_FIELDS = {
    "input_tokens": "input_token_count",
    "output_tokens": "output_token_count",
    "cached_input_tokens": "cached_token_count",
    "reasoning_output_tokens": "reasoning_token_count",
}
MODEL_METRICS = {
    "codex.responses_api_inference_time.duration_ms",
    "codex.responses_api_overhead.duration_ms",
}


def _attributes(attributes):
    return {a["key"]: next(iter(a["value"].values()), None)
            for a in attributes if a.get("key") in MODEL_FIELDS}


def _timestamp(event):
    value = event.get("event.timestamp")
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    value = _number(event.get("time_unix_ns"))
    return value / 1e9 if value else None


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _count(value):
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def _http_route(event):
    endpoint = event.get("endpoint") or event.get("api.path") or event.get("request.path")
    if not endpoint:
        # Older captures omitted the endpoint. Model-tagged events are from
        # the session; the legacy catalog signature is checked separately.
        return "inference" if event.get("model") or event.get("slug") else "unclassified"
    path = endpoint.split("?", 1)[0].rstrip("/")
    if path.endswith("/models") or path == "models":
        return "non_inference"
    if path.endswith("/responses") or path in {"responses", "responses_lite"}:
        return "inference"
    return "unclassified"


def _legacy_catalog_request(event):
    """Model catalog refresh as emitted by the deployed CLI 0.171."""
    # ModelsRequestTelemetry logs a boolean success without session metadata.
    # The model request emitter adds session metadata and uses status/error
    # instead of logging that boolean.
    return (not (event.get("model") or event.get("slug"))
            and _timestamp(event) is None
            and isinstance(event.get("success"), bool)
            and _count(event.get("attempt")) is not None)


def _request_outcome(event):
    success = str(event.get("success")).lower()
    code = _count(event.get("http.response.status_code") or event.get("http.status_code"))
    if event.get("has_error") is True or success == "false" or (code is not None and code >= 400):
        return "transport_error"
    return None


def _is_warmup(attempt, completion, first_ws_completion):
    if str(attempt.get("websocket.warmup", "")).lower() == "true":
        return True
    # Codex sends one v2 response.create with generate=false before the first
    # generation. CLI 0.171 omits that request flag from its log. The observed
    # initial 2-token, zero-output completion has no TTFT or reasoning effort.
    return (first_ws_completion
            and str(attempt.get("websocket.warmup", "")).lower() != "false"
            and _count(completion.get("input_token_count")) == 2
            and _count(completion.get("output_token_count")) == 0
            and completion.get("ttft_ms") is None
            and completion.get("model_reasoning_effort") is None)


def _episode_requests(events):
    attempts, completions = [], []
    pending = None
    warmups = non_inference = unclassified = unpaired = 0
    first_ws_completion = True
    for event in events:
        name = event.get("event.name")
        if name in {"codex.api_request", "codex.websocket_request"}:
            route = _http_route(event) if name == "codex.api_request" else "inference"
            if route == "non_inference" or (route == "unclassified" and _legacy_catalog_request(event)):
                non_inference += 1
                continue
            if route == "unclassified":
                unclassified += 1
                continue
            if pending is not None:
                pending["outcome"] = "unobserved_end"
            transport = "websocket" if name == "codex.websocket_request" else "http"
            outcome = _request_outcome(event)
            duration = _number(event.get("duration_ms"))
            if transport == "websocket" and str(event.get("websocket.warmup", "")).lower() == "true":
                warmups += 1
                # Keep a pending marker to consume the matching warmup completion.
                pending = {"request": event, "transport": transport, "warmup": True} if outcome is None else None
                continue
            if (outcome is not None and transport == "websocket" and first_ws_completion
                    and str(event.get("websocket.warmup", "")).lower() != "false"):
                # In a legacy capture, an initial send failure can itself be
                # the generate=false prewarm; its purpose was not logged.
                unclassified += 1
                pending = None
                continue
            pending = {
                "request": event, "transport": transport, "outcome": outcome or "unobserved_end",
                "latency_s": duration / 1000 if outcome and duration is not None else None,
            }
            attempts.append(pending)
            if outcome:
                pending = None
            continue
        kind = event.get("event.kind")
        completed = kind == "response.completed" and any(
            _count(event.get(field)) is not None for field in TOKEN_FIELDS.values())
        failed = (kind in {"response.failed", "response.incomplete"} or
                  (kind == "response.completed" and event.get("has_error") is True))
        if not completed and not failed:
            continue
        if pending is None:
            if completed:
                unpaired += 1
                completions.append(event)
            continue
        request = pending["request"]
        if pending.get("warmup") or (completed and pending["transport"] == "websocket"
                                     and _is_warmup(request, event, first_ws_completion)):
            if not pending.get("warmup"):
                attempts.remove(pending)
                warmups += 1
            first_ws_completion = False
            pending = None
            continue
        if pending["transport"] == "websocket":
            first_ws_completion = False
        if completed:
            completions.append(event)
        pending["outcome"] = "completed" if completed else "response_error"
        begin, end = _timestamp(request), _timestamp(event)
        duration = _number(request.get("duration_ms"))
        if begin is not None and end is not None and duration is not None and end >= begin:
            pending["latency_s"] = round(end - begin + duration / 1000, 6)
        pending = None
    return attempts, completions, warmups, non_inference, unclassified, unpaired


def _events(path):
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Live reads or a killed process can leave a partial JSON line.
                continue


def summarize(output, fallback):
    """Combine model-only OTLP attempts with the official runner's rollout totals."""
    path = output / "codex_model_otel.jsonl"
    if not path.exists():
        return fallback
    events = list(_events(path))
    attempts, completed, warmups, non_inference, unclassified, unpaired = _episode_requests(events)
    rollout_count = fallback.get("gpt_successful_responses")
    if fallback.get("model_telemetry_source") == "Codex OTLP and session rollout":
        if "codex_rollout_successful_responses" in fallback:
            rollout_count = fallback["codex_rollout_successful_responses"]
        else:
            rollout_count = len(fallback.get("response_events") or []) or None
    completion_agreement = rollout_count is None or rollout_count == len(completed)
    ended = sum(attempt["outcome"] != "unobserved_end" for attempt in attempts)
    latencies = [attempt["latency_s"] for attempt in attempts if attempt["latency_s"] is not None]
    # OTLP can lose unflushed events when a run is interrupted. Keep observed
    # counts and time even when a complete episode total cannot be justified.
    coverage = dict(attempts=len(attempts), resolved=ended, latency=len(latencies),
                    unpaired_completions=unpaired, unknown_request_kind=unclassified,
                    rollout_responses=rollout_count, otlp_completions=len(completed))
    resolved = attempts and ended == len(attempts) and completion_agreement and not unpaired
    observed_time = round(sum(latencies), 6) if latencies else None
    result = {
        **fallback,
        "model_telemetry_source": "Codex OTLP and session rollout",
        "codex_otel_observed_attempts": len(attempts) if attempts else None,
        "codex_otel_unclassified_requests": unclassified,
        "codex_otel_warmup_calls": warmups,
        "codex_otel_non_inference_calls": non_inference,
        "codex_rollout_successful_responses": rollout_count,
        "gpt_request_attempts": len(attempts) if resolved and not unclassified else None,
        "gpt_attempt_coverage": coverage,
        "model_request_wall_s": observed_time if resolved and len(latencies) == len(attempts) else None,
        "model_request_wall_s_observed": observed_time,
        "model_request_latency_coverage": len(latencies) if attempts else None,
        "model_request_latency_source": "OTLP request send start to terminal response or send failure",
        "model_request_attempts_observed": [
            {
                "transport": attempt["transport"],
                "model": attempt["request"].get("model") or attempt["request"].get("slug"),
                "request_timestamp": attempt["request"].get("event.timestamp"),
                "outcome": attempt["outcome"],
                "latency_s": attempt["latency_s"],
            }
            for attempt in attempts
        ],
    }
    if completed:
        result["gpt_successful_responses"] = max(len(completed), rollout_count or 0)
        result["gpt_response_coverage"] = (
            "OTLP generation completions with usage" if not rollout_count
            else "OTLP generation completions and independent rollout token-count events"
        )
        columns = {key: [_count(event.get(field)) for event in completed]
                   for key, field in TOKEN_FIELDS.items()}
        usage_counts = {key: sum(value is not None for value in values)
                        for key, values in columns.items()}
        result["usage_coverage"] = usage_counts
        result["usage_complete"] = completion_agreement and all(
            usage_counts[key] == len(completed) for key in ("input_tokens", "output_tokens"))
        for key, values in columns.items():
            if result.get(key) is None and usage_counts[key] == len(completed) and completion_agreement:
                result[key] = sum(values)
    inference = [e for e in events if e.get("name") == "codex.responses_api_inference_time.duration_ms"
                 and _count(e.get("count")) is not None and _number(e.get("sum")) is not None]
    by_series = {}
    for item in inference:
        key = (json.dumps(item["attributes"], sort_keys=True), item.get("startTimeUnixNano"),
               item.get("timeUnixNano") if item.get("temporality") == 1 else None)
        if key not in by_series or int(item["timeUnixNano"] or 0) > int(by_series[key]["timeUnixNano"] or 0):
            by_series[key] = item
    inference_count = sum(_count(item["count"]) for item in by_series.values())
    if inference_count and completed and completion_agreement and inference_count == len(completed):
        seconds = sum(_number(item["sum"]) for item in by_series.values()) / 1000
        result.update(server_inference_time_s=seconds, model_compute_only_s=seconds,
                      server_inference_coverage=inference_count,
                      server_inference_source="Codex provider inference duration histogram")
    return result


@contextmanager
def collect(output):
    """Serve the local OTLP JSON endpoint and persist only typed telemetry fields."""
    output.mkdir(parents=True, exist_ok=True)

    class Receiver(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4_000_000:
                    self.send_error(413)
                    return
                payload = self.rfile.read(length)
                if self.headers.get("Content-Encoding") == "gzip":
                    payload = gzip.decompress(payload)
                data = json.loads(payload)
                records = []
                for batch in data.get("resourceLogs", []):
                    for scope in batch.get("scopeLogs", []):
                        for event in scope.get("logRecords", []):
                            attrs = _attributes(event.get("attributes", []))
                            if attrs.get("event.name") in MODEL_EVENTS:
                                # Preserve only the presence of an error. Free-form
                                # backend errors can contain credentials or inputs.
                                if any(a.get("key") == "error.message" and a.get("value")
                                       for a in event.get("attributes", [])):
                                    attrs["has_error"] = True
                                records.append({"kind": "log",
                                                "time_unix_ns": event.get("timeUnixNano"),
                                                **attrs})
                for batch in data.get("resourceMetrics", []):
                    for scope in batch.get("scopeMetrics", []):
                        for metric in scope.get("metrics", []):
                            if metric.get("name") not in MODEL_METRICS:
                                continue
                            histogram = metric.get("histogram", {})
                            for point in histogram.get("dataPoints", []):
                                records.append({"kind": "model_histogram", "name": metric["name"],
                                                "unit": metric.get("unit"),
                                                "temporality": histogram.get("aggregationTemporality"),
                                                **{key: point.get(key) for key in
                                                   ("startTimeUnixNano", "timeUnixNano", "count", "sum")},
                                                "attributes": _attributes(point.get("attributes", []))})
                if records:
                    with (output / "codex_model_otel.jsonl").open("a") as stream:
                        stream.write("".join(json.dumps(record) + "\n" for record in records))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
            except (OSError, ValueError, TypeError, KeyError):
                self.send_error(400)

    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            yield [
                "-c", "otel.log_user_prompt=false",
                "-c", f'otel.exporter={{otlp-http={{endpoint="{endpoint}/v1/logs",protocol="json"}}}}',
                "-c", f'otel.metrics_exporter={{otlp-http={{endpoint="{endpoint}/v1/metrics",protocol="json"}}}}',
            ]
        finally:
            server.shutdown()
            thread.join()


def main():
    """Recompute metrics from a finished run without touching its native logs."""
    from episode_metrics import summarize_codex

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--codex-home", type=Path)
    args = parser.parse_args()
    generation_file = args.run_dir / "generation.json"
    generation = json.loads(generation_file.read_text()) if generation_file.is_file() else {}
    fallback = generation.get("model_telemetry") or {}
    if args.codex_home is not None:
        cli_path = args.run_dir / "codex_events.jsonl"
        thread_ids = [event["thread_id"] for event in _events(cli_path)
                      if event.get("type") == "thread.started" and event.get("thread_id")]
        fallback = summarize_codex(str(args.codex_home), thread_ids)
    print(json.dumps(summarize(args.run_dir, fallback), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
