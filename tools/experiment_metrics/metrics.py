#!/usr/bin/env python3
"""Summarize robot experiment events using the same clock and accounting rules."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import time


TOKEN_FIELDS = ('input_tokens', 'cached_input_tokens', 'cache_write_input_tokens', 'output_tokens')
METRICS = (
    'model_requests', 'completed_generations', 'failed_requests', *TOKEN_FIELDS,
    'estimated_model_cost_usd', 'model_request_latency_sum_s', 'online_wall_s',
    'first_frame_to_success_s', 'session_wall_s',
)
IDENTITY = ('protocol_id', 'environment', 'method', 'task', 'case_id', 'phase')
TERMINALS = {'completed', 'failed', 'cancelled'}
OUTCOMES = {'success', 'failure', 'invalid'}
EVENTS = {'episode_start', 'first_frame', 'request_sent', 'request_end',
          'first_success', 'episode_result', 'session_end'}


class EpisodeLog:
    """Small writer for a runner or model client that owns an episode's clock."""

    def __init__(self, path, episode_id):
        self.path = Path(path)
        self.episode_id = episode_id

    def emit(self, event, *, t_s=None, **fields):
        row = {**fields, 'episode_id': self.episode_id, 'event': event,
               't_s': time.perf_counter() if t_s is None else t_s}
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def read_episodes(paths):
    episodes = defaultdict(list)
    for path in paths:
        with path.open(encoding='utf-8') as stream:
            for i, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                    episode_id = event['episode_id']
                    timestamp = event['t_s']
                    if (not isinstance(episode_id, str) or not episode_id or
                            type(timestamp) not in (int, float) or not math.isfinite(timestamp)):
                        raise ValueError('expected a nonempty episode_id and finite t_s')
                    if event['event'] not in EVENTS:
                        raise ValueError(f'unknown event type: {event["event"]!r}')
                    episodes[episode_id].append(event)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f'{path}:{i}: {exc}') from exc
    return episodes


def single(by_event, name, *, required=False):
    rows = by_event.get(name, [])
    if len(rows) > 1 or (required and not rows):
        raise ValueError(f'Expected {"exactly" if required else "at most"} one {name} event')
    return rows[0] if rows else None


def request_index(rows):
    index = {}
    for row in rows:
        key = row.get('request_id')
        if not isinstance(key, str) or not key:
            raise ValueError('Request events require a nonempty request_id')
        if key in index and index[key] != row:
            raise ValueError(f'Conflicting {row["event"]} events for {key}')
        index[key] = row
    return index


def count_tokens(usage, field):
    value = usage.get(field)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f'{field} must be a non-negative integer or null')
    return value


def usage_totals(samples, *, complete):
    totals = {}
    counts = {}
    for field in TOKEN_FIELDS:
        values = [v for sample in samples if (v := count_tokens(sample, field)) is not None]
        counts[field] = len(values)
        totals[field] = sum(values) if complete and len(values) == len(samples) else None
    return totals, counts


def read_usage(sample):
    if sample is not None and not isinstance(sample, dict):
        raise ValueError('Request usage must be an object or null')
    values = {k: count_tokens(sample or {}, k) for k in TOKEN_FIELDS}
    input_tokens = values['input_tokens']
    if input_tokens is not None and (values['cached_input_tokens'] or 0) + (
            values['cache_write_input_tokens'] or 0) > input_tokens:
        raise ValueError('Cached input plus cache writes exceeds total input')
    return {k: v for k, v in values.items() if v is not None}


def price_usage(usage, price):
    values = [count_tokens(usage, field) for field in TOKEN_FIELDS]
    if any(v is None for v in values):
        return None
    if all(v == 0 for v in values):
        return 0.0
    if price is None:
        return None
    input_tokens, cached, writes, output = values
    rates = ('uncached_input', 'cached_input', 'cache_write', 'output')
    units = (input_tokens - cached - writes, cached, writes, output)
    cost = 0.0
    for field, quantity in zip(rates, units):
        if quantity:
            rate = price.get(field)
            if rate is None:
                return None
            if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
                raise ValueError(f'Invalid price per million tokens: {field}')
            cost += quantity * rate / 1_000_000
    return cost


def model_summary(by_event, rates, *, logging_complete):
    sent = request_index(by_event['request_sent'])
    ended = request_index(by_event['request_end'])
    responses = set()
    samples = {}
    pricing = {}
    failed = 0
    for key, end in ended.items():
        start = sent.get(key)
        if end.get('status') not in TERMINALS or (start and start['t_s'] > end['t_s']):
            raise ValueError(f'Invalid terminal request event for {key}')
        response_id = end.get('response_id')
        if response_id is not None and (not isinstance(response_id, str) or not response_id):
            raise ValueError(f'Invalid response_id for {key}')
        identity = ('response', response_id) if response_id else ('attempt', key)
        if end['status'] == 'completed':
            responses.add(identity)
        else:
            failed += 1
        sample = read_usage(end.get('usage'))
        price_id = (start or {}).get('price_id')
        if price_id is not None and (not isinstance(price_id, str) or not price_id):
            raise ValueError(f'Invalid price_id for {key}')
        prior = samples.get(identity, {})
        if any(k in prior and prior[k] != v for k, v in sample.items()):
            raise ValueError(f'Conflicting usage for {identity}')
        prior_price = pricing.get(identity)
        if prior_price is not None and price_id is not None and prior_price != price_id:
            raise ValueError(f'Conflicting pricing for {identity}')
        samples[identity] = read_usage({**prior, **sample})
        pricing[identity] = prior_price if prior_price is not None else price_id

    if logging_complete and set(ended) - set(sent):
        raise ValueError('Request marked complete but terminal events have no matching sends')
    complete = logging_complete and set(sent) == set(ended)
    tokens, coverage = usage_totals(samples.values(), complete=complete)
    latencies = [end['t_s'] - sent[k]['t_s'] for k, end in ended.items() if k in sent]
    prices = [price_usage(s, rates.get(pricing[k])) for k, s in samples.items()]
    cost = sum(prices, 0.0) if complete and all(p is not None for p in prices) else None
    return {
        'model_requests': len(sent) if logging_complete else None,
        'completed_generations': len(responses) if complete else None,
        'failed_requests': failed if complete else None,
        'observed_requests': len(sent), 'observed_completed_generations': len(responses),
        'observed_failed_requests': failed, 'request_logging_complete': logging_complete,
        'request_end_coverage': len(latencies), 'usage_coverage': coverage,
        'unique_usage_slots': len(samples), **tokens,
        'model_request_latency_sum_s': sum(latencies) if complete else None,
        'observed_model_request_latency_sum_s': sum(latencies) if latencies else None,
        'estimated_model_cost_usd': cost,
    }


def elapsed(start, end):
    if start is None or end is None:
        return None
    value = end['t_s'] - start['t_s']
    if value < 0:
        raise ValueError(f'{end["event"]} occurs before {start["event"]}')
    return value


def summarize_episode(episode_id, events, rates):
    by_event = defaultdict(list)
    for row in events:
        by_event[row['event']].append(row)
    start = single(by_event, 'episode_start', required=True)
    result = single(by_event, 'episode_result')
    end = single(by_event, 'session_end')
    frame = single(by_event, 'first_frame')
    success = single(by_event, 'first_success')
    metadata = {k: start.get(k) for k in IDENTITY}
    if any(not isinstance(v, str) or not v for v in metadata.values()):
        raise ValueError(f'episode_start requires nonempty {", ".join(IDENTITY)}')
    if metadata['environment'] not in ('sim', 'real'):
        raise ValueError('environment must be sim or real')
    if metadata['phase'] not in ('development', 'verification', 'evaluation'):
        raise ValueError('phase must be development, verification or evaluation')
    outcome = result.get('outcome') if result else None
    if result and outcome not in OUTCOMES:
        raise ValueError('episode_result outcome must be success, failure or invalid')
    if result and 'request_logging_complete' in result and type(result['request_logging_complete']) is not bool:
        raise ValueError('request_logging_complete must be true or false')
    for event in (result, frame, success, end):
        elapsed(start, event)
    elapsed(frame, success)
    elapsed(success, result)
    elapsed(result, end)
    elapsed(frame, end)
    cutoff = result or end
    if cutoff and any(row['t_s'] > cutoff['t_s'] for name in ('request_sent', 'request_end')
                      for row in by_event[name]):
        raise ValueError('Model events after the episode cutoff belong to a separate accounting phase')
    if any(row['t_s'] < start['t_s'] for name in ('request_sent', 'request_end') for row in by_event[name]):
        raise ValueError('Model events occur before episode_start')
    return {
        'episode_id': episode_id, **metadata, 'outcome': outcome,
        'termination_reason': result.get('reason') if result else None,
        'online_wall_s': elapsed(frame, result),
        'first_frame_to_success_s': elapsed(frame, success) if outcome == 'success' else None,
        'session_wall_s': elapsed(start, end),
        **model_summary(by_event, rates, logging_complete=bool(result and result.get('request_logging_complete') is True)),
    }


def stats(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    return {'n': len(values), 'mean': mean(values) if values else None,
            'median': median(values) if values else None, 'sum': sum(values) if values else None}


def cohorts(rows):
    groups = defaultdict(list)
    fields = ('protocol_id', 'environment', 'method', 'phase')
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        valid = [r for r in group if r['outcome'] in ('success', 'failure')]
        summaries.append({**dict(zip(fields, key)), 'all_n': len(group), 'valid_n': len(valid),
                          'success_n': sum(r['outcome'] == 'success' for r in valid),
                          'cost_all_attempts': stats(group, 'estimated_model_cost_usd'),
                          'metrics_valid_episodes': {k: stats(valid, k) for k in METRICS}})
    return summaries


def paired(rows, methods):
    a, b = methods
    if a == b:
        raise ValueError('Choose two different methods for paired reporting')
    pairs = defaultdict(dict)
    for row in rows:
        if row['phase'] != 'evaluation' or row['method'] not in methods or row['outcome'] not in ('success', 'failure'):
            continue
        key = tuple(row[k] for k in ('protocol_id', 'environment', 'task', 'case_id'))
        if row['method'] in pairs[key]:
            raise ValueError(f'Duplicate valid episode for {key} and {row["method"]}')
        pairs[key][row['method']] = row
    groups = defaultdict(list)
    for key, pair in pairs.items():
        groups[key[:2]].append(pair)
    result = []
    for (protocol, environment), group in sorted(groups.items()):
        matched = [p for p in group if len(p) == 2]
        both_success = [p for p in matched if all(r['outcome'] == 'success' for r in p.values())]
        metrics = {}
        for field in METRICS:
            values = [(p[a][field], p[b][field]) for p in both_success if p[a][field] is not None and p[b][field] is not None]
            metrics[field] = {'n': len(values), 'mean_a': mean(x for x, _ in values) if values else None,
                              'mean_b': mean(y for _, y in values) if values else None,
                              'mean_b_minus_a': mean(y - x for x, y in values) if values else None}
        result.append({'protocol_id': protocol, 'environment': environment, 'a': a, 'b': b,
                       'matched_n': len(matched), 'unmatched_n': len(group) - len(matched),
                       'joint_success_n': len(both_success), 'joint_success_metrics': metrics})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path, help='Output JSON report')
    parser.add_argument('--csv', type=Path, help='Optional flat per-episode CSV')
    parser.add_argument('--rates', type=Path, help='Optional fixed USD price card per million tokens')
    parser.add_argument('--pair', nargs=2, metavar=('BASELINE', 'TREATMENT'))
    args = parser.parse_args()
    try:
        inputs = {p.resolve() for p in args.logs}
        if args.rates:
            inputs.add(args.rates.resolve())
        destinations = [p.resolve() for p in (args.output, args.csv) if p is not None]
        if len(set(destinations)) != len(destinations) or any(p in inputs for p in destinations):
            raise ValueError('Output paths must be distinct from one another and from all inputs')
        rate_card = json.loads(args.rates.read_text(encoding='utf-8')) if args.rates else {}
        if args.rates and (not isinstance(rate_card, dict) or not rate_card.get('id') or
                           not isinstance(rate_card.get('prices'), dict)):
            raise ValueError('Price card requires an id and a prices object')
        if any(not isinstance(price, dict) for price in rate_card.get('prices', {}).values()):
            raise ValueError('Each price-card entry must be an object')
        episodes = read_episodes(args.logs)
        if not episodes:
            raise ValueError('No episodes in the input logs')
        rows = []
        for episode_id, events in sorted(episodes.items()):
            try:
                rows.append(summarize_episode(episode_id, events, rate_card.get('prices', {})))
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f'{episode_id}: {exc}') from exc
        report = {'schema_version': 1, 'rate_card_id': rate_card.get('id'), 'episodes': rows,
                  'cohorts': cohorts(rows), 'pairs': paired(rows, args.pair) if args.pair else []}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            fields = ('episode_id', *IDENTITY, 'outcome', 'termination_reason', *METRICS,
                      'observed_requests', 'observed_completed_generations',
                      'request_logging_complete', 'request_end_coverage', 'unique_usage_slots')
            with args.csv.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
