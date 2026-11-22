"""Resume tasks after interruption; never retry a completed task failure."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

from .settings import ADAPTER_DIR
from .metrics import markdown


def retryable_interruption(result):
    if result.get('status') == 'finished' or result.get('task_evaluated') is True:
        return False
    if result.get('status') == 'cancelled' and result.get('termination_reason') == 'user_interrupt':
        return True
    error = result.get('error') or ''
    return (result.get('status') == 'error' and 'RequestTransportError' in error
            and re.search(r'error_code=(connection_error|timeout)(?:;|\s|$)', error) is not None)


def prepare(root, manifest):
    # Validate all candidates before moving anything. Unknown policy/runtime
    # failures require inspection; they must not become automatic retries.
    candidates = []
    for task in manifest['tasks']:
        if Path(task).name != task or task in {'.', '..'}:
            raise ValueError('Invalid task path in manifest')
        path = root / task
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f'Unexpected task output: {task}')
        completion = path / 'completion.json'
        log = root / f'{task}.log'
        disk_full = log.is_file() and 'OSError: [Errno 28] No space left on device' in log.read_text(errors='replace')
        invalid = False
        if completion.exists():
            try:
                result = json.loads(completion.read_text())
            except json.JSONDecodeError:
                if not disk_full:
                    raise
                invalid = True
                result = {}
            if result.get('status') == 'finished' or result.get('task_evaluated') is True:
                continue
            storage_interruption = disk_full and (invalid or (
                result.get('status') == 'error' and result.get('termination_reason') == 'infrastructure_error'))
            if not (storage_interruption or retryable_interruption(result)):
                raise ValueError(f'{task}: {result.get("termination_reason")}; not a recognized network/user interruption; inspect before resuming')
        candidates.append((task, path, not completion.exists() or invalid, invalid, disk_full))
    for task, path, missing, invalid, disk_full in candidates:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        archive = root / '_interrupted_attempts' / f'{task}_{stamp}_{uuid4().hex[:8]}'
        archive.mkdir(parents=True, exist_ok=False)
        path.rename(archive / task)
        log = root / f'{task}.log'
        if log.exists():
            log.rename(archive / log.name)
        if invalid:
            # Keep the original corrupt bytes as evidence, outside the report glob.
            (archive / task / 'completion.json').rename(archive / task / 'completion.invalid.json')
        if missing:
            # Preserve partial output and mark totals unknown, never zero. The
            # report recursively includes this unscored attempt in its totals.
            budget = manifest['budgets'][task]
            result = {k: manifest[k] for k in ('model', 'protocol', 'horizon', 'seed')}
            result.update(task_id=task, reasoning_effort=manifest['effort'],
                robot_gravity_compensation=manifest.get('robot_gravity_compensation'),
                model_call_cap=budget['max_calls'], model_budget_basis=budget['basis'],
                wall_time_cap_s=budget['wall_time_s'], status='cancelled', success=None,
                task_evaluated=False, termination_reason='interrupted_without_completion',
                error='Incomplete attempt archived during explicit resume; execution and token totals unknown')
            if disk_full:
                result.update(status='error', termination_reason='infrastructure_error',
                    error='Disk full (Errno 28) interrupted record writing; original evidence retained; execution and token totals unknown')
            (archive / task / 'completion.json').write_text(json.dumps(result, indent=2) + '\n')
            (archive / task / 'interruption_metrics.md').write_text(markdown(result, []))
        print(f'ARCHIVED interruption: {task} -> {archive}; restarting this task from reset', flush=True)
    return len(candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--prepare', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.batch.resolve()
    try:
        manifest = json.loads((root / 'batch.json').read_text())
        if args.prepare:
            # Only run_all owns this inherited descriptor. Hold the same lock
            # throughout archival and the subsequent queue, without a race gap.
            lock = (root / '.batch.lock').stat()
            fd = os.fstat(9)
            if (fd.st_dev, fd.st_ino) != (lock.st_dev, lock.st_ino):
                raise ValueError('Missing batch lock; invoke resume without --prepare')
            fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(root, manifest)
            return 0
        env = dict(os.environ, ASTRA_ENDPOINT=manifest['endpoint'], ROBOICL_MODEL=manifest['model'],
            ROBOICL_BATCH_GPU=str(manifest['gpu']), ROBOICL_BATCH_SEED=str(manifest['seed']),
            ROBOICL_BATCH_HORIZON=str(manifest['horizon']),
            ROBOICL_BATCH_TASKS=' '.join(manifest['tasks']),
            ROBOICL_BATCH_GRAVITY={None: 'native', True: 'on', False: 'off'}[manifest.get('robot_gravity_compensation')],
            PYTHONDONTWRITEBYTECODE='1')
        os.execvpe('bash', ['bash', str(ADAPTER_DIR / 'run_all.sh'), str(root), '--resume-interrupted'], env)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Resume stopped: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
