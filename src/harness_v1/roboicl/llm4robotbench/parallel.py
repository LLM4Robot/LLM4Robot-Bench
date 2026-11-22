"""Additional seed-1/2 episodes; one subprocess per available physical GPU."""
import argparse
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .settings import ADAPTER_DIR, ADAPTER_ROOT

TASKS = 'L1-03 L2-01 L2-02 L2-06 L3-01 L3-04 L3-03 L3-02'.split()
GPUS = [0, 1, 3, 4, 5, 6, 7]


def jobs(seeds=(1, 2)):
    return [{'task': task, 'seed': seed, 'id': f'{task}_seed{seed}'}
            for seed in seeds for task in TASKS]


def gpu_processes():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True, timeout=15)
    mapping = {uuid.strip(): int(index) for index, uuid in
               (line.split(',') for line in result.stdout.splitlines() if line.strip())}
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True, timeout=15)
    busy = set()
    for line in result.stdout.splitlines():
        uuid = line.split(',')[0].strip()
        if uuid in mapping:
            busy.add(mapping[uuid])
    return busy, set(mapping.values())


def assigned_gpu(path):
    manifest = path / 'batch.json'
    return json.loads(manifest.read_text())['gpu'] if manifest.exists() else None


def completed(path, task):
    record = path / task / 'completion.json'
    if not record.exists():
        return False
    result = json.loads(record.read_text())
    return result.get('status') == 'finished' and result.get('task_evaluated') is True


def run_queue(root, plan, *, command=None, devices=gpu_processes, interval=5):
    pending = deque(job for job in plan['jobs'] if not completed(root/job['id'], job['task']))
    active = {}
    failed = []
    def default_command(job, gpu, path):
        env = dict(os.environ, ROBOICL_MODEL=plan['model'], ASTRA_ENDPOINT=plan['endpoint'],
            ROBOICL_BATCH_TASKS=job['task'], ROBOICL_BATCH_SEED=str(job['seed']),
            ROBOICL_BATCH_GPU=str(gpu), ROBOICL_BATCH_GRAVITY='on', ROBOICL_BATCH_HORIZON='5')
        return ['bash', str(ADAPTER_DIR / 'run_all.sh'), str(path), '--resume-interrupted'], env
    command = command or default_command
    try:
        waiting = False
        while pending or active:
            for gpu, (process, job, log) in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                log.close()
                del active[gpu]
                valid = completed(root/job['id'], job['task'])
                print(f'DONE {job["id"]}: GPU={gpu}; exit={status}; completed={valid}', flush=True)
                if status != 0 or not valid:
                    failed.append(job['id'])
            busy, known = devices()
            for gpu in plan['gpus']:
                if not pending:
                    break
                if gpu not in known or gpu in busy or gpu in active:
                    continue
                candidate = next((j for j in pending if assigned_gpu(root/j['id']) in (None, gpu)), None)
                if candidate is None:
                    continue
                pending.remove(candidate)
                cmd, env = command(candidate, gpu, root/candidate['id'])
                logfile = root/'logs'/f'{candidate["id"]}.log'
                log = logfile.open('a')
                try:
                    process = subprocess.Popen(cmd, cwd=ADAPTER_ROOT, env=env, stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                active[gpu] = process, candidate, log
                print(f'RUN {candidate["id"]}: GPU={gpu}; log={logfile}', flush=True)
                waiting = False
            if pending and not active and not waiting:
                print('WAIT: requested GPUs are occupied; existing experiments are left running.', flush=True)
                waiting = True
            if pending or active:
                time.sleep(interval)
    except BaseException as exc:
        # Signal only subprocesses owned by this launcher. Their own episode
        # launcher handles its simulator/planner group and writes interruption.
        for process, _, _ in active.values():
            if process.poll() is None:
                try:os.killpg(process.pid, signal.SIGINT)
                except ProcessLookupError:pass
        for process, _, log in active.values():
            process.wait()
            log.close()
        if isinstance(exc, KeyboardInterrupt):
            return 130
        raise
    if any(root.rglob('completion.json')):
        with (root/'success_rates.md').open('w') as out:
            subprocess.run([sys.executable, '-m', 'llm4robotbench.report', str(root)],
                           cwd=ADAPTER_ROOT, stdout=out, check=True)
    print(f'Queue finished; incomplete/error episodes: {failed}', flush=True)
    return 2 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--all-seeds', action='store_true', help='Seeds 0,1,2 on GPUs 0-7; completed episodes are skipped')
    args = parser.parse_args()
    selected_gpus = list(range(8)) if args.all_seeds else GPUS
    selected_seeds = (0, 1, 2) if args.all_seeds else (1, 2)
    plan = {'model': os.environ.get('ROBOICL_MODEL', 'gpt-6.2-sol'),
            'endpoint': os.environ.get('ASTRA_ENDPOINT', 'https://api.openai.com/v1/responses'),
            'effort': 'xhigh', 'horizon': 5, 'robot_gravity_compensation': True,
            'gpus': selected_gpus, 'jobs': jobs(selected_seeds)}
    if args.plan_only:
        print(json.dumps(plan, indent=2));return 0
    from .preflight import check_api, check_local
    check_local(selected_gpus[0])
    check_api(plan['endpoint'], plan['model'])
    root = args.output.resolve();root.mkdir(parents=True, exist_ok=True)
    with (root/'.parallel.lock').open('a') as lock:
        try:fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:parser.error('This parallel queue is already running')
        manifest = root/'parallel.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                parser.error('Existing parallel settings differ; select a new output directory')
        elif any(p.name != '.parallel.lock' for p in root.iterdir()):
            parser.error('Nonempty output directory without a parallel manifest')
        else:manifest.write_text(json.dumps(plan,indent=2)+'\n')
        (root/'logs').mkdir(exist_ok=True)
        remaining = sum(not completed(root/j['id'], j['task']) for j in plan['jobs'])
        print(f'{len(plan["jobs"])} total episodes; remaining={remaining}; seeds={selected_seeds}; GPUs={selected_gpus}; output={root}', flush=True)
        return run_queue(root,plan)

if __name__=='__main__':raise SystemExit(main())
