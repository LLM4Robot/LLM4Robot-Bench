"""Fail before simulator startup on local dependency or API route errors.

Only GETs model metadata; this check never generates model output.
"""
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from urllib.parse import quote, urlsplit

from .settings import DEFAULT_BENCH, add_benchmark


def configure_network():
    proxy = os.environ.get('ROBOICL_PROXY')
    if proxy:
        u = urlsplit(proxy)
        if u.scheme not in {'http', 'https'} or not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in {'', '/'}:
            raise ValueError('ROBOICL_PROXY must be an HTTP(S) proxy URL without credentials, query or path')
        for name in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY'):
            os.environ[name] = proxy
        os.environ['ASTRA_NETWORK_MODE'] = 'system'
    mode = os.environ.get('ASTRA_NETWORK_MODE', 'system')
    if mode not in {'system', 'direct'}:
        raise ValueError('ASTRA_NETWORK_MODE must be system or direct')
    return mode


def check_api(endpoint, model):
    mode = configure_network()
    u = urlsplit(endpoint)
    if u.scheme != 'https' or not u.hostname or u.username or u.password or u.query or u.fragment or not u.path.endswith('/responses'):
        raise ValueError('Set a complete HTTPS Responses endpoint without embedded credentials/query parameters')
    key = os.environ.get('ASTRA_API_KEY')
    if not key:
        raise ValueError('ASTRA_API_KEY is missing in this terminal')
    proxies = {} if mode == 'direct' else urllib.request.getproxies()
    bypass = urllib.request.proxy_bypass(u.hostname)
    route = proxies.get('https') if not bypass else None
    proxy = urlsplit(route) if route else None
    label = f'{proxy.scheme}://{proxy.hostname}:{proxy.port}' if proxy else 'direct'
    print(f'PREFLIGHT API route={label}; model={model}', flush=True)
    # Models retrieval is an official OpenAI endpoint. Do not assume third-party
    # providers implement it or send credentials to a different origin.
    if u.hostname != 'api.openai.com':
        raise ValueError('Batch API preflight currently supports api.openai.com; validate other providers explicitly before batch use')
    url = endpoint[:-len('/responses')] + '/models/' + quote(model, safe='')
    request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + key})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    try:
        with opener.open(request, timeout=20) as reply:
            data = json.load(reply)
    except urllib.error.HTTPError as exc:
        # Provider error bodies may echo credentials; only print stable metadata.
        raise RuntimeError(f'API model check HTTP {exc.code}; verify key/project/model permission (no generation sent)') from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f'API route unavailable: {label}; {type(exc).__name__}. Verify your network and optional ROBOICL_PROXY (no generation sent)') from None
    if data.get('id') != model:
        raise RuntimeError('API returned unexpected model metadata')
    print('PREFLIGHT API authentication/model metadata: PASS (no generation sent)', flush=True)


def check_local(gpu):
    add_benchmark(DEFAULT_BENCH)
    from robot_tasks.registry import TASKS, resolve_task
    from robot_tasks.task_ids import public_task_id
    from robot_tasks.robots.audit import require_cartesian_sim_ready
    from roboicl.upstream import verify_submodules
    verify_submodules()
    tasks = sorted({public_task_id(k) for k, v in TASKS.items() if k.startswith('L') and v.implemented})
    if len(tasks) != 32:
        raise ValueError(f'Expected 32 settings, found {len(tasks)}')
    for task in tasks:
        _, config = resolve_task(task)
        require_cartesian_sim_ready(config.robot)
    for relative in ('.runtime/isaac51/bin/python', '.runtime/r5-curobo/bin/python', 'assets/r5/planner_reference/geometry.json'):
        if not (DEFAULT_BENCH / relative).is_file():
            raise ValueError(f'Missing runtime dependency: {relative}')
    if not shutil.which('ffmpeg'):
        os.environ['PATH'] = str(DEFAULT_BENCH / '.runtime/replay-bin') + os.pathsep + os.environ.get('PATH', '')
    if not shutil.which('ffmpeg'):
        raise ValueError('ffmpeg is missing')
    subprocess.run(['ffmpeg', '-version'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=10)
    result = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader'], check=True, capture_output=True, text=True, timeout=10)
    print(f'PREFLIGHT 32 tasks/submodules/runtime/ffmpeg: PASS; GPU {result.stdout.strip()}', flush=True)


def main():
    try:
        check_local(int(os.environ.get('ROBOICL_BATCH_GPU', '0')))
        check_api(os.environ.get('ASTRA_ENDPOINT', ''), os.environ.get('ROBOICL_MODEL', ''))
    except Exception as exc:
        print(f'PREFLIGHT FAILED: {exc}', file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
