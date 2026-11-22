"""Resume bookkeeping tests; no simulator, model calls or real run changes."""
import fcntl
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from .resume import prepare, retryable_interruption
from .settings import ADAPTER_ROOT


class ResumeTests(unittest.TestCase):
    def fixture(self, root):
        manifest = {'tasks': ['A', 'B'], 'model': 'fixture', 'protocol': 'fixture', 'horizon': 5,
            'seed': 0, 'effort': 'xhigh', 'budgets': {k: {'max_calls': 10, 'basis': 'all_requests', 'wall_time_s': 60} for k in ['A', 'B']}}
        (root / 'batch.json').write_text(json.dumps(manifest))
        return manifest

    def attempt(self, root, task, result):
        path = root / task
        path.mkdir()
        (path / 'completion.json').write_text(json.dumps(result))
        (root / f'{task}.log').write_text('retained evidence')

    def test_task_failures_are_never_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = self.fixture(root)
            self.attempt(root, 'A', {'status': 'finished', 'success': False, 'termination_reason': 'controller_safety_hold_rejected'})
            self.attempt(root, 'B', {'status': 'cancelled', 'termination_reason': 'user_interrupt', 'success': None})
            original = (root / 'A/completion.json').read_bytes()
            interrupted = (root / 'B/completion.json').read_bytes()
            self.assertEqual(prepare(root, manifest), 1)
            self.assertEqual((root / 'A/completion.json').read_bytes(), original)
            self.assertFalse((root / 'B').exists())
            archived = list((root / '_interrupted_attempts').glob('*/B/completion.json'))
            self.assertEqual(archived[0].read_bytes(), interrupted)
            self.assertEqual(prepare(root, manifest), 0)
            self.assertEqual(len(list(root.rglob('completion.json'))), 2)

    def test_unknown_error_blocks_before_any_archival(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = self.fixture(root)
            self.attempt(root, 'A', {'status': 'cancelled', 'termination_reason': 'user_interrupt'})
            self.attempt(root, 'B', {'status': 'error', 'termination_reason': 'policy_finalize_error'})
            with self.assertRaises(ValueError): prepare(root, manifest)
            self.assertTrue((root / 'A').is_dir())
            self.assertFalse((root / '_interrupted_attempts').exists())

    def test_transport_errors_only(self):
        for code in ('connection_error', 'timeout'):
            self.assertTrue(retryable_interruption({'status': 'error', 'error': f'RoboICL RequestTransportError: error_code={code}; outcome unknown'}))
        self.assertFalse(retryable_interruption({'status': 'error', 'error': 'RoboICL ValueError: invalid action'}))
        self.assertFalse(retryable_interruption({'status': 'finished', 'success': False}))

    def test_partial_attempt_preserved_with_unknown_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = self.fixture(root)
            (root / 'A').mkdir(); (root / 'A/raw.log').write_text('partial evidence')
            prepare(root, manifest)
            record = json.loads(next((root / '_interrupted_attempts').rglob('completion.json')).read_text())
            self.assertIsNone(record['success'])
            self.assertIsNone(record.get('model_calls'))
            self.assertEqual(next((root / '_interrupted_attempts').rglob('raw.log')).read_text(), 'partial evidence')

    def test_disk_full_archives_corrupt_and_infrastructure_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = self.fixture(root)
            self.attempt(root, 'A', {})
            (root / 'A/completion.json').write_bytes(b'')
            self.attempt(root, 'B', {'status': 'error', 'task_evaluated': False,
                                   'termination_reason': 'infrastructure_error', 'success': None})
            original = (root / 'B/completion.json').read_bytes()
            for task in ('A', 'B'):
                (root / f'{task}.log').write_text('OSError: [Errno 28] No space left on device')
            self.assertEqual(prepare(root, manifest), 2)
            archive = root / '_interrupted_attempts'
            self.assertEqual(next(archive.glob('*/A/completion.invalid.json')).read_bytes(), b'')
            result = json.loads(next(archive.glob('*/A/completion.json')).read_text())
            self.assertIsNone(result['success'])
            self.assertIsNone(result.get('model_calls'))
            self.assertFalse(result['task_evaluated'])
            self.assertEqual(next(archive.glob('*/B/completion.json')).read_bytes(), original)
            self.assertEqual(prepare(root, manifest), 0)

    def test_corrupt_or_infrastructure_record_without_disk_evidence_is_blocked(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); manifest = self.fixture(root)
                self.attempt(root, 'A', {'status': 'error', 'termination_reason': 'infrastructure_error'})
                if corrupt:
                    (root / 'A/completion.json').write_bytes(b'')
                with self.assertRaises(ValueError): prepare(root, manifest)
                self.assertTrue((root / 'A').exists())
                self.assertFalse((root / '_interrupted_attempts').exists())

    def test_resume_restores_subset_and_gravity_without_inherited_override(self):
        from unittest.mock import patch
        from .resume import main
        for gravity in (None, True):
            with self.subTest(gravity=gravity), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); manifest = self.fixture(root)
                manifest.update(endpoint='https://api.openai.com/v1/responses', gpu=0)
                if gravity is not None:
                    manifest['robot_gravity_compensation'] = gravity
                (root / 'batch.json').write_text(json.dumps(manifest))
                with patch('sys.argv', ['resume', str(root)]), patch('os.execvpe') as execute:
                    main()
                env = execute.call_args.args[2]
                self.assertEqual(env['ROBOICL_BATCH_TASKS'], 'A B')
                self.assertEqual(env['ROBOICL_BATCH_GRAVITY'], 'native' if gravity is None else 'on')

    @unittest.skipUnless(shutil.which("flock"), "Requires the Linux flock CLI")
    def test_shell_lock_prevents_archiving_live_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            self.attempt(root, 'A', {'status': 'cancelled', 'termination_reason': 'user_interrupt'})
            command = ['bash', '-c', 'exec 9>"$1/.batch.lock"; flock -n 9 || exit 3; "$2" -m llm4robotbench.resume "$1" --prepare', '--', str(root), sys.executable]
            with (root / '.batch.lock').open('w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                busy = subprocess.run(command, cwd=ADAPTER_ROOT, capture_output=True, text=True)
                self.assertEqual(busy.returncode, 3)
                self.assertTrue((root / 'A').exists())
            idle = subprocess.run(command, cwd=ADAPTER_ROOT, capture_output=True, text=True)
            self.assertEqual(idle.returncode, 0, idle.stderr)
            self.assertFalse((root / 'A').exists())


if __name__ == '__main__':
    unittest.main()
