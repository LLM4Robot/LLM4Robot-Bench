import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from .parallel import jobs, GPUS, run_queue, completed

class ParallelTests(unittest.TestCase):
    def test_plan_exactly_sixteen_unique_episodes(self):
        plan=jobs()
        self.assertEqual(len(plan),16)
        self.assertEqual(len({(j['task'],j['seed']) for j in plan}),16)
        self.assertEqual({j['seed'] for j in plan},{1,2})
        self.assertNotIn(2,GPUS)
        self.assertEqual(len(GPUS),7)

    def test_busy_gpu_skipped_and_completed_failure_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir()
            plan={'jobs':jobs(),'gpus':GPUS}
            first=plan['jobs'][0];p=root/first['id']/first['task'];p.mkdir(parents=True)
            record={'status':'finished','task_evaluated':True,'success':False}
            (p/'completion.json').write_text(json.dumps(record))
            issued=[]
            program='''import json,sys,time
from pathlib import Path
p=Path(sys.argv[1])/sys.argv[2];p.mkdir(parents=True)
time.sleep(.03)
(p/'completion.json').write_text(json.dumps({'status':'finished','task_evaluated':True,'success':False}))
'''
            def command(job,gpu,path):
                issued.append((job['id'],gpu))
                return [sys.executable,'-c',program,str(path),job['task']],dict(os.environ)
            # Real subprocesses and queue scheduling, no model or simulator.
            result=run_queue(root,plan,command=command,devices=lambda:({1,2},set(range(8))),interval=.01)
            self.assertEqual(result,0)
            self.assertEqual(len(issued),15)
            self.assertFalse(any(g in {1,2} for _,g in issued))
            self.assertEqual((p/'completion.json').read_text(),json.dumps(record))
            self.assertTrue(all(completed(root/j['id'],j['task']) for j in jobs()))
            issued.clear()
            self.assertEqual(run_queue(root,plan,command=command,devices=lambda:({1,2},set(range(8))),interval=.01),0)
            self.assertEqual(issued,[])

    def test_all_seeds_skip_two_and_dispatch_twenty_two_on_eight_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'logs').mkdir()
            plan={'jobs':jobs((0,1,2)), 'gpus':list(range(8))}
            self.assertEqual(len({j['id'] for j in plan['jobs']}),24)
            for job in plan['jobs'][:2]:
                p=root/job['id']/job['task'];p.mkdir(parents=True)
                (p/'completion.json').write_text(json.dumps({'status':'finished','task_evaluated':True,'success':False}))
            issued=[]
            code="import json,sys,time;from pathlib import Path;p=Path(sys.argv[1])/sys.argv[2];p.mkdir(parents=True);time.sleep(.1);(p/'completion.json').write_text(json.dumps({'status':'finished','task_evaluated':True,'success':False}))"
            def command(job,gpu,path):
                issued.append((job['id'],gpu))
                return [sys.executable,'-c',code,str(path),job['task']],dict(os.environ)
            self.assertEqual(run_queue(root,plan,command=command,devices=lambda:(set(),set(range(8))),interval=.01),0)
            self.assertEqual(len(issued),22)
            self.assertEqual({gpu for _,gpu in issued},set(range(8)))
            self.assertTrue(all(completed(root/j['id'],j['task']) for j in plan['jobs']))
            issued.clear()
            self.assertEqual(run_queue(root,plan,command=command,devices=lambda:(set(),set(range(8))),interval=.01),0)
            self.assertEqual(issued,[])

    def test_single_active_episode_per_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'logs').mkdir();issued=[]
            # A per-GPU exclusive sentinel detects overlap in actual children.
            code='''import os,sys,json,time
from pathlib import Path
root=Path(sys.argv[1]);lock=root/('gpu'+sys.argv[2]);fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
try:
 time.sleep(.05)
 p=root/sys.argv[3]/sys.argv[4];p.mkdir(parents=True)
 (p/'completion.json').write_text(json.dumps({'status':'finished','task_evaluated':True,'success':False}))
finally:os.close(fd);lock.unlink()
'''
            def command(job,gpu,path):
                return [sys.executable,'-c',code,str(root),str(gpu),job['id'],job['task']],dict(os.environ)
            self.assertEqual(run_queue(root,{'jobs':jobs(),'gpus':[0,3]},command=command,devices=lambda:(set(),{0,3}),interval=.01),0)

if __name__=='__main__':unittest.main()
