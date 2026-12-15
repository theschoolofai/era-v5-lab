"""Local regression checks for config validation and final watchdog exit metadata."""
import sys,unittest,os,threading,json,time,subprocess,concurrent.futures,tempfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'teams/05-architecture/tests'),str(ROOT/'teams/05-architecture/harness'),str(ROOT/'teams/07-infrastructure')]
REPO=ROOT
import train_week2
from week2.watchdog import StepWatchdog

class Deadline(unittest.TestCase):
    def test_invalid_limits_refused_before_input_reads(self):
        required=['train_week2.py','--config','unused','--tokenizer','unused','--byte-table','unused',
                  '--heldout-data','unused','--out','unused','--eval-batch-tokens','1']
        for value in ['0','-1','nan','inf','-inf']:
            with self.subTest(value=value),patch.object(sys,'argv',required+['--final-checkpoint-timeout-s='+value]),\
                 self.assertRaises(SystemExit) as error:train_week2.main()
            self.assertEqual(error.exception.code,2)

    def test_final_timeout_uses_existing_retry_contract_with_phase(self):
        # Force the real timer branch synchronously, with only process termination intercepted.
        timer=StepWatchdog.__new__(StepWatchdog)
        timer.limit_s=2.;timer.phase='final_checkpoint';timer._committed=1
        timer._completed=2;timer._condition=threading.Condition();timer._closed=False;timer._started_at=0.
        with patch('week2.watchdog.time.monotonic',return_value=3.),patch('week2.watchdog.faulthandler.dump_traceback'),\
             patch('week2.watchdog.emit') as emit,patch('week2.watchdog.write_exit_note') as note,\
             patch('week2.watchdog.os._exit',side_effect=SystemExit(75)),self.assertRaises(SystemExit):timer._watch()
        self.assertEqual(emit.call_args.kwargs['phase'],'final_checkpoint')
        self.assertEqual(emit.call_args.kwargs['last_observed_commit'],1)
        self.assertEqual(note.call_args.args[:3],(75,'hang_watchdog',2))
        self.assertIn('last observed committed step 1',note.call_args.args[3])

    def test_existing_optimizer_timeout_event_is_unchanged(self):
        timer=StepWatchdog.__new__(StepWatchdog)
        timer.limit_s=2.;timer.phase='optimizer';timer._committed=None
        timer._completed=2;timer._condition=threading.Condition();timer._closed=False;timer._started_at=0.
        with patch('week2.watchdog.time.monotonic',return_value=3.),patch('week2.watchdog.faulthandler.dump_traceback'),\
             patch('week2.watchdog.emit') as emit,patch('week2.watchdog.write_exit_note'),\
             patch('week2.watchdog.os._exit',side_effect=SystemExit(75)),self.assertRaises(SystemExit):timer._watch()
        self.assertEqual(emit.call_args.kwargs,dict(step=2,idle_s=3.,limit_s=2.))

def worker(root,kind):
    import torch
    torch.set_num_threads(1)
    import test_week2_exposure_commit as base
    import train_week2 as trainer
    import ckpt.ckpt as ck
    ck.provenance(os.environ.get('GIT_SHA',''))
    t=base.Commit();cfg,art,args=t.setup_run(root)
    args+=['--out',str(root/kind),'--checkpoint-store',str(root/'store'),'--run-id','r1',
           '--checkpoint-interval-s','0.0001','--watchdog-s','0' if kind=='step_off' else '5']
    if kind!='resume':budget=t.budget(root)
    else:budget=['--exposure-budget',str(root/'budget.json'),'--paid-launch'];args+=['--resume-committed']
    args+=budget
    # Env-only override exercises propagation without adding a flag to G7's allowlist.
    os.environ['V5_FINAL_CHECKPOINT_TIMEOUT_S']='2' if kind in ['stall','step_off'] else '15'
    original_write=ck.dcp.FileSystemWriter.write_data;original_save=ck.Checkpointer.save
    original_restore=ck.Checkpointer.restore
    def writer(self,*a,**kw):
        if 'step_00000002-' in str(self.path) and kind in ['stall','step_off','slow']:
            (root/'blocked').write_text(str(time.monotonic()))
            if kind=='slow':time.sleep(7)
            else:
                while not (root/'release').exists():time.sleep(.02)
        return original_write(self,*a,**kw)
    def save(self,step,*a,**kw):
        result=original_save(self,step,*a,**kw)
        if step==1:
            assert self.wait();assert self.last_commit_step==1
        return result
    def restore(self,*a,**kw):
        result=original_restore(self,*a,**kw)
        if kind=='resume':
            assert result['step']==1
            (root/'restored.json').write_text(json.dumps(result))
        return result
    with patch.object(trainer,'load_runtime',return_value=cfg),patch.object(trainer,'Artifacts',return_value=art),\
         patch.object(sys,'argv',args),patch.object(ck.dcp.FileSystemWriter,'write_data',writer),\
         patch.object(ck.Checkpointer,'save',save),patch.object(ck.Checkpointer,'restore',restore):trainer.main()
    (root/(kind+'-totals.json')).write_text(json.dumps(t.totals(root)))

def launch(root,kind,expect):
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',V5_ASYNC_SAVE='1',
             V5_EVENTS_DIR=str(root/'events'),V5_RUNS_DIR=str(root/'notes'))
    with (root/(kind+'.log')).open('w') as log:
        p=subprocess.run([sys.executable,'-B',__file__,'--worker',str(root),kind],env=env,stdout=log,stderr=log,timeout=120)
    assert p.returncode==expect,(kind,p.returncode,(root/(kind+'.log')).read_text()[-5000:])
    return p.returncode

def case(root,kind):
    root.mkdir();exit=launch(root,kind,75 if kind in ['stall','step_off'] else 0)
    if exit==75:
        latest=json.loads((root/'store/r1/latest.json').read_text())
        assert latest['step']==1,latest
        events=[json.loads(l) for p in (root/'events').rglob('*.jsonl') for l in p.read_text().splitlines()]
        e=[x for x in events if x.get('event')=='train.watchdog']
        assert len(e)==1 and e[0]['phase']=='final_checkpoint' and e[0]['last_observed_commit']==1,e
        assert e[0]['limit_s']==2
        launch(root,'resume',0)
        return dict(kind=kind,exit=exit,latest_at_timeout=latest,watchdog=e[0],
                    restored=json.loads((root/'restored.json').read_text()),totals=json.loads((root/'resume-totals.json').read_text()))
    return dict(kind=kind,exit=exit,totals=json.loads((root/(kind+'-totals.json')).read_text()))

def same(a,b):
    import torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


@unittest.skipUnless(os.name == "posix", "real paid ledger needs POSIX file locks")
class FinalCheckpointIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.temp = tempfile.TemporaryDirectory(prefix="t05-final-checkpoint-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(case,cls.root/k,k) for k in ['healthy','slow','stall','step_off']]
            cls.results = {r['kind']:r for r in [f.result() for f in futures]}
        cls.baseline = torch.load(cls.root/'healthy/healthy/checkpoint.pt',weights_only=False)

    def assert_final(self,kind):
        import torch
        result=self.results[kind]
        name='resume' if kind in ['stall','step_off'] else kind
        saved=torch.load(self.root/kind/name/'checkpoint.pt',weights_only=False)
        for key in ['model','optimizer','stream','step','trace','ntp_trace','torch_rng','python_rng']:
            self.assertTrue(same(self.baseline[key],saved[key]),key)
        self.assertEqual(result['totals']['reserved'],0)
        self.assertEqual(result['totals']['accepted'],8)
        self.assertEqual(result['totals']['processed'],12 if name=='resume' else 8)

    def test_healthy_save(self):
        self.assert_final('healthy')

    def test_slow_save_has_its_own_budget(self):
        # Seven seconds exceeds the five-second step timer but not the fifteen-second final budget.
        self.assert_final('slow')

    def test_final_timeout_restores_last_commit_and_preserves_paid_replay(self):
        self.assertEqual(self.results['stall']['restored']['step'],1)
        self.assert_final('stall')

    def test_final_timeout_works_when_step_watchdog_is_off(self):
        self.assertEqual(self.results['step_off']['restored']['step'],1)
        self.assert_final('step_off')

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(Path(sys.argv[2]),sys.argv[3])
    else:unittest.main()
