"""Synthetic parser controls and provisional sizing checks;no model training or GPU needed."""
import contextlib,copy,importlib.util,io,json,shutil,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('audit_tool',ROOT/'analyze_growth_evidence.py');tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)
TOK='e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b'
STAGES=[('upcycle-fixed','A'),('depth-terminal-fixed','A'),('depth-interior-fixed','A'),('experts-fixed','A'),('experts-fixed','C'),('upcycle-informed','B'),('depth-terminal-informed','B'),('depth-interior-informed','B'),('experts-informed','B'),('experts-informed','D')]
def fixture():
 files={}
 for seed in (1234,1235):
  runs=[]
  for stage,arm in STAGES:
   row=dict(step=1,**{'train/scored_tokens':100,'perf/step_ms':100,'perf/optimizer_ms':10,'perf/batch_fetch_ms':2,'val/bpb':2.,'val/utf8_bytes':100})
   runs.append(dict(stage=stage,arm=arm,seed=seed,parameters=52671265,targets=100,peak_allocated_gib=1,rows=[row]))
   prefix=f'qualification/{seed}/{stage}';fixed=stage.endswith('-fixed')
   files[f'{prefix}/prepared/{arm}.json']=dict(initializer=dict(sha256=('a' if fixed else 'b')*64),lineage=dict(source_checkpoint_sha256=('c' if fixed else 'd')*64),budget=dict(prefix_sha256=str(seed)))
   files[f'{prefix}/runs/{arm}-s{seed}/attempts/0001/manifest.json']=dict(config=dict(optim=dict(name='muon',lr=.001,muon_lr=.006,schedule='wsd',warmup_frac=.05,decay_frac=.1,final_lr_frac=0,weight_decay=0),run=dict(seed=seed,batch_size=2,micro_batch_size=1,dtype='fp32',grad_clip=1)),artifacts=dict(tokenizer_sha256=TOK),bpb_policy='same',heldout_sha256='debug-only',heldout_sources_sha256=None)
  files[f'qualification/{seed}/summary.json']=dict(seed=seed,status='PASS',runs=runs)
 return files
class PreparationTests(unittest.TestCase):
 def run_case(self,mutate=None):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);files=fixture()
   if mutate:mutate(files)
   zpath=root/'synthetic-fixture.zip'
   with zipfile.ZipFile(zpath,'w') as z:
    for name,value in files.items():z.writestr(name,json.dumps(value))
   with contextlib.redirect_stdout(io.StringIO()):return tool.analyze(zpath,root/'result',False)
 def test_complete_fixture(self):self.assertTrue(self.run_case()['checks_pass'])
 def test_warmup_change_rejected(self):
  def mutate(f):f['qualification/1234/experts-fixed/runs/C-s1234/attempts/0001/manifest.json']['config']['optim']['warmup_frac']=.2
  self.assertFalse(self.run_case(mutate)['checks_pass'])
 def test_initializer_change_rejected(self):
  def mutate(f):f['qualification/1234/experts-fixed/prepared/C.json']['initializer']['sha256']='f'*64
  self.assertFalse(self.run_case(mutate)['checks_pass'])
 def test_failed_summary_is_partial(self):
  def mutate(f):f['qualification/1234/summary.json']['status']='FAILED'
  r=self.run_case(mutate);self.assertTrue(r['partial']);self.assertFalse(r['checks_pass'])
 def test_missing_tokenizer_rejected(self):
  def mutate(f):f['qualification/1234/experts-fixed/runs/A-s1234/attempts/0001/manifest.json']['artifacts']={}
  self.assertFalse(self.run_case(mutate)['checks_pass'])
 def test_actual_lr_sources(self):
  spec=importlib.util.spec_from_file_location('lr_audit',ROOT/'audit_lr_reset_evidence.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);r=m.audit(ROOT/'evidence/lr-reset-v1');self.assertLess(r['rows'][0]['delta'],0);self.assertGreater(r['rows'][1]['delta'],0);self.assertTrue(all(x['model_parameters']==52671265 for x in r['rows']))
 def test_target_counts_are_provisional(self):
  with tempfile.TemporaryDirectory() as t:
   d=Path(t);shutil.copyfile(ROOT/'target_planning/build_target_paths.py',d/'build_target_paths.py');repo=ROOT.parents[3]; (d/'teams/05-architecture/docs').mkdir(parents=True); (d/'teams/05-architecture/scripts').mkdir(parents=True); shutil.copyfile(repo/'teams/05-architecture/docs/model_designs_v1.md',d/'teams/05-architecture/docs/model_designs_v1.md'); shutil.copyfile(repo/'teams/05-architecture/scripts/model_design_search.py',d/'teams/05-architecture/scripts/model_design_search.py')
   subprocess.run([sys.executable,str(d/'build_target_paths.py'),'--repo',str(d)],check=True,stdout=subprocess.DEVNULL);q=json.loads((d/'target-paths.json').read_text(encoding='utf8'));self.assertIn('not a production scale decision',q['source_review_status']);self.assertEqual(q['source_revision'],'8e45f2ab3847bc95911e9a3e8ac9c6cb9ee7f59d')
   rows=[r for r in q['stage_rows'] if r['stage']=='expert_growth' and r['variant']=='reference_zero_shared'];self.assertEqual([r['parameters']['total'] for r in rows],[29729754145,98382319649])
   for r in q['stage_rows']:
    self.assertEqual(r['parameters']['head_dim'],128)
    if r['experts']!=1:self.assertEqual(r['experts']%8,0)
if __name__=='__main__':unittest.main()


def test_review_audit_rejects_changed_completion_exposure():
 import importlib.util
 import pytest
 spec=importlib.util.spec_from_file_location('review_audit',ROOT/'audit_review_evidence.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 assert module.audit(ROOT)['completion_records']==24
 collection=json.loads((ROOT/'evidence/kaggle-screen-v1/results/completion-receipts.json').read_text())
 index=json.loads((ROOT/'ARCHIVE_INDEX.json').read_text())
 rows=json.loads((ROOT/'evidence/kaggle-screen-v1/results/audit.json').read_text())['rows']
 collection['receipts'][0]['record']['loss_targets']+=1
 with pytest.raises(AssertionError):module.validate_completion_records(collection,index,rows)


def test_review_audit_rejects_corrupt_collected_record():
 from unittest.mock import patch
 import pytest
 spec=importlib.util.spec_from_file_location('review_collection_audit',ROOT/'audit_review_evidence.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 target=ROOT/'evidence/shared-qualification-v1/recovery-records.json'
 data=json.loads(target.read_text(encoding='utf8'));first=next(iter(data['records'].values()));first['text']+=' '
 original=Path.read_text
 with patch.object(Path,'read_text',lambda path,*a,**k:json.dumps(data) if path==target else original(path,*a,**k)):
  with pytest.raises(AssertionError):module.audit(ROOT)
