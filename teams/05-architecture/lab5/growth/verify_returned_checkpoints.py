"""Read-only verification of downloaded model and native checkpoint files."""
import argparse,gc,hashlib,json,re,zipfile
from pathlib import Path
import torch
torch.set_num_threads(1)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint-root',type=Path,required=True)
parser.add_argument('--evidence-zip',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
ROOT=args.checkpoint_root
ZIP=args.evidence_zip
OUT=args.out
OUT.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(ZIP)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def state_sha(state):
 h=hashlib.sha256()
 for k in sorted(state):
  t=state[k].detach().cpu().contiguous()
  th=hashlib.sha256(json.dumps([str(t.dtype),list(t.shape)]).encode()+t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
  h.update(json.dumps([k,th]).encode())
 return h.hexdigest()
def trainer_sha(state):
 h=hashlib.sha256()
 for name,value in sorted(state.items()):
  h.update(name.encode());h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode())
  h.update(value.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
records=[];templates={}
for seed in [1234,1235]:
 root=json.loads(z.read(f'overnight/{seed}/summary.json'))
 for r in root['runs']:
  stage,arm=r['stage'],r['arm'];prefix=f'overnight/{seed}/{stage}/runs/{arm}-s{seed}/attempts/0001/'
  manifest=json.loads(z.read(prefix+'manifest.json'));summary=json.loads(z.read(prefix+'summary.json'))
  compact=prefix+'compaction.json' in z.namelist();p=ROOT/prefix/('model-only.pt'if compact else'checkpoint.pt')
  c=json.loads(z.read(prefix+'compaction.json'))if compact else None
  expected=c['model_only_sha256']if compact else r['checkpoint_sha256']
  checks={'file_sha256':sha(p)==expected}
  d=torch.load(p,map_location='cpu',weights_only=False,mmap=True);state=d['model'];modelhash=state_sha(state)
  checks['trainer_model_hash']=trainer_sha(state)==summary['final_model_sha256']
  checks['all_model_tensors_finite']=all(not t.is_floating_point()or bool(torch.isfinite(t).all())for t in state.values())
  spec=d['model_spec']if compact else d['growth_native']['identity']['config']['model']
  checks['model_spec_matches_manifest']=spec==manifest['config']['model']
  lineage=d['lineage']if compact else d['growth_native']['lineage']
  checks['lineage_matches_manifest']=lineage==manifest['growth_lineage']
  schema={k:[list(v.shape),str(v.dtype)]for k,v in state.items()}
  kind=(spec['n_layer'],spec['moe']['num_experts'])
  checks['same_shape_key_schema_as_peer']=kind not in templates or schema==templates[kind]
  templates[kind]=schema
  checks['layer_indices']=sorted({int(m[1])for k in state if(m:=re.match(r'blocks\.(\d+)\.',k))})==list(range(spec['n_layer']))
  for i in range(spec['n_layer']):
   for e in range(spec['moe']['num_experts']):
    for name,shape in [('gate',(spec['moe']['ffn_hidden'],spec['n_embd'])),('up',(spec['moe']['ffn_hidden'],spec['n_embd'])),('down',(spec['n_embd'],spec['moe']['ffn_hidden']))]:
     key=f'blocks.{i}.moe.experts.{e}.{name}.weight'
     if key not in state or tuple(state[key].shape)!=shape:checks['expert_shapes']=False
   for name,shape in [('gate',(256,768)),('up',(256,768)),('down',(768,256))]:
    key=f'blocks.{i}.moe.shared.0.{name}.weight'
    if key not in state or tuple(state[key].shape)!=shape:checks['shared_shapes']=False
  if compact:
   checks['compaction_model_hash']=modelhash==c['model_state_sha256']==d['model_state_sha256']
   checks['original_native_hash_receipt']=d['original_native_sha256']==c['original_native_sha256']==r['checkpoint_sha256']
  else:
   checks['step_matches']=d['step']==r['steps']
   checks['identity_matches']=d['identity_sha256']==manifest['identity_sha256']
   checks['rows_match']=d['rows']==r['rows']
   checks['resume_fields_present']=all(k in d for k in ['optimizer','stream','torch_rng','cuda_rng','python_rng','numpy_rng','trace','ntp_trace','route_window'])
   checks['hybrid_groups']=set(d['optimizer'])=={'muon','adamw'}
   checks['route_window_matches']=list(d['route_window'])==manifest['route_window']
   layout=d['growth_native']['optimizer_layout'];assigned=[n for groups in layout.values()for group in groups for n in group]
   checks['optimizer_no_duplicate_parameters']=len(assigned)==len(set(assigned))
   checks['optimizer_parameter_count']=sum(state[n].numel()for n in assigned)==r['parameters']
   checks['shape_based_optimizer_groups']=all(state[n].ndim==(2 if kind=='muon'else state[n].ndim)and (state[n].ndim==2 if kind=='muon'else state[n].ndim<2)for kind,groups in layout.items()for group in groups for n in group)
   checks['optimizer_finite']=all(not isinstance(t,torch.Tensor)or not t.is_floating_point()or bool(torch.isfinite(t).all())for opt in d['optimizer'].values()for s in opt['state'].values()for t in s.values())
  rec=dict(seed=seed,stage=stage,arm=arm,path=str(p),bytes=p.stat().st_size,kind='model_only'if compact else'native_resume',model_state_sha256=modelhash,checks=checks,pass_all=all(checks.values()))
  records.append(rec);print(seed,stage,arm,'PASS'if rec['pass_all']else {k:v for k,v in checks.items()if not v},flush=True)
  (OUT/'checkpoint-verification-progress.json').write_text(json.dumps(records,indent=2))
  del d,state;gc.collect()
result=dict(scope='CPU read/hash/state verification; no GPU evaluation or interruption replay',runtime=str(torch.__version__),checkpoints=len(records),native_resume=sum(r['kind']=='native_resume'for r in records),model_only=sum(r['kind']=='model_only'for r in records),pass_all=all(r['pass_all']for r in records),records=records)
(OUT/'checkpoint-verification.json').write_text(json.dumps(result,indent=2));print('COMPLETE',result['pass_all'])
