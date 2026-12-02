from pathlib import Path
import gc,hashlib,json,sys
import torch
from types import SimpleNamespace
import argparse
parser=argparse.ArgumentParser(description="Verify saved Run 3 initializer/native tensors on CPU; never trains or resumes")
parser.add_argument('--root',type=Path,required=True);parser.add_argument('--audit',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args();OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=True);audit=json.loads(args.audit.read_text(encoding='utf8'));ROOT=args.root.resolve()
if not (ROOT/'LR_LENGTH_PACKAGE.json').is_file():
 candidates=list(ROOT.glob('g5-lr-length-*/LR_LENGTH_PACKAGE.json'))
 if len(candidates)!=1:raise ValueError('Select the saved Run 3 folder containing LR_LENGTH_PACKAGE.json')
 ROOT=candidates[0].parent
sys.path.insert(0,str(ROOT/'teams/05-architecture/harness'))
from week2.growth_optimizer import tree_sha256
from week2.growth_reference import tensor_sha256
from train_week2 import model_hash
checks=[];records=[]
def check(label,condition):
 checks.append(dict(check=label,pass_check=bool(condition)))
 if not condition:raise AssertionError(label)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
torch.set_num_threads(1)
for seed in [1234,1235]:
 p=ROOT/f'lr-length/{seed}/initializer.pt';state=torch.load(p,map_location='cpu',weights_only=False);d=json.loads((ROOT/f'lr-length/{seed}/warm_0pct/prepared/A.json').read_text())
 check(f'{seed}:initializer_schema',state['schema']=='g5-puzzle-initializer/1'and state['step']==0)
 check(f'{seed}:cold_optimizer',all(not opt['state']for opt in state['optimizer'].values()))
 check(f'{seed}:initial_stream',tree_sha256(state['stream'])==d['budget']['initial_sampler_sha256'])
 layout=state['optimizer_layout'];params=[n for groups in layout.values()for group in groups for n in group]
 check(f'{seed}:count',sum(state['model'][n].numel()for n in params)==92462881)
 for kind,groups in layout.items():
  for group in groups:
   for name in group:check(f'{seed}:shape:{name}',(kind=='muon'and state['model'][name].ndim==2)or(kind=='adamw'and state['model'][name].ndim in [0,1]))
 for entry in d['lineage']['expert_receipt']['entries']:check(f'{seed}:inherited_tensor:{entry["target_key"]}',tensor_sha256(state['model'][entry['target_key']])==entry['target_sha256'])
 records.append(dict(seed=seed,kind='initializer',sha256=sha(p),optimizer_state='all_groups_empty',parameter_count=92462881))
 del state;gc.collect()
for run in audit['runs']:
 folder=ROOT/run['folder'];state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False);manifest=json.loads((folder/'manifest.json').read_text());desc=json.loads((ROOT/run['desc']).read_text());tag=f'{run["seed"]}:{run["label"]}'
 check(tag+':step',state['step']==676)
 check(tag+':identity',state['identity_sha256']==manifest['identity_sha256'])
 check(tag+':model_hash',model_hash(SimpleNamespace(state_dict=lambda:state['model']))==run['final_model_sha256'])
 check(tag+':sampler',tree_sha256(state['stream'])==run['budget']['final_sampler_sha256'])
 check(tag+':lineage',state['growth_native']['lineage']['lr_warmup_frac']==desc['lineage']['lr_warmup_frac']and'RESET_ALL_GROUPS_FOR_ALL_SIX_RUNS'in state['growth_native']['lineage']['optimizer_state_policy'])
 check(tag+':window',state['route_window']==desc['lineage']['route_window'])
 for name,value in state['model'].items():check(tag+':finite_model:'+name,bool(torch.isfinite(value).all()))
 for kind,part in state['optimizer'].items():
  for pid,slots in part['state'].items():
   for key,value in slots.items():
    if isinstance(value,torch.Tensor):check(tag+':finite_optimizer:'+kind+':'+str(pid)+':'+key,bool(torch.isfinite(value).all()))
 records.append(dict(seed=run['seed'],label=run['label'],kind='final_native',file_sha256=sha(folder/'checkpoint.pt'),model_sha256=run['final_model_sha256'],step=state['step']))
 del state;gc.collect()
report=dict(status='PASS',runtime=str(torch.__version__),scope='CPU tensor/hash/state verification; no new training/evaluation/resume execution',checks=len(checks),initializers=2,final_native_checkpoints=6,records=records)
(OUT/'checkpoint-verification.json').write_text(json.dumps(report,indent=2),encoding='utf8');(OUT/'checkpoint-checks.json').write_text(json.dumps(checks),encoding='utf8');print(json.dumps({k:v for k,v in report.items()if k!='records'}))
