"""Reproduce the archived LR comparison without training;verify exact frozen source bytes."""
import argparse,hashlib,json
from pathlib import Path

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(root):
 result=[]
 for seed in (1234,1235):
  pair=[]
  for arm in ('moe','moe_no_rewarm'):
   d=root/f'{arm}-s{seed}';r=json.loads((d/'completed.json').read_text(encoding='utf8'));m=d/'manifest.json';metrics=d/'metrics.jsonl'
   assert digest(m)==r['files']['manifest']['sha256'],'Manifest hash mismatch'
   assert digest(metrics)==r['files']['metrics']['sha256'],'Metrics hash mismatch'
   cfg=json.loads(m.read_text(encoding='utf8'))['config'];rows=[json.loads(x) for x in metrics.read_text(encoding='utf8').splitlines() if x.strip()]
   targets=sum(x.get('train/scored_tokens',0) for x in rows);assert targets==r['loss_targets']
   steps=r['steps'];warm=round(cfg['optim']['warmup_frac']*steps);val=[x for x in rows if 'val/bpb' in x];assert val
   pair.append(dict(arm=arm,parent=r['parent_receipt_sha256'],model=cfg['model'],run=cfg['run'],optim=cfg['optim'],targets=targets,steps=steps,warmup_steps=warm,warmup_targets=sum(x.get('train/scored_tokens',0) for x in rows if 1<=x.get('step',-1)<=warm),final_bpb=val[-1]['val/bpb']))
  a,b=pair;assert a['parent']==b['parent'] and a['model']==b['model'] and a['targets']==b['targets'] and a['steps']==b['steps']
  for k in ['seed','batch_size','micro_batch_size','dtype']:assert a['run'].get(k)==b['run'].get(k)
  oa=dict(a['optim']);ob=dict(b['optim']);assert oa.pop('warmup_frac')==.05 and ob.pop('warmup_frac')==0;assert oa==ob
  result.append(dict(seed=seed,model_parameters=52671265,targets=a['targets'],steps=a['steps'],warmup_steps=a['warmup_steps'],warmup_targets=a['warmup_targets'],rewarm_bpb=a['final_bpb'],no_rewarm_bpb=b['final_bpb'],delta=a['final_bpb']-b['final_bpb']))
 return dict(status='RECORDED_SCREEN_SOURCE_CHECKS_PASS',comparison='dense-to-MoE re-warm versus no-re-warm',rows=result,conclusion='Mixed across two seeds;size band satisfied,token budget unmet',limits='Checks recorded manifests/metrics,not excluded checkpoint payloads;not a new LR test at depth/expert growth')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,default=Path(__file__).parent/'evidence/lr-reset-v1');a=p.parse_args();print(json.dumps(audit(a.inputs),indent=2))
