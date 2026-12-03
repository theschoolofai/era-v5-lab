"""Linux-only, real packed-shard prefix/resume qualification; no model training."""
import argparse,copy,json,sys
from pathlib import Path
import torch
from week2.team7_checkpoints import CheckpointProgress
from week2.growth_mixture_budget import plan_mixture_budget,mixture_stream
from week2.growth_optimizer import tree_sha256

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if sys.platform=='win32':p.error('Run on Linux/Kaggle; G6 mixture locks/cache are not supported on Windows')
 cfg=json.loads(a.config.read_text());stage=cfg['stages'][0];make=lambda:mixture_stream(a.config,stage['rows'],stage['seq_len'])
 first=make();budget,initial=plan_mixture_budget(first,32768,8192,eos_id=cfg['shards']['eos_id'])
 progress=CheckpointProgress(first,'packed-probe','packed-probe');progress.history=dict(route_window=[0,6],growth_native={'scope':'metadata round-trip only'},lr_step=3)
 for _ in range(3):
  x,y,b,docs,pos=first.next('cpu')
  assert [t.dtype for t in [x,y,b,docs,pos]]==[torch.int64]*3+[torch.int32]*2
  assert bool((b[y==cfg['shards']['eos_id']]==0).all()) and bool((docs[y==-100]==0).all())
  for row in range(len(x)):
   for piece in docs[row].unique().tolist():
    if piece:
     at=docs[row]==piece;assert torch.equal(pos[row][at],torch.arange(int(at.sum()),dtype=torch.int32))
 saved=json.loads(json.dumps(progress.state_dict()));next_id=progress.next_batch_id();expected=[first.next('cpu') for _ in range(3)]
 other=make();restored=CheckpointProgress(other,'packed-probe','packed-probe');restored.load_state_dict(saved)
 assert restored.next_batch_id()==next_id and restored.history==progress.history
 for wanted in expected:assert all(torch.equal(u,v) for u,v in zip(wanted,other.next('cpu')))
 position=other.state_dict()['position'];other.add_skip(2)
 assert position in other.state_dict()['skip'] and position+1 in other.state_dict()['skip']
 other.next('cpu');assert other.state_dict()['position']==position+3
 report=dict(status='PASS',scope='Real G6 loader on exported frozen pool, packed fields and checkpoint-adapter state/history roundtrip; not model/GPU/SIGKILL qualification',budget=budget,manifest=initial['manifest'],config_sha256=initial['config_sha256'],dtype='fp32 required for upcoming free GPU model runs',fp16_fallback=False)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2),encoding='utf8');print(str(a.out))
if __name__=='__main__':main()
