"""Rebuild Run 2 study figures/tables from the immutable returned evidence ZIP.

No model loading or training. Pass --run2-zip and optionally --out; the default
output is this script's study directory in the repository.
"""
import argparse,csv,hashlib,json,statistics,zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXPECTED='9756c5adeddef1e1ddadfa6788622bf06b85f163ad2bf0b593222094529164c9'
COLORS=dict(A='#2365a0',B='#ce8624',C='#218257',D='#ad4686')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--run2-zip',type=Path,required=True);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);a=p.parse_args()
 if sha(a.run2_zip)!=EXPECTED:raise ValueError('Run 2 archive identity differs')
 data=a.out/'evidence/run2-study';figdir=a.out/'figures/run2';data.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
 endpoints=[];evaluations=[];routing=[];families=[];source_hashes={}
 with zipfile.ZipFile(a.run2_zip)as z:
  for seed in [1234,1235]:
   n=f'overnight/{seed}/summary.json';source_hashes[n]=hashlib.sha256(z.read(n)).hexdigest();root=json.loads(z.read(n))
   if root['status']!='PASS'or len(root['runs'])!=10:raise ValueError('Incomplete Run 2 graph')
   for r in root['runs']:
    common=dict(seed=seed,stage=r['stage'],arm=r['arm'])
    if r['stage'].startswith('experts'):
     name=f"overnight/{seed}/{r['stage']}/prepared/{r['arm']}.json"
     descriptor=json.loads(z.read(name))
     if descriptor['lineage']['route_window']!=[0,68]:raise ValueError('Update the figure window from actual descriptor')
    ev=[v for v in r['rows']if'val/bpb'in v]
    if any(v['val/utf8_bytes']!=3775551 or v['val/scored_tokens']!=549042 for v in ev):raise ValueError('Held-out denominator differs')
    endpoints.append(dict(**common,parameters=r['parameters'],targets=r['targets'],initial_bpb=ev[0]['val/bpb'],final_bpb=ev[-1]['val/bpb'],step_targets_s=r['step_targets_per_second'],wall_seconds=r['wall_seconds'],peak_gib=r['peak_allocated_gib']))
    for v in ev:evaluations.append(dict(**common,step=v['step'],targets=v.get('train/stage_scored_tokens',0),bpb=v['val/bpb']))
    for v in r['rows']:
     if'expert_load'not in v:continue
     ratios=[max(c)/(sum(c)/len(c))for c in v['expert_load']if sum(c)>0]
     routing.append(dict(**common,step=v['step'],protected=v.get('route_sampling_active',False),maximum_over_even=max(ratios),zero_expert_layer_slots=sum(sum(t==0 for t in c)for c in v['expert_load'])))
     f=v.get('growth/family_participation',[])
     if f and r['stage'].startswith('experts'):
      families.append(dict(**common,step=v['step'],protected=v.get('route_sampling_active',False),sibling_fraction=sum(t['sibling_tokens']for t in f)/sum(t['tokens']for t in f),minimum_families_covered=min(t['covered_families']for t in f)))
 outputs=[]
 for name,rows in [('endpoints',endpoints),('evaluations',evaluations),('routing',routing),('families',families)]:
  f=data/(name+'.csv')
  with f.open('w',newline='',encoding='utf8')as stream:
   w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  outputs.append(f)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'g5-run2-growth-study'})
 def save(fig,name):
  fig.tight_layout()
  for ext in ['png','svg']:
   dest=figdir/(name+'.'+ext);fig.savefig(dest,dpi=180,bbox_inches='tight',metadata={'Date':None}if ext=='svg'else{})
   outputs.append(dest)
  plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
 for ax,seed in zip(axs,[1234,1235]):
  for arm in'ABCD':
   rows=[v for v in evaluations if v['seed']==seed and v['stage'].startswith('experts')and v['arm']==arm]
   ax.plot([r['targets']/1e6 for r in rows],[r['bpb']for r in rows],'-o',color=COLORS[arm],label=arm,ms=4)
  ax.set(title=f'Seed {seed}',xlabel='Incremental scored targets (millions)');ax.grid(alpha=.2)
 axs[0].set_ylabel('Full-held-out BPB (lower is better)');axs[1].legend(title='Final policy')
 fig.suptitle('Run 2: expert-growth recovery at matched exposure',y=1.04);save(fig,'recovery')
 fig,axs=plt.subplots(2,2,figsize=(11,7.2),sharex=True)
 for i,seed in enumerate([1234,1235]):
  for j,branch in enumerate(['fixed','informed']):
   ax=axs[i,j]
   for kind,color in [('terminal','#2365a0'),('interior','#ce8624')]:
    rows=[v for v in evaluations if v['seed']==seed and v['stage']==f'depth-{kind}-{branch}']
    ax.plot([r['targets']/1e6 for r in rows],[r['bpb']for r in rows],'-o',color=color,label=kind,ms=3)
   ax.set(title=f'{seed}: {branch} shared',xlabel='Incremental targets (millions)',ylabel='Held-out BPB');ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('Run 2: depth mappings have mixed endpoint outcomes',y=1.02);save(fig,'depth')
 fig,axs=plt.subplots(2,2,figsize=(11,6.8),sharex=True,sharey='row')
 for column,seed in enumerate([1234,1235]):
  ax=axs[0,column]
  for arm in'ABCD':
   rows=[v for v in routing if v['seed']==seed and v['stage'].startswith('experts')and v['arm']==arm]
   ax.plot([r['step']for r in rows],[r['maximum_over_even']for r in rows],color=COLORS[arm],label=arm)
   axs[1,column].plot([r['step']for r in rows],[r['zero_expert_layer_slots']for r in rows],color=COLORS[arm])
  ax.axvspan(0,68,color='#dddddd',alpha=.45);ax.axvline(68,color='#444444',ls=':',label='Window ends')
  ax.axhline(5,color='#b32b32',ls='--',label='Brief failure example');ax.set(title=f'Seed {seed}',ylim=(0,8.7));ax.grid(alpha=.2)
  bottom=axs[1,column];bottom.axvspan(0,68,color='#dddddd',alpha=.45);bottom.axvline(68,color='#444444',ls=':');bottom.set(xlabel='Update',ylim=(0,160));bottom.grid(alpha=.2)
 axs[0,0].set_ylabel('Worst layer: max / even share');axs[1,0].set_ylabel('Zero-load expert-layer slots (of 160)');axs[0,1].legend(fontsize=8)
 fig.suptitle('Run 2: temporary protection does not prevent later concentration',y=1.04);save(fig,'routing')
 fig,axs=plt.subplots(1,2,figsize=(11,4.3),sharey=True)
 for ax,seed in zip(axs,[1234,1235]):
  for arm in'ABCD':
   rows=[v for v in families if v['seed']==seed and v['arm']==arm]
   ax.plot([r['step']for r in rows],[100*r['sibling_fraction']for r in rows],'-o',ms=2,color=COLORS[arm],label=arm)
  ax.axvspan(0,68,color='#dddddd',alpha=.45);ax.axvline(68,color='#444444',ls=':',label='Window ends');ax.set(title=f'Seed {seed}',xlabel='Update',ylim=(-2,100));ax.grid(alpha=.2)
 axs[0].set_ylabel('Sibling co-selection (%)');axs[1].legend(fontsize=8)
 fig.suptitle('Run 2: family constraint is local to its protected window',y=1.04);save(fig,'families')
 provenance=dict(schema='g5-growth-study-figures/1',source_zip_sha256=EXPECTED,source_members=source_hashes,script_sha256=sha(Path(__file__)),matplotlib=matplotlib.__version__,continuations=len(endpoints),aggregate_targets=sum(r['targets']for r in endpoints),scope='Descriptive two-seed short screens; no confidence intervals; routing sampled every 25 updates',outputs={str(f.relative_to(a.out)):sha(f)for f in outputs})
 (data/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
 print('Rebuilt four figures and four tables:',len(endpoints),'continuations; aggregate',provenance['aggregate_targets'])
if __name__=='__main__':main()
