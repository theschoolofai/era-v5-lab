from pathlib import Path
import csv,json,statistics,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description="Rebuild Run 3 figures from committed audited tables; never trains")
parser.add_argument('--evidence',type=Path,default=HERE/'evidence/lr-length-v1');parser.add_argument('--out',type=Path,default=HERE/'figures/run3')
args=parser.parse_args();O=args.evidence;F=args.out;F.mkdir(parents=True,exist_ok=True)
a=json.loads((O/'audit.json').read_text());e=a['endpoints'];curves=list(csv.DictReader((O/'evaluations.csv').open()));train=list(csv.DictReader((O/'training.csv').open()))
labels=['warm_0pct','warm_1pct','warm_5pct'];colors={'warm_0pct':'#3b6ea5','warm_1pct':'#d17b26','warm_5pct':'#2f8b70'};names={'warm_0pct':'0%','warm_1pct':'1%','warm_5pct':'5%'}
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'svg.hashsalt':'g5-run3-lr-v1'})
fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
for ax,seed in zip(axes,[1234,1235]):
 for label in labels:
  rows=[r for r in curves if int(r['seed'])==seed and r['label']==label]
  ax.plot([float(r['targets'])/1e6 for r in rows],[float(r['bpb'])for r in rows],marker='o',label=names[label],color=colors[label])
 ax.set(title=f'Seed {seed}',xlabel='Scored targets (millions)');ax.grid(alpha=.2)
axes[0].set_ylabel('Held-out bits per byte (lower is better)');axes[1].legend(title='Warm-up');fig.suptitle('Run 3: matched Arm A expert growth, all optimizer groups reset');fig.tight_layout()
for ext in ['png','svg']:fig.savefig(F/f'recovery.{ext}',dpi=170,bbox_inches='tight',metadata={'Date':None}if ext=='svg'else{})
plt.close(fig)
fig=plt.figure(figsize=(10,6.5));gs=fig.add_gridspec(2,2);axes=[fig.add_subplot(gs[0,i])for i in range(2)];lr=fig.add_subplot(gs[1,:])
for ax,seed in zip(axes,[1234,1235]):
 for label in labels:
  rows=[r for r in train if int(r['seed'])==seed and r['label']==label and int(r['step'])<=100]
  ax.plot([int(r['step'])for r in rows],[float(r['gradient_norm'])for r in rows],lw=1,alpha=.85,color=colors[label],label=names[label])
 ax.axhline(1,color='gray',ls=':',label='Clip threshold 1.0');ax.set(title=f'Seed {seed}: pre-clipping gradient norm',xlabel='Update',ylabel='Global norm');ax.set_ylim(.7,35);ax.grid(alpha=.2)
for label in labels:
 rows=[r for r in train if int(r['seed'])==1234 and r['label']==label and int(r['step'])<=100]
 lr.plot([int(r['step'])for r in rows],[float(r['muon_lr'])for r in rows],color=colors[label],label=names[label])
lr.axvline(68,color='gray',ls=':',label='Routing window ends');lr.set(title='Muon LR: identical schedule across seeds; AdamW uses the same multiplier',xlabel='Update',ylabel='Muon learning rate');lr.legend(ncol=4);lr.grid(alpha=.2)
fig.suptitle('Run 3: different warm-up lengths, clipping active at all 676 updates');fig.tight_layout()
for ext in ['png','svg']:fig.savefig(F/f'stability.{ext}',dpi=170,bbox_inches='tight',metadata={'Date':None}if ext=='svg'else{})
plt.close(fig)

routing=list(csv.DictReader((O/'routing.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex='col')
for col,seed in enumerate([1234,1235]):
 for label in labels:
  rows=[r for r in routing if int(r['seed'])==seed and r['label']==label]
  x=[float(r['targets'])/1e6 for r in rows]
  axes[0,col].plot(x,[float(r['max_over_even'])for r in rows],label=names[label],color=colors[label],alpha=.8)
  axes[1,col].plot(x,[100*float(r['sibling_rate'])for r in rows],color=colors[label],alpha=.8)
 axes[0,col].set(title=f'Seed {seed}',ylabel='Worst-layer max / even share',ylim=(0,8.5));axes[0,col].axhline(5,color='gray',ls=':')
 axes[1,col].set(xlabel='Scored targets (millions)',ylabel='Sibling co-selection (%)',ylim=(0,100))
 for row in [0,1]:axes[row,col].axvspan(0,.275,color='gray',alpha=.12);axes[row,col].grid(alpha=.2)
axes[0,1].legend(title='Warm-up');fig.suptitle('Run 3: routing remains concentrated after the common protection window');fig.tight_layout()
for ext in ['png','svg']:fig.savefig(F/f'routing.{ext}',dpi=170,bbox_inches='tight',metadata={'Date':None}if ext=='svg'else{})
plt.close(fig)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(F/'provenance.json').write_text(json.dumps(dict(inputs={p.name:sha(p)for p in [O/'audit.json',O/'endpoints.csv',O/'evaluations.csv',O/'training.csv',O/'routing.csv']},figures={p.name:sha(p)for p in sorted(F.glob('*'))if p.suffix in ['.png','.svg']},script_sha256=sha(Path(__file__))),indent=2),encoding='utf8')
print('Rebuilt three Run 3 PNG/SVG figures and provenance; no training or checkpoint loading.')
