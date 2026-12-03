"""Rebuild screening figures/tables from committed evidence; no training."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence/kaggle-screen-v1/results'
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=ROOT/'figures');args=parser.parse_args()
OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=True)
audit=json.loads((E/'audit.json').read_text(encoding='utf8'))
recovery=json.loads((ROOT/'evidence/trained-state-recovery/verification.json').read_text(encoding='utf8'))
rows={(r['stage'],r['seed']):r for r in audit['rows']}
assert len(rows)==24 and not audit['issues']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white',
    'savefig.facecolor':'white','svg.hashsalt':'g5-dt3-screen-v1'})
colors={1234:'#2267a5',1235:'#c46026'}
inputs={E/'audit.json',ROOT/'evidence/trained-state-recovery/verification.json'}
outputs=[]

def save(fig,name):
    for ext in ('png','svg'):
        p=OUT/(name+'.'+ext)
        fig.savefig(p,dpi=180,bbox_inches='tight',metadata={'Date':None} if ext=='svg' else {})
        if ext=='svg':
            p.write_text('\n'.join(line.rstrip() for line in p.read_text(encoding='utf8').splitlines())+'\n',encoding='utf8')
        outputs.append(p)
    plt.close(fig)

pairs=[('moe_copy','dense_control','Copy upcycle - dense continuation'),
       ('moe','moe_copy','Perturbed upcycle - copy upcycle'),
       ('moe','moe_no_rewarm','Re-warm - no re-warm'),
       ('depth_stack','moe_control','Stack depth - MoE continuation'),
       ('depth_terminal','depth_interior','Terminal depth - interior depth'),
       ('experts','experts_clone','Perturbed experts - clone-only experts'),
       ('experts','depth_control','Expanded experts - depth continuation')]
fig,ax=plt.subplots(figsize=(11,5.8))
for seed,offset in ((1234,-.13),(1235,.13)):
    values=[]
    for a,b,_ in pairs:
        x,y=rows[a,seed],rows[b,seed]
        assert x['targets']==y['targets']
        delta=x['final_bpb']-y['final_bpb']
        recorded=next(p for p in audit['pairs'] if p['seed']==seed and p['arm']==a and p['reference']==b)
        assert abs(delta-recorded['bpb_delta'])<1e-12 and recorded['matched_parent_order_exposure']
        values.append(delta)
    ax.scatter(values,np.arange(len(pairs))+offset,label=f'Seed {seed}',color=colors[seed],s=55,zorder=3)
ax.axvline(0,color='#555555',lw=1)
ax.set_yticks(range(len(pairs)),[p[2] for p in pairs]);ax.invert_yaxis()
ax.set_xlabel('Final held-out BPB difference (arm minus reference; lower is better)')
ax.set_title('Two-seed growth screening: held-out BPB differences',loc='left',pad=17)
ax.grid(axis='x',alpha=.18);ax.legend(loc='lower left',frameon=False)
fig.text(.015,.01,'FP32; ~200k loss targets per continuation; common held-out 3,775,551 bytes. No confidence intervals or full-budget claims.',fontsize=9,color='#555')
fig.tight_layout(rect=(0,.045,1,1));save(fig,'bpb-comparisons')

stages=['dense','moe','depth_terminal','experts'];labels=['Dense\n52.63M','MoE\n52.67M','Depth\n73.15M','Experts\n115.69M*']
fig,axes=plt.subplots(1,2,figsize=(10.5,4.8))
for seed,offset in ((1234,-.18),(1235,.18)):
    axes[0].bar(np.arange(4)+offset,[rows[s,seed]['useful_tokens_per_second'] for s in stages],.34,color=colors[seed],label=f'Seed {seed}')
    axes[1].bar(np.arange(4)+offset,[rows[s,seed]['peak_allocated_gib'] for s in stages],.34,color=colors[seed])
for ax in axes:
    ax.set_xticks(range(4),labels);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].set_ylabel('Useful loss targets / second');axes[0].set_title('Training-step throughput',loc='left');axes[0].legend(frameon=False)
axes[1].set_ylabel('Peak allocated GPU memory (GiB)');axes[1].set_title('Measured memory',loc='left')
fig.suptitle('Measured cost along the screened growth path',x=.07,ha='left',fontweight='bold')
fig.text(.015,.01,'* Expanded screen exceeds the 100M ceiling. Dense source uses ~1M targets; other stages ~200k.\nStep throughput excludes setup, evaluation and checkpoint/idle time; memory is allocated, not total reserved.',fontsize=9,color='#555')
fig.tight_layout(rect=(0,.10,1,.95));save(fig,'growth-cost')

fig,axes=plt.subplots(1,2,figsize=(10.5,5.3),sharey=True)
for ax,seed in zip(axes,(1234,1235)):
    p=E/f'experts-s{seed}-routing.json';inputs.add(p);r=json.loads(p.read_text())
    steps=sorted({x['step'] for x in r});layers=sorted({x['layer'] for x in r})
    matrix=np.full((len(layers),len(steps)),np.nan)
    for x in r:matrix[layers.index(x['layer']),steps.index(x['step'])]=x['max_over_even']
    image=ax.imshow(matrix,aspect='auto',vmin=0,vmax=8,cmap='RdYlBu_r',interpolation='nearest')
    ax.set_xticks(range(len(steps)),steps);ax.set_yticks(range(len(layers)),layers)
    ax.set_xlabel('Completed optimizer update (sampled)');ax.set_title(f'Expanded experts: seed {seed}',loc='left')
axes[0].set_ylabel('Layer (zero-based)')
fig.subplots_adjust(left=.07,right=.85,bottom=.20,top=.84,wspace=.14)
cb=fig.colorbar(image,cax=fig.add_axes([.88,.23,.023,.58]));cb.set_label('Busiest expert / even share');cb.ax.axhline(5,color='black',lw=2)
fig.suptitle('Negative result: post-expansion routing breaches the 5x criterion',x=.07,ha='left',fontweight='bold')
fig.text(.015,.035,'Black colorbar line: 5x criterion. Observed peak: 8x on both seeds; up to 14 zero-token experts in a sampled layer.\nThese are sampled loads, not proof of permanently dead experts. Parent-family collisions were not logged.',fontsize=9,color='#555')
save(fig,'expanded-router-load')

lines=['# DT3 results: figures and evidence tables','','These are preliminary two-seed FP32 screening results and bounded recovery tests.','They do not satisfy the required 100M to 500M targets per growth step. The expanded','screen has 115.69M parameters, above the 100M ceiling. Keep the original run intact.','','## Held-out comparisons','','![Two-seed BPB differences](figures/bpb-comparisons.png)','','Negative delta favors the first arm. Each comparison matches parent, data order','and exposure within a seed. Architecture changes can change active compute.','No seed averaging or statistical significance is claimed.','','| Arm minus reference | Seed 1234 BPB delta | Seed 1235 BPB delta |','|---|---:|---:|']
for a,b,label in pairs:lines.append(f"| {label} | {rows[a,1234]['final_bpb']-rows[b,1234]['final_bpb']:+.6f} | {rows[a,1235]['final_bpb']-rows[b,1235]['final_bpb']:+.6f} |")
lines+=['','Terminal-preserving depth beats interior-ending depth on both seeds. Re-warm and','expert perturbation are mixed. Expansion improves BPB against its continuation','control on both seeds, with greater cost and failed router balance. These are','screening findings, not selected production settings.','','## Speed, memory and optimizer cost','','![Growth throughput and allocated memory](figures/growth-cost.png)','','| Stage | Seed | Parameters | Targets | Final BPB | Useful targets/s | Peak GiB | Optimizer % of step |','|---|---:|---:|---:|---:|---:|---:|---:|']
for stage in stages:
    for seed in (1234,1235):
        x=rows[stage,seed];lines.append(f"| {stage} | {seed} | {x['parameters']:,} | {x['targets']:,} | {x['final_bpb']:.6f} | {x['useful_tokens_per_second']:.1f} | {x['peak_allocated_gib']:.2f} | {x['optimizer_percent']:.1f} |")
lines+=['','Throughput is total unique-step targets divided by summed step time. Evaluation,','startup, writes and idle time are excluded. It is not end-to-end throughput.','Memory is peak allocated memory; it is not a production fit estimate.','','## Router balance: failed screen','','![Per-layer expert load ratio](figures/expanded-router-load.png)','','The heatmaps show every logged layer/update for the perturbed expanded-expert','arms. The colorbar marks the brief\'s 5x line. Both seeds reach 8x, with up to','14 zero-token experts in a sampled layer. Do not describe this as balanced','growth. Per-expert marginal loads cannot reconstruct parent-family co-selection.','','## Recovery from trained endpoints','','| Stage | Seed | Imported nonzero Muon buffers | Kill exit | Resumed final update | Recorded state hashes |','|---|---:|---:|---:|---:|---|']
for x in recovery['comparisons']:lines.append(f"| {x['stage']} | {x['seed']} | {x['nonempty_momentum']} | {x['kill_returncode']} | {x['step']} | Equal |")
lines+=['','All eight new six-update engineering continuations pass. Kill occurs after','backward at update three; restore uses committed update two. Recorded model,','optimizer, RNG, stream, next batch, trace and identity hashes match the','uninterrupted continuation. Final payloads were deleted after comparison, so','the returned text audit checks recorded hashes, not independently reloaded','final tensors. This does not replay the original training trajectory or certify','the full native trainer, G7 DCP, interrupted conversion or distributed recovery.','','## Reproduce and inspect','','```powershell','python teams/05-architecture/lab5/growth/plot_growth_results.py','```','','PNG and SVG files are generated from committed evidence; `figures/provenance.json`','records source and output hashes. Plotting requires Matplotlib and NumPy only.','No training is performed.','','- [Full screening audit and all 24 stage/seed results](evidence/kaggle-screen-v1/results/REPORT.md)','- [Trained-state recovery results and limitations](RECOVERY_EVIDENCE.md#trained-recovery-results)','- [Checkpoint/GPU qualification](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/GPU_RUNTIME_QUALIFICATION.md)','- [Remaining follow-up, budget and recovery obligations](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/FOLLOWUP_AND_RECOVERY.md)','']
(OUT/'RUN1_REGENERATED.md').write_text('\n'.join(lines),encoding='utf8')
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/'provenance.json').write_text(json.dumps(dict(script_sha256=digest(Path(__file__)),inputs={(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)):digest(p) for p in sorted(inputs)},outputs={(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)):digest(p) for p in outputs},matplotlib=matplotlib.__version__,numpy=np.__version__),indent=2)+'\n',encoding='utf8')
print('Generated three figures (PNG/SVG), evidence tables and provenance; all paired deltas verified.')
