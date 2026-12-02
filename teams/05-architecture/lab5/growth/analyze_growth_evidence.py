"""Audit a four-stage evidence ZIP; export tables/plots without training or choosing policies."""
import argparse,csv,json,zipfile,hashlib,collections,math
from pathlib import Path

def csvout(path,rows):
 if not rows:return
 columns=list(dict.fromkeys(k for r in rows for k in r))
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
def read_evidence(path):
 with zipfile.ZipFile(path) as z:
  names=z.namelist();prefix='overnight' if any(n.startswith('overnight/') for n in names) else 'qualification'
  pins={n:json.loads(z.read(n)) for n in names if n.startswith(prefix+'/') and (('/prepared/' in n and n.endswith(tuple('/'+a+'.json' for a in 'ABCD'))) or n.endswith('/manifest.json'))}
  summaries=[]
  for seed in (1234,1235):
   name=f'{prefix}/{seed}/summary.json'
   if name in names:summaries.append(json.loads(z.read(name)))
  if len(summaries)==2:return prefix,summaries,any(q.get('status')!='PASS' or len(q.get('runs',[]))!=10 for q in summaries),pins
  # Interrupted runs may have per-arm receipts even when no complete graph summary exists.
  byseed=collections.defaultdict(list)
  for name in names:
   if name.startswith(prefix+'/') and name.endswith('-result.json'):
    r=json.loads(z.read(name))
    if all(k in r for k in ['stage','arm','seed','rows']):byseed[r['seed']].append(r)
  return prefix,[dict(seed=s,runs=rs,status='PARTIAL') for s,rs in byseed.items()],True,pins

def analyze(path,out,make_plots=True):
 out.mkdir(parents=True,exist_ok=False);scope,summaries,partial,pins=read_evidence(path)
 runs=[];curves=[];routing=[];families=[];lookup={};issues=[]
 for summary in summaries:
  seed=summary['seed'];entries=summary['runs']
  if summary.get('status')!='PASS':issues.append(f'Seed{seed}:summary not PASS')
  if len(entries)!=10:issues.append(f'Seed{seed}:only{len(entries)}of10continuations')
  for run in entries:
   key=(seed,run['stage'],run['arm'])
   if key in lookup:raise ValueError('Duplicate run receipt')
   manifest=pins.get(f'{scope}/{seed}/{run["stage"]}/runs/{run["arm"]}-s{seed}/attempts/0001/manifest.json',{})
   if not manifest or not manifest.get('heldout_sha256'):issues.append(f'Missing heldout identity:{key}')
   if manifest.get('artifacts',{}).get('tokenizer_sha256')!='e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b':issues.append(f'Tokenizer pin missing/different:{key}')
   if scope=='overnight' and (manifest.get('heldout_sha256')!='21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb' or manifest.get('heldout_sources_sha256')!='95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6'):issues.append(f'Official heldout pin missing/different:{key}')
   rows=run['rows'];train=[r for r in rows if 'train/scored_tokens' in r];val=[r for r in rows if 'val/bpb' in r]
   actual=sum(r['train/scored_tokens'] for r in train)
   if not 49000000<=run['parameters']<=100000000:issues.append(f'Model size outside49M-100M:{key}')
   if scope=='overnight':
    for v in val:
     if v.get('val/utf8_bytes')!=3775551:issues.append(f'Official heldout byte count missing/wrong:{key}');break
   if actual!=run['targets']:raise ValueError('Target accounting differs:'+str(key))
   timed=sum(r['perf/step_ms'] for r in train)/1000;optim=sum(r.get('perf/optimizer_ms',0) for r in train)/1000;fetch=sum(r.get('perf/batch_fetch_ms',0) for r in train)/1000
   record=dict(seed=seed,stage=run['stage'],arm=run['arm'],parameters=run['parameters'],targets=actual,updates=len(train),step_seconds=timed,step_targets_per_second=actual/timed if timed else None,optimizer_seconds=optim,optimizer_fraction=optim/timed if timed else None,batch_fetch_seconds=fetch,peak_allocated_gib=run['peak_allocated_gib'],initial_bpb=val[0]['val/bpb'] if val else None,final_bpb=val[-1]['val/bpb'] if val else None,evaluation_events=len(val),wall_seconds=run.get('wall_seconds'),idle_seconds=None,idle_note='Not separately instrumented;wall-minus-step includes evaluation/setup/checkpointing and is not GPU idle')
   runs.append(record);lookup[key]=(record,run)
   cumulative=0
   for r in rows:
    if 'train/scored_tokens' in r:cumulative+=r['train/scored_tokens']
    if 'val/bpb' in r:curves.append(dict(seed=seed,stage=run['stage'],arm=run['arm'],step=r['step'],stage_targets=cumulative,bpb=r['val/bpb']))
    for layer,counts in enumerate(r.get('expert_load') or []):
     if not counts:continue
     total=sum(counts);even=total/len(counts) if total else 0
     maximum=max(counts)/even if even else None
     routing.append(dict(seed=seed,stage=run['stage'],arm=run['arm'],step=r['step'],stage_targets=cumulative,layer=layer,protected=r.get('route_sampling_active'),experts=len(counts),zero_experts=sum(x==0 for x in counts),maximum_over_even=maximum,evenness_mean_over_max_percent=100/maximum if maximum else None,passes_under_5x=maximum<5 if maximum is not None else None,scope='Sampled observations;zero tokens at one observation do not establish persistent dead experts'))
    for f in r.get('growth/family_participation') or []:
     families.append(dict(seed=seed,stage=run['stage'],arm=run['arm'],step=r['step'],stage_targets=cumulative,layer=f['layer'],protected=r.get('route_sampling_active'),covered_families=f['covered_families'],sibling_token_fraction=f['sibling_tokens']/f['tokens'] if f['tokens'] else None))
 comparisons=[]
 for seed in (1234,1235):
  pairs=[('shared_selection_plain',('experts-fixed','A'),('experts-informed','B')),('shared_selection_family',('experts-fixed','C'),('experts-informed','D')),('family_protection_fixed',('experts-fixed','A'),('experts-fixed','C')),('family_protection_informed',('experts-informed','B'),('experts-informed','D'))]
  pairs += [('depth_'+b,('depth-terminal-'+b,a),('depth-interior-'+b,a)) for b,a in [('fixed','A'),('informed','B')]]
  for label,left,right in pairs:
   if (seed,*left) not in lookup or (seed,*right) not in lookup:continue
   l,lr=lookup[(seed,*left)];r,rr=lookup[(seed,*right)]
   matched=l['targets']==r['targets']
   lp=pins.get(f'{scope}/{seed}/{left[0]}/prepared/{left[1]}.json',{});rp=pins.get(f'{scope}/{seed}/{right[0]}/prepared/{right[1]}.json',{})
   parents_match=lp.get('lineage',{}).get('source_checkpoint_sha256')==rp.get('lineage',{}).get('source_checkpoint_sha256') if lp and rp else None
   prefix_match=lp.get('budget',{}).get('prefix_sha256')==rp.get('budget',{}).get('prefix_sha256') if lp and rp else None
   initializer_match=lp.get('initializer',{}).get('sha256')==rp.get('initializer',{}).get('sha256') if lp and rp else None
   def controls(stage,arm):
    m=pins.get(f'{scope}/{seed}/{stage}/runs/{arm}-s{seed}/attempts/0001/manifest.json',{})
    cfg=m.get('config',{});o=cfg.get('optim',{});r=cfg.get('run',{})
    if not cfg:return None
    return dict(optim={k:o.get(k) for k in ['name','lr','muon_lr','schedule','warmup_frac','decay_frac','final_lr_frac','weight_decay']},run={k:r.get(k) for k in ['seed','batch_size','micro_batch_size','dtype','grad_clip']},artifacts=m.get('artifacts'),bpb_policy=m.get('bpb_policy'),heldout_sha256=m.get('heldout_sha256'),heldout_sources_sha256=m.get('heldout_sources_sha256'))
   lc,rc=controls(*left),controls(*right);controls_match=lc==rc if lc is not None and rc is not None else None
   if controls_match is not True:issues.append(f'LR/batch/heldout controls missing/different:{seed}/{label}')
   if label.startswith('family_protection') and initializer_match is not True:issues.append(f'Family numeric initializer missing/different:{seed}/{label}')
   if prefix_match is not True:issues.append(f'Data-prefix match missing/failed:{seed}/{label}')
   if label.startswith('family_protection') and parents_match is not True:issues.append(f'Same-parent requirement missing/failed:{seed}/{label}')
   comparisons.append(dict(seed=seed,comparison=label,left='/'.join(left),right='/'.join(right),matched_targets=matched,data_prefix_match=prefix_match,source_parent_match=parents_match,numeric_initializer_match=initializer_match,common_controls_match=controls_match,left_targets=l['targets'],right_targets=r['targets'],right_minus_left_final_bpb=(r['final_bpb']-l['final_bpb']) if r['final_bpb'] is not None and l['final_bpb'] is not None else None,provenance_note='Family comparison requires same parent;shared-selection comparison intentionally has different trained parents. Data-prefix SHA compared from descriptors.'))
   if not matched:issues.append(f'Unmatched targets:{seed}/{label}')
 for name,data in [('run_metrics',runs),('recovery_curves',curves),('router_samples',routing),('family_samples',families),('paired_comparisons',comparisons)]:csvout(out/(name+'.csv'),data)
 report=dict(evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scope=scope,partial=partial,completed_receipts=len(runs),checks_pass=not issues and not partial,total_targets=sum(r['targets'] for r in runs),issues=issues,interpretation='Engineering qualification only;not comparative full-heldout evidence' if scope=='qualification' else 'Short screening evidence;not100M-token-per-step compliance',idle_time_measured=False,policy_recommendation=None,limits=['No statistical significance from two seeds','Sparse active parameters do not equal actual compute in the current all-expert dispatch','Sampled routing peaks can miss intermediate failures','No matched ungrown-parent control:cannot claim growth beats smaller-model continuation','Cross-branch channel comparisons measure the full inherited lineage effect','Native checkpoint payloads absent from small ZIP;recorded comparisons cannot independently rehash deleted tensors'])
 if scope=='qualification':report['full_heldout_D_timings']=[dict(seed=q['seed'],seconds=q.get('full_evaluation',{}).get('evaluation_seconds')) for q in summaries]
 if make_plots:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,axes=plt.subplots(1,2,figsize=(13,4.8))
  for seed in (1234,1235):
   for stage,arm in [('experts-fixed','A'),('experts-informed','B'),('experts-fixed','C'),('experts-informed','D')]:
    xs=[r for r in curves if r['seed']==seed and r['stage']==stage and r['arm']==arm]
    if xs:axes[0].plot([r['stage_targets']/1e6 for r in xs],[r['bpb'] for r in xs],marker='o',label=f'{arm},seed{seed}')
  axes[0].set(xlabel='Continuation targets (millions)',ylabel='Held-out BPB',title='Expert-growth recovery');axes[0].legend(fontsize=7)
  for seed in (1234,1235):
   for arm in 'ABCD':
    groups=collections.defaultdict(list)
    for r in routing:
     if r['seed']==seed and r['stage'].startswith('experts-') and r['arm']==arm and r['maximum_over_even'] is not None:groups[r['stage_targets']].append(r['maximum_over_even'])
    if groups:axes[1].plot([k/1e6 for k in sorted(groups)],[max(groups[k]) for k in sorted(groups)],marker='o',label=f'{arm},seed{seed}')
  axes[1].axhline(5,color='red',linestyle='--',label='5x failure line');axes[1].set(xlabel='Continuation targets (millions)',ylabel='Maximum observed load / even share',title='Worst sampled layer');axes[1].legend(fontsize=7)
  fig.suptitle('ENGINEERING QUALIFICATION ; 16-document debug curves' if scope=='qualification' else 'Four-stage short screening;full held-out curves');fig.tight_layout();fig.savefig(out/'screen-overview.png',dpi=170);fig.savefig(out/'screen-overview.svg');plt.close(fig)
 (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--no-plots',action='store_true');a=p.parse_args();analyze(a.evidence,a.out,not a.no_plots)
