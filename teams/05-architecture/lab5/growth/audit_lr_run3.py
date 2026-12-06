from pathlib import Path
import argparse,csv,hashlib,json,math,statistics,sys
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description="Audit the frozen six-run LR screen without training; requires saved outputs including initializers")
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--package',type=Path,default=HERE/'evidence/lr-length-v1/package.json')
args=parser.parse_args();ROOT=args.root.resolve()
if not (ROOT/'LR_LENGTH_PACKAGE.json').is_file():
 candidates=list(ROOT.glob('g5-lr-length-*/LR_LENGTH_PACKAGE.json'))
 if len(candidates)!=1:raise ValueError('Select the saved Run 3 folder containing LR_LENGTH_PACKAGE.json')
 ROOT=candidates[0].parent
OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=False)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
checks=[]
def check(name,value):
 checks.append(dict(check=name,pass_check=bool(value)))
 if not value:raise AssertionError(name)
expected=read(args.package)
check('frozen_code_revision',sha(ROOT/'OVERLAY_HASHES.json')==expected['revision'])
ledger=read(ROOT/'OVERLAY_HASHES.json')
for n,h in ledger.items():check('code:'+n,sha(ROOT/n)==h)
endpoints=[];curves=[];training=[];routing=[];runs=[]
for seed in [1234,1235]:
 b=ROOT/f'lr-length/{seed}';summary=read(b/'summary.json');check(f'{seed}:complete',summary['status']=='PASS'and len(summary['results'])==3)
 initsha=sha(b/'initializer.pt');budgets=[];prefixes=[];finalsamplers=[];manifest_controls=[];initial_bpb=[];row_exposure=[]
 for result in summary['results']:
  label=result['label'];warm=result['warmup_frac'];where=b/label;desc=read(where/'prepared/A.json');folder=where/f'runs/A-s{seed}/attempts/0001';manifest=read(folder/'manifest.json');s=read(folder/'summary.json')
  rows=[json.loads(x)for x in(folder/'metrics.jsonl').read_text(encoding='utf8').splitlines()if x.strip()];train=[r for r in rows if 'train/scored_tokens'in r];vals=[r for r in rows if 'val/bpb'in r];budget=result['budget'];steps=budget['steps'];warm_steps=round(warm*steps);decay=round(.1*steps)
  check(f'{seed}:{label}:same_initializer',result['initializer_sha256']==desc['initializer']['sha256']==initsha==sha(where/'prepared/initializer.pt'))
  check(f'{seed}:{label}:summary',not s['timed_out']and s['steps']==steps==676 and s['status']=='SMOKE')
  check(f'{seed}:{label}:rows_match_result',rows==result['rows'])
  check(f'{seed}:{label}:steps', [r['step']for r in train]==list(range(1,steps+1)))
  targets=sum(r['train/scored_tokens']for r in train);check(f'{seed}:{label}:targets',targets==budget['loss_targets'])
  cfg=manifest['config'];check(f'{seed}:{label}:rates',cfg['optim']['muon_lr']==.006 and cfg['optim']['lr']==.001 and cfg['optim']['warmup_frac']==warm and cfg['optim']['decay_frac']==.1 and cfg['optim']['final_lr_frac']==0)
  check(f'{seed}:{label}:geometry',manifest['parameters']==92462881 and cfg['model']['n_layer']==10 and cfg['model']['moe']['num_experts']==16 and cfg['model']['moe']['top_k']==2 and cfg['model']['moe']['num_shared']==1)
  check(f'{seed}:{label}:state_policy','RESET_ALL_GROUPS_FOR_ALL_SIX_RUNS'in desc['lineage']['optimizer_state_policy'])
  check(f'{seed}:{label}:routing_policy',not desc['lineage']['family_distinct']and desc['lineage']['route_sample_bias']and desc['lineage']['route_window']==[0,budget['protection_updates']])
  window=budget['protection_updates'];cumulative=0;warm_tokens=0;route=[]
  for row in train:
   step=row['step'];cumulative+=row['train/scored_tokens'];warm_tokens+=row['train/scored_tokens']if step<=warm_steps else 0
   scale=step/warm_steps if warm_steps and step<=warm_steps else (1-(step-(steps-decay))/decay if decay and step>steps-decay else 1.)
   check(f'{seed}:{label}:lr_step{step}',math.isclose(row['lr'],.001*scale,abs_tol=1e-12)and math.isclose(row['muon_lr'],.006*scale,abs_tol=1e-12))
   check(f'{seed}:{label}:window_step{step}',row['route_sampling_active']==(0<step<=window))
   check(f'{seed}:{label}:finite_step{step}',all(math.isfinite(row[k])for k in ['gradient_norm','loss_ntp','loss_total','perf/step_ms']))
   training.append(dict(seed=seed,label=label,step=step,targets=cumulative,loss_ntp=row['loss_ntp'],gradient_norm=row['gradient_norm'],clipped=row['gradient_clipping_applied'],muon_lr=row['muon_lr'],adamw_lr=row['lr'],route_sampling_active=row['route_sampling_active']))
   for li,loads in enumerate(row.get('expert_load',[])):
    mean=sum(loads)/len(loads);route.append(dict(step=step,layer=li,max_over_even=max(loads)/mean if mean else 0,zero=sum(v==0 for v in loads)))
  for rr in train:
   loads=rr.get('expert_load')
   if not loads:continue
   fam=rr.get('growth/family_participation',[]);denom=sum(v['tokens']for v in fam)
   routing.append(dict(seed=seed,label=label,step=rr['step'],targets=rr['train/stage_scored_tokens'],max_over_even=max(max(l)/(sum(l)/len(l))for l in loads if sum(l)),zero_expert_layer_slots=sum(sum(v==0 for v in l)for l in loads),sibling_tokens=sum(v['sibling_tokens']for v in fam),family_token_observations=denom,sibling_rate=sum(v['sibling_tokens']for v in fam)/denom if denom else None,covered_family_layer_slots=sum(v['covered_families']for v in fam)))
  for row in vals:
   check(f'{seed}:{label}:heldout{row["step"]}',row['val/utf8_bytes']==3775551 and row['val/scored_tokens']==549042 and math.isclose(row['val/bpb'],row['val/nll_nats']/3775551/math.log(2),abs_tol=1e-10))
   curves.append(dict(seed=seed,label=label,step=row['step'],targets=sum(r['train/scored_tokens']for r in train if r['step']<=row['step']),bpb=row['val/bpb']))
  check(f'{seed}:{label}:five_evals',[r['step']for r in vals]==[0,169,338,507,676])
  last_load=max(r['step']for r in route);last_zero=sum(r['zero']for r in route if r['step']==last_load)
  endpoint=dict(seed=seed,label=label,warmup_frac=warm,warmup_updates=warm_steps,warmup_targets=warm_tokens,steps=steps,targets=targets,initial_bpb=vals[0]['val/bpb'],final_bpb=vals[-1]['val/bpb'],max_gradient=max(r['gradient_norm']for r in train),first_gradient=train[0]['gradient_norm'],clipped_steps=sum(r['gradient_clipping_applied']for r in train),useful_targets_per_second=targets/(sum(r['perf/step_ms']for r in train)/1000),wall_seconds=result['wall_seconds'],peak_allocated_gib=max(r['perf/peak_gpu_alloc_gb']for r in train),optimizer_fraction=sum(r['perf/optimizer_ms']for r in train)/sum(r['perf/step_ms']for r in train),max_expert_over_even=max(r['max_over_even']for r in route),last_load_step=last_load,last_zero_expert_layer_slots=last_zero,route_window_updates=window)
  rd=[v for v in routing if v['seed']==seed and v['label']==label]
  endpoint.update(first_logged_five_x_breach=next(v['step']for v in rd if v['max_over_even']>5),last_sibling_rate=rd[-1]['sibling_rate'],last_covered_family_layer_slots=rd[-1]['covered_family_layer_slots'])
  endpoints.append(endpoint);runs.append(dict(seed=seed,label=label,folder=folder.relative_to(ROOT).as_posix(),initializer=(b/'initializer.pt').relative_to(ROOT).as_posix(),desc=(where/'prepared/A.json').relative_to(ROOT).as_posix(),budget=budget,final_model_sha256=s['final_model_sha256']))
  initial_bpb.append(vals[0]['val/bpb']);budgets.append({k:v for k,v in budget.items()if k!='preparation_seconds'});row_exposure.append([r['train/scored_tokens']for r in train])
  prefix={k:manifest.get(k)for k in ['artifacts','train_sha256','heldout_sha256','heldout_sources_sha256','heldout_checksum_sha256','sources','torch','device','smoke','bpb_policy']}
  prefix['model']=cfg['model'];prefix['run']=cfg['run'];prefix['optim']={k:v for k,v in cfg['optim'].items()if k!='warmup_frac'};manifest_controls.append(prefix)
 check(f'{seed}:identical_controls',all(v==manifest_controls[0]for v in manifest_controls))
 check(f'{seed}:identical_budget_prefix',all(v==budgets[0]for v in budgets))
 check(f'{seed}:identical_scored_counts',all(v==row_exposure[0]for v in row_exposure))
 check(f'{seed}:identical_initial_bpb',len(set(initial_bpb))==1)
means={label:statistics.mean(r['final_bpb']for r in endpoints if r['label']==label)for label in ['warm_0pct','warm_1pct','warm_5pct']}
audit=dict(status='PASS',scope='Six-run early LR screen after expert growth; all groups cold-reset; no target/protocol claim',source_root=ROOT.name,evidence_zip_sha256=sha(ROOT.parent/'g5-lr-length-evidence.zip'),code_revision=expected['revision'],checks=len(checks),failed=[v for v in checks if not v['pass_check']],actual_aggregate_targets=sum(r['targets']for r in endpoints),means=means,endpoints=endpoints,runs=runs,limits=['Only two seeds and 2.75M requested targets per run','Sparse held-out evaluations cannot resolve warm-up-time recovery','Clipping active every update','All runs fail sampled routing concentration check','No matched inherited-momentum comparison; optimizer policy is cold reset','Source/runtime are the frozen Kaggle package, not subsequently integrated main'])
(OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8');(OUT/'checks.json').write_text(json.dumps(checks),encoding='utf8')
for name,rows in [('endpoints.csv',endpoints),('evaluations.csv',curves),('training.csv',training),('routing.csv',routing)]:
 with(OUT/name).open('w',newline='',encoding='utf8')as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(dict(status='PASS',checks=len(checks),aggregate=audit['actual_aggregate_targets'],means=means),indent=2))
