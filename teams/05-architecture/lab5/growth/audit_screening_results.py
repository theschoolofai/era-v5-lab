import csv, hashlib, json, math
from pathlib import Path

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--state',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
STATE=args.state
OUT=args.out
OUT.mkdir(exist_ok=True)
def read(p): return json.loads(p.read_text(encoding='utf8'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def seal(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
frozen = read(STATE/'frozen/frozen-study.json')
issues=[]; rows=[]; checked=0; absent=[]
assert seal(frozen['payload']) == frozen['sha256']
pins={s['key']:s for s in frozen['payload']['stages']}
inventory=[]
for p in sorted(STATE.rglob('*')):
    if p.is_file(): inventory.append(dict(path=str(p.relative_to(STATE)),sha256=digest(p),bytes=p.stat().st_size))
for key,s in pins.items():
    folder=STATE/'runs'/str(s['seed'])/key
    cp=folder/'completed.json'
    if not cp.exists(): issues.append(key+': missing completion'); continue
    receipt=read(cp); unsigned={k:v for k,v in receipt.items() if k!='seal'}
    if seal(unsigned)!=receipt['seal']:issues.append(key+': receipt seal mismatch')
    for field in ('steps','loss_targets','content_targets','eos_targets'):
        if receipt[field]!=s['budget'][field]:issues.append(key+': budget mismatch '+field)
    if receipt['study_sha256']!=frozen['sha256']:issues.append(key+': study mismatch')
    if s['parent']:
        parent=STATE/'runs'/str(s['seed'])/s['parent']/'completed.json'
        if not parent.exists() or digest(parent)!=receipt['parent_receipt_sha256']:issues.append(key+': parent receipt mismatch')
    local={}
    for label,item in receipt['files'].items():
        suffix=item['path'].split('/screen-state/',1)[1]; p=STATE/suffix;local[label]=p
        if not p.exists(): absent.append(dict(stage=key,kind=label,path=suffix));continue
        checked+=1
        if digest(p)!=item['sha256']:issues.append(key+': hash mismatch '+label)
    metrics=[json.loads(x) for x in local['metrics'].read_text().splitlines() if x.strip()]
    train={int(x['step']):x for x in metrics if 'train/scored_tokens' in x}
    if sorted(train)!=list(range(1,receipt['steps']+1)):issues.append(key+': incomplete unique step history')
    count=sum(x['train/scored_tokens'] for x in train.values())
    if count!=receipt['loss_targets']:issues.append(key+': measured tokens mismatch')
    final=train.get(receipt['steps'],{})
    vals=[x for x in metrics if 'val/bpb' in x]
    end=next((x for x in reversed(vals) if x['step']==receipt['steps']),{})
    start=next((x for x in vals if x['step']==0),{})
    ms=sum(x.get('perf/step_ms',0) for x in train.values())
    opt=sum(x.get('perf/optimizer_ms',0) for x in train.values())
    loads=[]
    for x in metrics:
        if 'expert_load' not in x:continue
        for li,load in enumerate(x['expert_load']):
            total=sum(load); mean=total/len(load)
            loads.append(dict(step=x['step'],layer=li,max_over_even=max(load)/mean if mean else None,zero_experts=sum(v==0 for v in load)))
    (OUT/(key+'-routing.json')).write_text(json.dumps(loads,indent=2))
    row=dict(stage=s['id'],seed=s['seed'],steps=receipt['steps'],targets=count,parameters=s['parameter_count'],
        initial_bpb=start.get('val/bpb'),final_bpb=end.get('val/bpb'),heldout_bytes=end.get('val/utf8_bytes'),
        heldout_tokens=end.get('val/scored_tokens'),useful_tokens_per_second=count/(ms/1000) if ms else None,
        peak_allocated_gib=max(x.get('perf/peak_gpu_alloc_gb',0) for x in train.values()),
        optimizer_percent=100*opt/ms if ms else None,max_expert_over_even=max((x['max_over_even'] for x in loads if x['max_over_even'] is not None),default=None),
        max_zero_experts_in_layer=max((x['zero_experts'] for x in loads),default=None),
        final_metric_sha256=digest(local['metrics']))
    if end and (end['val/utf8_bytes']!=3775551 or end['val/scored_tokens']!=549042):issues.append(key+': heldout counts differ')
    if not end:issues.append(key+': missing final BPB')
    rows.append(row)
proofs={p.stem:read(p) for p in STATE.glob('resume-proof-*.json')}
pairs=[]
for seed in (1234,1235):
    by={x['stage']:x for x in rows if x['seed']==seed}
    for a,b in [('moe_copy','dense_control'),('moe','moe_copy'),('moe','moe_no_rewarm'),('depth_stack','moe_control'),('depth_terminal','depth_interior'),('experts','experts_clone'),('experts','depth_control')]:
        x,y=by[a],by[b];sx=pins[f'{a}-s{seed}'];sy=pins[f'{b}-s{seed}']
        matched=x['targets']==y['targets'] and sx['initial_sampler_sha256']==sy['initial_sampler_sha256'] and sx['parent']==sy['parent']
        pairs.append(dict(seed=seed,arm=a,reference=b,matched_parent_order_exposure=matched,bpb_delta=x['final_bpb']-y['final_bpb'],speed_ratio=x['useful_tokens_per_second']/y['useful_tokens_per_second']))
report=dict(study=frozen['sha256'],receipt_count=len(rows),verified_receipt_files=checked,missing_payloads=absent,issues=issues,rows=rows,pairs=pairs,resume_proofs=proofs,
    limits=['FP32 screening; 200k continuation targets, below required 100M per growth step.','Final expert model exceeds 100M parameters.','Checkpoint tensors unavailable in evidence-only download; payload hashes cannot be reverified.','Resume proofs are eight-update ordinary stop/resume, not per-growth SIGKILL.','Throughput uses unique final-history step times, excludes setup/evaluation/checkpoint idle time.','Expert loads are sampled; parent-family use and sibling co-selection cannot be reconstructed from marginal expert counts.'])
(OUT/'audit.json').write_text(json.dumps(report,indent=2))
(OUT/'inventory.json').write_text(json.dumps(inventory,indent=2))
with (OUT/'stages.csv').open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# Kaggle DT3 screening evidence audit','','Preliminary FP32 screening; no production or full-budget quality claim.','',f"Completion receipts: {len(rows)}. Verified referenced text files: {checked}. Missing referenced payloads: {len(absent)}.",f'Audit issues: {len(issues)}.','', '| Stage | Seed | Targets | Final BPB | Useful tok/s | Peak GiB | Optimizer % |','|---|---:|---:|---:|---:|---:|---:|']
for x in rows:lines.append(f"| {x['stage']} | {x['seed']} | {x['targets']} | {x['final_bpb']:.6f} | {x['useful_tokens_per_second']:.1f} | {x['peak_allocated_gib']:.2f} | {x['optimizer_percent']:.1f} |")
lines+=['','## Paired screening differences','','Negative BPB delta favors the arm. Matched means parent/order/exposure only; architecture can change compute.','','| Arm minus reference | Seed | BPB delta | Matched |','|---|---:|---:|---|']
for x in pairs:lines.append(f"| {x['arm']} - {x['reference']} | {x['seed']} | {x['bpb_delta']:+.6f} | {x['matched_parent_order_exposure']} |")
lines+=['','## Limits','']+['- '+x for x in report['limits']]
if issues:lines+=['','## Issues','']+['- '+x for x in issues]
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(receipts=len(rows),verified=checked,missing=len(absent),issues=issues,pairs=pairs),indent=2))
