"""Numbers of the early screen, from the run folders. One JSON per arm (numbers only: no text, no local paths, no log tails).
    python build_results.py --runs <out dir of run_screen_arm.sh> --tree <scratch tree the runs used> --mps-patch mps_patch.diff --out <results dir>
The folders <runs>/screen_<arm>/ (metrics.jsonl, summary.json, manifest.json) and <runs>/logs/ are the run's own output."""
import argparse, json, sys, hashlib, statistics as st, subprocess, re, os
ap = argparse.ArgumentParser()
ap.add_argument('--runs', required=True); ap.add_argument('--tree', required=True); ap.add_argument('--mps-patch', required=True); ap.add_argument('--out', required=True)
args = ap.parse_args()
S = args.runs; T = args.tree; A5 = T + '/teams/05-architecture'
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def chain(p):
    out = [p]
    for l in open(p):
        m = re.match(r'inherit:\s*(\S+)', l)
        if m: out += chain(os.path.normpath(os.path.join(os.path.dirname(p), m.group(1))))
    return out
def swap(f):
    if not os.path.exists(f): return None
    d = {}
    for l in open(f).read().splitlines():
        if l.strip().isdigit(): d['epoch'] = int(l)
        elif l.startswith('Pageouts'): d['pageouts'] = int(l.split(':')[1].strip(' .'))
        elif l.startswith('Swapouts'): d['swapouts'] = int(l.split(':')[1].strip(' .'))
        elif l.startswith('vm.swapusage'): d['swapusage'] = l
        elif 'free percentage' in l: d['memory_free_pct'] = l.strip()
    return d
def busiest(r): return [round(max(c) / sum(c) * 100, 2) if sum(c) else None for c in r['expert_load']]
def build(A):
    arm = A.lower(); o = f'{S}/screen_{A}'
    if not os.path.exists(o + '/metrics.jsonl'): return None
    rows = [json.loads(l) for l in open(o + '/metrics.jsonl')]
    tr = [r for r in rows if 'perf/step_ms' in r]
    summ = json.load(open(o + '/summary.json')) if os.path.exists(o + '/summary.json') else None
    man = json.load(open(o + '/manifest.json'))
    cfgs = chain(f'{A5}/configs/arms/screen/{arm}_s300.yaml') + [f'{A5}/configs/runtime_screen300.yaml']
    res = {'arm': A, 'status': 'complete' if summ and summ['steps'] == 300 else 'incomplete', 'steps_done': len(tr)}
    res['command_expanded_note'] = 'run_screen_arm.sh %s: trainer args --device mps --seed 1234 --smoke --smoke-steps 1221 --stop-after 300 --expert-load-every 10 --no-checkpoint; rows of 1024 set by model.block_size: 1024 in configs/arms/screen/%s_s300.yaml (not --smoke-seq-len); held-out evaluation every 300 steps via run.eval_every_steps: 300 in configs/runtime_screen300.yaml; env PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 LOW=0.9, PYTORCH_ENABLE_MPS_FALLBACK unset' % (A, arm)
    res['config_files_sha256'] = {os.path.relpath(c, T): sha(c) for c in cfgs}
    res['mps_patch_sha256'] = sha(args.mps_patch)
    res['inputs_sha256'] = {'train': man['train_sha256'], 'heldout': man['heldout_sha256'], 'heldout_sources': man['heldout_sources_sha256'], 'heldout_documents': man['heldout_documents']}
    res['run'] = {'run_id': man['run_id'], 'parameters': man['parameters'], 'torch': man['torch'], 'block_size': man['config']['model']['block_size'], 'batch_size': man['config']['run']['batch_size'], 'dtype': man['config']['run']['dtype'], 'seed': man['config']['run']['seed'], 'steps_schedule': man['config']['run']['steps']}
    ev = [r for r in rows if 'val/bpb' in r]
    res['heldout'] = {}
    for r in ev:
        d = {k.split('/', 1)[1]: v for k, v in r.items() if k.startswith('val/') and ('bpb' in k)}
        d['nll_nats'] = r['val/nll_nats']; d['utf8_bytes'] = r['val/utf8_bytes']; d['scored_tokens'] = r['val/scored_tokens']
        if 'loop_exit_nll' in r: d['loop_exit_nll'] = r['loop_exit_nll']
        res['heldout']['step_%d' % r['step']] = d
    res['train_loss_every_10'] = {r['step']: round(r['train/ce_loss'], 4) for r in tr if r['step'] % 10 == 0}
    res['train_loss_all_steps'] = [round(r['train/ce_loss'], 4) for r in tr]
    res['train_loss_mean_last_50'] = st.mean(r['train/ce_loss'] for r in tr[-50:]) if tr else None
    warm = tr[3:]
    if warm:
        res['median_s_per_step_after_warmup'] = st.median(r['perf/step_ms'] for r in warm) / 1000
        res['real_tokens_per_s_median'] = st.median(r['train/scored_tokens'] / (r['perf/step_ms'] / 1000) for r in warm)
        res['input_positions_per_s_median'] = st.median(r['train/input_positions'] / (r['perf/step_ms'] / 1000) for r in warm)
        res['scored_tokens_per_step_mean'] = st.mean(r['train/scored_tokens'] for r in tr); res['input_positions_per_step'] = tr[0]['train/input_positions']
        res['step_ms_max'] = max(r['perf/step_ms'] for r in tr); res['step_ms_first3'] = [r['perf/step_ms'] for r in tr[:3]]
        res['peak_memory_gb_reported'] = {'max_gpu_peak_gb_(MPS driver total at a row; no true peak counter)': max(r['gpu_peak_gb'] for r in tr), 'last_gpu_alloc_gb': tr[-1]['gpu_alloc_gb']}
        g = [r['gradient_norm'] for r in tr]
        res['gradient_norm'] = {'first': g[0], 'median': st.median(g), 'max': max(g), 'last': g[-1], 'every_10': {r['step']: round(r['gradient_norm'], 3) for r in tr if r['step'] % 10 == 0}}
        res['clipping_applied_steps'] = sum(1 for r in tr if r['gradient_clipping_applied']); res['clip_threshold'] = man['config']['run']['grad_clip']
        res['nonfinite_or_spike'] = {'steps_gradnorm_over_3x_median': [r['step'] for r in tr if r['gradient_norm'] > 3 * st.median(g)], 'steps_loss_up_over_1.0_vs_prev': [tr[i]['step'] for i in range(1, len(tr)) if tr[i]['train/ce_loss'] - tr[i - 1]['train/ce_loss'] > 1.0]}
    el = [r for r in tr if 'expert_load' in r]
    pick = [10, 30, 50, 100, 150, 200, 250, 300]
    res['expert_load_busiest_share_pct_per_layer'] = {r['step']: busiest(r) for r in el if r['step'] in pick}
    res['expert_load_busiest_share_pct_max_over_layers_by_step'] = {r['step']: max(x for x in busiest(r) if x is not None) for r in el}
    res['expert_load_idle_experts_at_step'] = {r['step']: sum(1 for c in r['expert_load'] for v in c if v == 0) for r in el if r['step'] in pick}
    if A == 'IM':
        lp = [r for r in tr if 'loop' in r]
        def pk(r):
            l = r['loop']; return {k: v for k, v in l.items() if not k.startswith('expert_load_by_pass')}
        res['loop_telemetry_at_steps'] = {r['step']: pk(r) for r in lp if r['step'] in pick}
        res['loop_pass_rms_every_10'] = {r['step']: [r['loop']['pass_rms/%d' % i] for i in range(3)] for r in lp}
        res['loop_gain_abs_mean_every_10'] = {r['step']: st.mean(v for k, v in r['loop'].items() if k.startswith('gain_abs')) for r in lp}
        res['loop_forget_mean_every_10'] = {r['step']: st.mean(v for k, v in r['loop'].items() if k.startswith('forget')) for r in lp}
        res['loop_expert_load_by_pass_busiest_share_pct'] = {r['step']: {k.split('/')[1]: [round(max(c) / sum(c) * 100, 2) for c in v] for k, v in r['loop'].items() if k.startswith('expert_load_by_pass')} for r in lp if r['step'] in pick}
        res['loop_exit_nll'] = {('step_%d' % r['step']): r['loop_exit_nll'] for r in rows if 'loop_exit_nll' in r}
    elif A == 'AR':
        res['note'] = 'AR has no loop telemetry (no layer_loop)'
    b, a = swap(f'{S}/logs/screen_{A}_swap_before.txt'), swap(f'{S}/logs/screen_{A}_swap_after.txt')
    res['swap'] = {'before': b, 'after': a, 'swapouts_delta_pages': (a['swapouts'] - b['swapouts']) if a and b else None, 'pageouts_delta': (a['pageouts'] - b['pageouts']) if a and b else None}
    gl = f'{S}/logs/screen_{A}_guard.log'   # written by an optional watcher that stops a run whose step time or swapping explodes
    if os.path.exists(gl): res['guard_killed'] = [l.strip() for l in open(gl) if l.startswith('KILL')]
    res['wall_seconds_trainer'] = summ['wall_seconds'] if summ else None
    res['wall_seconds_incl_load_and_eval'] = (a['epoch'] - b['epoch']) if a and b else None
    res['summary_json'] = summ
    return res
for A in ['R', 'AR', 'IM']:
    r = build(A)
    if r: json.dump(r, open(f'{args.out}/{A}.json', 'w'), indent=1); print(A, r['status'], r['steps_done'], list(r['heldout']))
