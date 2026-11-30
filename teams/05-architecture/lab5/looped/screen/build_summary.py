"""summary.md of the early screen from the per-arm JSON files:  python build_summary.py <results dir>"""
import json, os, sys
S = sys.argv[1]
R = {a: json.load(open(f'{S}/{a}.json')) for a in ['R', 'AR', 'IM'] if os.path.exists(f'{S}/{a}.json')}
def b(a, s):
    h = R.get(a, {}).get('heldout', {}).get('step_%d' % s); return h['bpb'] if h else None
def f(x, n=4): return '-' if x is None else f'{x:.{n}f}'
def d(x, y): return '-' if x is None or y is None else f'{x - y:+.4f}'
L = []
L.append('Setup: dry run 2 model (16 experts, 8 layers, 512 wide, KAS V2 head, Muon/AdamW, wsd schedule over 1,221 steps), rows of 1024 tokens x 8 rows = 8,192 input positions per step, stopped at step 300 of 1,221 (`--stop-after 300`), seed 1234, fp32, Apple-silicon GPU (MPS, torch 2.15) with the mps patch (`mps_patch.diff`; sha256 of the diff body, header note excluded, %s), same training file (sha 0ceb7c1e...) and the full held-out set (1,059 documents, sha 21c6e4b2...) in every arm.' % R[next(iter(R))]['mps_patch_sha256'][:12])
L.append('')
tok = R[next(iter(R))]['scored_tokens_per_step_mean']
L.append('**Label: early screen on a Mac GPU, below the 49M to 100M protocol: dry run 2\'s 176M-parameter shape (outside the 49M to 100M range), about %.1fM real tokens (%s per step x 300; protocol: 100M to 500M), one seed (1234; protocol: at least 2), 300 of 1,221 steps, rows of 1024, fp32, trainer in smoke mode, not bit-reproducible on MPS; proposed, to be tested to TSAI\'s protocol.**' % (tok * 300 / 1e6, f'{tok:,.0f}'))
L.append('')
L.append('| Arm | Steps done | Step-0 bpb | Step-300 bpb | vs R | vs AR | Train loss, last 50 | s/step (median) | Real tok/s | Peak memory (GB, MPS driver) |')
L.append('|---|---|---|---|---|---|---|---|---|---|')
for a in ['R', 'AR', 'IM']:
    if a not in R: L.append(f'| {a} | not run | | | | | | | | |'); continue
    r = R[a]; x = b(a, 300)
    L.append(f"| {a} | {r['steps_done']} | {f(b(a,0))} | {f(x)} | {d(x, b('R',300)) if a!='R' else '-'} | {d(x, b('AR',300)) if a=='IM' else '-'} | {f(r.get('train_loss_mean_last_50'))} | {f(r.get('median_s_per_step_after_warmup'),2)} | {f(r.get('real_tokens_per_s_median'),0)} | {f(max(r['peak_memory_gb_reported'].values()) if 'peak_memory_gb_reported' in r else None,1)} |")
L.append('')
def g(a, k, s): return R[a]['heldout']['step_%d' % s][k]
if all(a in R for a in ['R', 'AR', 'IM']):
    L.append('Bits per byte = held-out NLL / UTF-8 bytes on the full held-out set (rows of 1024, so not comparable with the 2048-row numbers in #892). Step-0 bpb is the untrained model (the KAS head carries a unigram prior).')
    L.append('')
    L.append(f"Reading: pooled held-out bpb at step 300 is above step 0 in all three arms (R {f(b('R',300),3)} vs {f(b('R',0),3)}, AR {f(b('AR',300),3)} vs {f(b('AR',0),3)}, IM {f(b('IM',300),3)} vs {f(b('IM',0),3)}) because the training text is English only: for R the Indic mean rose from {g('R','groups/indic_mean_bpb',0):.2f} to {g('R','groups/indic_mean_bpb',300):.2f} while English fell from {g('R','groups/english_bpb',0):.2f} to {g('R','groups/english_bpb',300):.2f} and code from {g('R','groups/code_bpb',0):.2f} to {g('R','groups/code_bpb',300):.2f} (dry run 2 shows the same pattern). The pooled gaps therefore mostly measure drift on scripts the arms never trained on. Dry run 2's pooled bpb moved by up to 0.29 between consecutive evaluations (2.0653 to 2.3596, steps 850 to 900, `lab5/router_balance/dryrun2_report.md`), more than any gap here (AR {d(b('AR',300), b('R',300))}, IM {d(b('IM',300), b('R',300))} against R, IM {d(b('IM',300), b('AR',300))} against AR). With one seed, clipping on all 300 steps and an early router collapse in every arm, no ranking is claimed.")
    L.append('')
    L.append(f"Costs, measured on this Mac GPU and not transferable to a CUDA GPU: IM's step is {R['IM']['median_s_per_step_after_warmup'] / R['R']['median_s_per_step_after_warmup']:.2f} times R's ({f(R['IM']['median_s_per_step_after_warmup'],2)} s against {f(R['R']['median_s_per_step_after_warmup'],2)} s median), real tokens per second {f(R['IM']['real_tokens_per_s_median'],0)} against {f(R['R']['real_tokens_per_s_median'],0)}. Peak memory is the MPS driver total seen at a logged step (no true peak counter). Router: in all three arms the busiest expert in some layer holds about 50% of the picks by step 100 (from step 40 in R, from step 80 to 100 in AR and IM) and stays there to step 300 (the early collapse of #892). Gradient clipping at 1.0 applied on every one of the 300 steps in all three arms (median gradient norm {R['R']['gradient_norm']['median']:.2f} for R, {R['AR']['gradient_norm']['median']:.2f} for AR, {R['IM']['gradient_norm']['median']:.2f} for IM); dry run 2 clipped 222 of 1,221 steps (median 0.821), so this screen's optimisation differs from dry run 2's in a way not explained here (rows of 1024 is one candidate).")
L.append('')
L.append('Per-slice bpb at step 300 (group means as the harness reports them):')
L.append('')
L.append('| Arm | english | code | indic mean | three-group |')
L.append('|---|---|---|---|---|')
for a in R:
    h = R[a]['heldout'].get('step_300')
    if h: L.append(f"| {a} | {f(h.get('groups/english_bpb'))} | {f(h.get('groups/code_bpb'))} | {f(h.get('groups/indic_mean_bpb'))} | {f(h.get('three_group_bpb'))} |")
open(f'{S}/summary.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
