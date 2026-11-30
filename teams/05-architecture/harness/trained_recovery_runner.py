"""Bounded engineering recovery from trained checkpoints, not a quality run.

Uses lab model, scoring, optimizer, sampler and atomic native payload writer.
This explicit new continuation is separate from train_week2 and G7 DCP.
"""
import argparse
import copy
import uuid
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from week2.artifacts import Artifacts, P1536_SHA256
from week2.data import BatchStream
from week2.growth_optimizer import audit_optimizer, tree_sha256
from week2.model import LanguageModel
from week2.optim import build_optimizer, set_lr_scale
from week2.shard_windows import ShardWindows
from week2.team7_checkpoints import write_native_checkpoint
from train_week2 import scored_ntp_loss


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def dump(p, d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+'.tmp')
    temporary.write_text(json.dumps(d, indent=2, sort_keys=True)+'\n', encoding='utf8')
    temporary.replace(p)


def capture(model, opt, stream, step, trace, identity):
    n = np.random.get_state()
    saved_stream=copy.deepcopy(stream.state_dict())
    nx,ny,_=stream.next('cpu')
    next_batch=tree_sha256(dict(x=nx,y=ny))
    stream.load_state_dict(saved_stream)
    return dict(next_batch_sha256=next_batch,model=model.state_dict(), optimizer=opt.state_dict(), stream=stream.state_dict(),
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        python_rng=random.getstate(), numpy_rng=(n[0], n[1].tolist(), *n[2:]),
        step=step, trace=trace, identity=identity)


def restore(state, model, opt, stream, *, original=False):
    model.load_state_dict(state['model'], strict=True)
    opt.load_state_dict(state['optimizer'])
    audit_optimizer(model, opt)
    stream.load_state_dict(state['stream'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if torch.cuda.is_available():
        if len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count differs; use one visible GPU per seed')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    random.setstate(state['python_rng'])
    n = state['numpy_rng']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))


def step_once(model, opt, stream, device, scale, micro, clip, after_backward=None):
    x, y, _ = stream.next(device)
    batch_hash = tree_sha256(dict(x=x, y=y))
    count = int((y != -100).sum())
    if count <= 0: raise ValueError('Empty training batch')
    opt.zero_grad(set_to_none=True)
    model.clear_router_bias_load()
    losses = []
    for start in range(0, len(x), micro):
        loss = scored_ntp_loss(model, x[start:start+micro], y[start:start+micro])/count
        if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
        loss.backward()
        losses.append(float(loss.detach()))
    if after_backward: after_backward()
    model.update_router_bias()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    set_lr_scale(opt, scale)
    opt.step()
    if not torch.isfinite(torch.stack(torch._foreach_norm([p.detach() for p in model.parameters()]))).all():
        raise ValueError('Nonfinite parameters after update')
    return dict(loss=sum(losses), targets=count, batch_sha256=batch_hash,
        scale=scale, gradient_norm=float(norm), rates=[g['lr'] for _,o in opt.named for g in o.param_groups])


def snapshot_hashes(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    return {k:tree_sha256(v) for k,v in state.items()}


def worker(args, plan):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(plan['device'])
    if device.type != 'cuda' or not torch.cuda.is_available(): raise ValueError('Trained replay requires CUDA')
    row = next(x for x in plan['checkpoints'] if x['stage']==args.stage and x['seed']==args.seed)
    source_path = Path(plan['checkpoint_root'])/row['path']
    if sha(source_path) != row['sha256']: raise ValueError('Source checkpoint hash differs')
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    old = source['growth_native']['identity']
    if old['torch'] != str(torch.__version__): raise ValueError('Use original Torch runtime for trained import')
    data = Path(plan['data_root'])
    artifacts = Artifacts(data/'artifacts/tokenizer_latest.json',data/'artifacts/raw_table_P32.npz',expected_tokenizer_sha=P1536_SHA256)
    if artifacts.identity()!=old['artifacts']: raise ValueError('Source artifacts differ')
    train = data/'data/train/train.shard-windows.json'
    if sha(train)!=old['train_sha256']: raise ValueError('Training declaration differs')
    cfg = old['config']
    if cfg['run']['dtype']!='fp32' or cfg['run'].get('tst') or cfg['model'].get('mtp'):
        raise ValueError('Recovery loop only supports original FP32/no-TST/no-MTP screen')
    model = LanguageModel(cfg['model'], artifacts.bytes, artifacts.lengths).to(device)
    opt = build_optimizer(model,cfg['optim'])
    dataset = ShardWindows(train, artifacts, cfg['model']['block_size'], engineering=True)
    stream = BatchStream(dataset,cfg['run']['batch_size'],args.seed)
    identity = dict(plan_sha256=sha(args.plan),source_sha256=row['sha256'],source_identity=source['identity_sha256'],
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        numpy=np.__version__,python=sys.version,artifacts=artifacts.identity(),train_sha256=sha(train),
        sources={str(p.relative_to(Path(__file__).parent)):sha(p) for p in sorted(Path(__file__).parent.rglob('*.py')) if '__pycache__' not in p.parts})
    args.folder.mkdir(parents=True,exist_ok=True)
    trace=[]; start=0
    if args.resume:
        current=torch.load(args.folder/'checkpoint.pt',map_location='cpu',weights_only=False)
        if current['identity']!=identity: raise ValueError('Continuation identity changed')
        restore(current,model,opt,stream);start=current['step'];trace=current['trace']
        del current
    else:
        restore(source,model,opt,stream,original=True)
        if tree_sha256(model.state_dict())!=tree_sha256(source['model']) or tree_sha256(opt.state_dict())!=tree_sha256(source['optimizer']):
            raise ValueError('Trained weights or optimizer state changed during import')
        initial_momentum=sum(int(torch.count_nonzero(v['buf'])>0) for _,o in opt.named for v in o.state.values() if 'buf' in v)
        if initial_momentum==0: raise ValueError('Trained nonempty momentum required')
        dump(args.folder/'import.json',dict(source_model_sha256=tree_sha256(source['model']),
            source_optimizer_sha256=tree_sha256(source['optimizer']),nonempty_momentum=initial_momentum,
            identity=identity,new_schedule=plan['schedule'],source_step=source['step']))
    del source
    model.train()
    for step in range(start+1,plan['schedule']['steps']+1):
        def pause():
            if args.interrupt and step==plan['kill_after_step']+1:
                dump(args.folder/'kill-ready.json',dict(phase='after_backward_before_optimizer',step=step))
                while True: time.sleep(0.1)
        scale=min(step/plan['schedule']['warmup_steps'],1.)
        result=step_once(model,opt,stream,device,scale,cfg['run']['micro_batch_size'],cfg['run']['grad_clip'],pause)
        trace.append(dict(step=step,**result))
        state=capture(model,opt,stream,step,trace,identity)
        write_native_checkpoint(state,args.folder/'checkpoint.pt')
    dump(args.folder/'done.json',dict(step=step,targets=sum(x['targets'] for x in trace),scope='Engineering continuation from trained state'))


def orchestrate(args,plan):
    args.out.mkdir(parents=True,exist_ok=True)
    reports=[]
    for row in plan['checkpoints']:
        if row['seed']!=args.seed: continue
        key=f"{row['stage']}-s{args.seed}"
        receipt=args.out/key/'comparison.json'
        if receipt.exists():
            previous=json.loads(receipt.read_text(encoding='utf8'))
            if not previous['pass_all'] or previous['plan_sha256']!=sha(args.plan) or previous['source']!=row:
                raise ValueError('Completed recovery receipt identity changed')
            reports.append(previous);continue
        base=args.out/key/'attempts'/uuid.uuid4().hex[:8]
        paths={k:base/k for k in ('full','interrupted')}
        common=[sys.executable,str(Path(__file__).resolve()),'--plan',str(args.plan.resolve()),'--worker','--seed',str(args.seed),'--stage',row['stage']]
        if getattr(args,'dense_only',False):common+=['--dense-only']
        def run(folder,extra=(),interrupt=False):
            folder.mkdir(parents=True,exist_ok=True)
            log=(folder/('resume.log' if '--resume' in extra else 'console.log')).open('w')
            proc=subprocess.Popen(common+['--folder',str(folder.resolve()),*extra],stdout=log,stderr=subprocess.STDOUT)
            try:
                if interrupt:
                    end=time.monotonic()+600
                    while not (folder/'kill-ready.json').exists():
                        if proc.poll() is not None: raise RuntimeError('Interrupted worker exited early; inspect '+str(folder))
                        if time.monotonic()>end: raise TimeoutError('No kill marker')
                        time.sleep(.1)
                    prior=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
                    if prior['step']!=plan['kill_after_step']:raise ValueError('Wrong pre-kill committed step')
                    del prior
                    proc.kill();proc.wait(timeout=30)
                    if os.name!='posix' or proc.returncode!=-signal.SIGKILL: raise RuntimeError('SIGKILL not established')
                    dump(folder/'kill-proof.json',dict(signal='SIGKILL',returncode=proc.returncode,committed_step=plan['kill_after_step'],phase='after_backward_before_optimizer'))
                elif proc.wait(timeout=900):raise RuntimeError('Worker failed; inspect '+str(folder))
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                log.close()
        run(paths['full'])
        run(paths['interrupted'],['--interrupt'],interrupt=True)
        run(paths['interrupted'],['--resume'])
        a=snapshot_hashes(paths['full']/'checkpoint.pt');b=snapshot_hashes(paths['interrupted']/'checkpoint.pt')
        checks={k:a[k]==b[k] for k in a}
        imported=json.loads((paths['full']/'import.json').read_text())
        checks['weights_changed']=a['model']!=imported['source_model_sha256']
        checks['trained_momentum_present']=imported['nonempty_momentum']>0
        report=dict(plan_sha256=sha(args.plan),stage=row['stage'],seed=args.seed,checks=checks,pass_all=all(checks.values()),hashes=dict(full=a,resumed=b),source=row)
        dump(receipt,report);reports.append(report)
        if not report['pass_all']:raise RuntimeError('Recovery comparison differs: '+key)
        # Keep source payload immutable; discard only new replay payloads after hashing.
        for p in paths.values():(p/'checkpoint.pt').unlink()
        print(json.dumps(dict(stage=key,pass_all=True)),flush=True)
    dump(args.out/'summary.json',dict(pass_all=bool(reports) and all(r['pass_all'] for r in reports),stages=reports,
        scope='Trained-state single-process engineering continuation with actual SIGKILL; not a historical trajectory replay, native trainer integration or G7 DCP test'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path)
    p.add_argument('--seed',type=int,choices=[1234,1235],required=True);p.add_argument('--worker',action='store_true')
    p.add_argument('--stage');p.add_argument('--folder',type=Path);p.add_argument('--resume',action='store_true');p.add_argument('--interrupt',action='store_true')
    p.add_argument('--dense-only',action='store_true',help='Bounded six-update recovery of the pinned dense source only')
    args=p.parse_args();plan=json.loads(args.plan.read_text(encoding='utf8'))
    if plan['schedule']!={'steps':6,'warmup_steps':2} or plan['kill_after_step']!=2:raise ValueError('Only bounded declared engineering protocol allowed')
    selected=[x['stage'] for x in plan['checkpoints'] if x['seed']==args.seed]
    expected=['dense'] if args.dense_only else ['dense','moe','depth_terminal','experts']
    if sorted(selected)!=sorted(expected):raise ValueError('Pinned trained stages differ from the declared recovery scope')
    if args.worker:worker(args,plan)
    else:orchestrate(args,plan)


if __name__=='__main__':main()
