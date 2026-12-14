# Study 34 training source for review

The Python block is the original study34.py, including the final newline. Its SHA-256 matches the runner entry in SOURCES.sha256. It records the exact arm order, sampling, two loss contributions, optimizer schedule and checks used to produce the receipts.

This historical source listing is for inspection. The offline verifier in the README runs from this checkout. Full training requires the separately staged runtime, pinned model and authorised inputs. Reviewers can request the code dependencies from the PR author on this pull request. Keep model weights, data and credentials out of public comments.

```python
"""Private DR2 prefix experiment. Ship no text or weights in reports."""
from pathlib import Path
import sys, json, time, math, random, hashlib, tarfile, os, gc
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'teams/05-architecture/harness'))
from week2.model import LanguageModel
from base_self_replay import generate_base_self_replay
from hybrid_optim import Muon
import router
IDS=[130725,36,130822]
STOP=[129994,130773,130774,130816,130822,130823,130824,130825,130826]
ARMS=['plain','half','old','corrected','bos']
PINS=['c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5','29f69de4c467c27a80126b373c9820c6d7d40210225efe932a0406f7c7888538']
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def atomic(f,v):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,allow_nan=False,sort_keys=True))
    os.replace(tmp,f)
def inputs(root):
    assert sha(root/'manifest.json')=='b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124'
    assert sha(root/'checkpoint.pt')=='010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1'
    spec=json.loads((root/'manifest.json').read_text())['config']['model']
    st=torch.load(root/'checkpoint.pt',weights_only=True,map_location='cpu',mmap=True)['model']
    model=LanguageModel(spec,st['embedding.rows'],st['embedding.lengths'])
    model.load_state_dict(st,strict=True)
    model.eval().requires_grad_(False)
    datasets=[]
    with tarfile.open(root/'s29_staged_inputs.tar.gz') as archive:
        for idx,name in enumerate(['a4_train','dev']):
            raw=archive.extractfile('sft_inputs/'+name+'.jsonl').read()
            assert hashlib.sha256(raw).hexdigest()==PINS[idx]
            data=[json.loads(r) for r in raw.splitlines()]
            assert len(data)==[3903,147][idx] and all(r['split']==['train','eval'][idx] and 'mbpp' not in r['id'].lower() and len(r['input_ids'])==len(r['loss_mask']) and sum(r['loss_mask'][1:])>0 for r in data)
            datasets.append(data)
    assert not set(x['id'] for x in datasets[0]).intersection(x['id'] for x in datasets[1])
    return model,*datasets
def prepare(rows,device):
    x=[torch.tensor(r['input_ids']) for r in rows]
    mask=[torch.tensor(r['loss_mask'][1:],dtype=torch.bool) for r in rows]
    ids=torch.nn.utils.rnn.pad_sequence(x,batch_first=True)
    real=torch.arange(ids.size(1))[None,:]<torch.tensor(list(map(len,x)))[:,None]
    tgt=torch.nn.utils.rnn.pad_sequence(mask,batch_first=True)
    which=tgt.nonzero()
    labels=ids[:,1:][tgt]
    return [v.to(device) for v in (ids,real,which[:,0],which[:,1],labels)]
def costs(m,batch):
    ids,valid,i,j,y=batch
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=ids.is_cuda):
        h=m.hidden(ids,valid)[i,j]
    def ce(a,t):return F.cross_entropy(m.head(a.float()).float(),t,reduction='none')
    chunks=[checkpoint(ce,a,t,use_reentrant=False) if torch.is_grad_enabled() else ce(a,t)
            for a,t in zip(h.split(192),y.split(192))]
    return torch.cat(chunks)
def choose(bank,arm,i):
    return bank[{'bos':0,'old':1,'corrected':2}[arm] if i%2 else 0][i]
def train_step(m,opt,chat,replay,scale,params):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:g['lr']=g['initial']*scale
    a=costs(m,chat).mean()
    (a if replay is None else .75*a).backward()
    b=torch.zeros_like(a)
    if replay is not None:
        b=costs(m,replay).mean()
        (.25*b).backward()
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack((a.detach(),b.detach(),norm))
def optimizer(groups,arm):
    lr=.002 if arm=='half' else .004
    return Muon([dict(params=p,lr=rate,initial=rate) for p,rate in zip(groups,(lr,lr/10))],lr=lr,weight_decay=.1,ns_steps=5)
def run(root,device,smoke,commit):
    begin=time.monotonic()
    def elapsed():return round(time.monotonic()-begin,2)
    def guard():
        if not smoke and elapsed()>2760:raise RuntimeError('time reserve')
    folder=root/('smoke' if smoke else 'reports')
    folder.mkdir(exist_ok=True)
    def mark(phase,**more):
        guard()
        atomic(folder/'progress.json',dict(phase=phase,elapsed=elapsed(),**more))
        commit()
    torch.manual_seed(1234)
    model,train,dev=inputs(root)
    gold=router.router_checksum(model),router.router_bias_checksum(model)
    assert gold==('5c4704b2d2f31dc76e1a04b098fc056d14a9743924630489e1409357d027e17d','1eca1976c199bbae37dc0fc62470114412317e87790cfe310a6af4e497c8d1b5')
    groups=[[p for name,p in model.named_parameters() if tag in name and p.ndim==2] for tag in ('.moe.experts.','.moe.shared.')]
    assert list(map(len,groups))==[384,24]
    base=[[p.detach().clone() for p in ps] for ps in groups]
    model.to(device)
    groups=[[p for name,p in model.named_parameters() if tag in name and p.ndim==2] for tag in ('.moe.experts.','.moe.shared.')]
    if smoke:
        # Exercise real decode, full CE backward, a small Muon step, and actual optimizer persistence.
        r,stats=generate_base_self_replay(model,IDS[0],IDS[2],131072,STOP,n_rows=2,seq_len=5,batch_size=2,device=device,use_bf16=False)
        assert [x['input_ids'][0] for x in r]==[IDS[0],IDS[2]] and stats['kv_cached']
        p=model.blocks[-1].moe.shared[0].down.weight
        p.requires_grad_(True)
        loss=costs(model,prepare(r,device)).mean()
        loss.backward()
        assert torch.isfinite(loss) and p.grad.abs().sum()>0
        mock=torch.nn.Parameter(torch.ones(8,8));mock.grad=torch.eye(8)
        opt=Muon([mock],lr=.004)
        opt.step()
        assert not torch.equal(mock,torch.ones_like(mock))
        mark('cpu_ok')
        return dict(status='passed',nll=float(loss.detach()),elapsed=elapsed())
    mark('loaded')
    def sample(count,seed):
        gen,stats=generate_base_self_replay(model,IDS[0],IDS[2],131072,STOP,n_rows=count*3,seq_len=129,
            seed=seed,batch_size=48,device=device,use_bf16=True,seed_prefixes=[[k] for k in IDS])
        assert stats['kv_cached'] and not stats['chat_marker_hits']
        assert all(r['input_ids'][0]==IDS[i%3] for i,r in enumerate(gen))
        return [gen[i::3] for i in range(3)]
    bank=sample(48,34000)
    mark('train_replay_ready')
    probes=sample(32,34001)
    assert not {tuple(r['input_ids']) for a in bank for r in a}.intersection(tuple(r['input_ids']) for a in probes for r in a)
    order=list(range(len(train)));random.Random(1234).shuffle(order)
    batches=[prepare([train[i] for i in order[k:k+4]],device) for k in range(0,192,4)]
    probe_batches=[[prepare(a[k:k+4],device) for k in range(0,32,4)] for a in probes]
    @torch.no_grad()
    def evaluate(arm):
        score=[]
        for batch in probe_batches:
            score.append(torch.cat([costs(model,b).reshape(4,128).mean(-1) for b in batch]).tolist())
        mark('dev',arm=arm)
        dev_sums=[]
        for i,r in enumerate(dev):
            if i and i%40==0:mark('dev',arm=arm,row=i)
            dev_sums.append(costs(model,prepare([r],device)).double().sum())
        dev_sum=torch.stack(dev_sums)
        targets=sum(sum(r['loss_mask'][1:]) for r in dev)
        return dict(probes=score,dev_sums=dev_sum.tolist(),dev_targets=targets,dev_nll=float(dev_sum.sum()/targets))
    mark('base_pinned')
    initial=evaluate('base')
    atomic(folder/'base.json',initial)
    mark('base_done')
    for arm in ARMS:
        for current,original in zip(groups,base):
            with torch.no_grad():
                for p,v in zip(current,original):p.copy_(v)
        params=groups[0]+groups[1]
        for p in params:p.requires_grad_(True)
        opt=optimizer(groups,arm)
        records=[]
        mark('training',arm=arm)
        for i,chat in enumerate(batches):
            scale=(i+1)/10 if i<10 else .1+.45*(1+math.cos(math.pi*(i-10)/38))
            replay=prepare([choose(bank,arm,i)],device) if arm not in ('plain','half') else None
            records.append(train_step(model,opt,chat,replay,scale,params))
            if (i+1)%8==0:mark('training',arm=arm,step=i+1)
        assert (router.router_checksum(model),router.router_bias_checksum(model))==gold
        rec=torch.stack(records).cpu()
        assert torch.isfinite(rec).all()
        path=root/'s34_resume.pt'
        torch.save(dict(arm=arm,step=48,weights=[p.detach().cpu() for p in params],records=rec,source=sha(HERE/'study34.py')),root/'s34_resume.tmp')
        os.replace(root/'s34_resume.tmp',path)
        commit()
        del opt,records
        model.zero_grad(set_to_none=True)
        mark('pre_eval_saved',arm=arm)
        result=evaluate(arm)
        result.update(arm=arm,steps=48,learning=rec.tolist(),gate_hashes=gold,targets=sum(b[-1].numel() for b in batches),
                      elapsed=elapsed(),peak_bytes=torch.cuda.max_memory_allocated(),seed=1234)
        atomic(folder/(arm+'.json'),result)
        mark('arm_done',arm=arm)
    mark('complete')
    return dict(status='complete',elapsed=elapsed())
```
