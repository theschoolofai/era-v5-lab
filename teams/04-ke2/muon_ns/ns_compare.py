import json,sys,time,statistics
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import gates as g
from week2 import optim
from full import train
stock=optim.zeropower_batched
a,b,c=optim.NS_COEFFS

def symmetric(x,parts):
    # Build X X.T by blocks, including both halves of each diagonal block.
    n,r,_=x.shape
    out=x.new_empty(n,r,r)
    size=(r+parts-1)//parts
    for i in range(0,r,size):
        p=x[:,i:i+size]
        for j in range(0,i+1,size):
            block=out[:,i:i+size,j:j+size]
            torch.bmm(p,x[:,j:j+size].mT,out=block)
            if i!=j:out[:,j:j+size,i:i+size].copy_(block.mT)
    return out

def transform(G,arm,steps=5,eps=1e-7):
    if arm=='stock':return stock(G,steps,eps)
    dtype=torch.bfloat16 if not G.is_cuda or optim._native_bf16() else torch.float32
    x=G.to(dtype)
    flip=x.size(1)>x.size(2)
    if flip:x=x.mT
    x=x/(x.flatten(1).norm(dim=1)[:,None,None]+eps)
    if arm=='gram':
        # Restart after three iterations. Evaluate polynomials on the short dimension.
        for start in range(0,steps,3):
            r=x@x.mT
            q=None
            count=min(3,steps-start)
            for i in range(count):
                m=b*r+c*(r@r)
                m.diagonal(dim1=1,dim2=2).add_(a)
                q=m if q is None else m@q
                if i+1<count:r=(m@r)@m.mT
            x=q@x
    else:
        for _ in range(steps):
            if arm.startswith('sym'):
                k=int(arm[-1])
                r=symmetric(x,k)
                # R is symmetric in exact arithmetic. Measure any rounding differences.
                u=b*r+c*symmetric(r,k)
                x=a*x+u@x
            elif arm=='fused':
                r=x@x.mT
                x=torch.baddbmm(x,torch.baddbmm(r,r,r,beta=b,alpha=c),x,beta=a)
            else:raise ValueError(arm)
    return x.mT if flip else x

def key(shape):return 'x'.join(map(str,shape))
def compare(x,y):
    err=den=peak=0.
    size=max(1,4194304//(x.shape[0]*x.shape[2]))
    for p,q in zip(x.split(size,dim=1),y.split(size,dim=1)):
        diff=p.float()-q.float()
        err+=float(diff.square().sum())
        den+=float(q.float().square().sum())
        peak=max(peak,float(diff.abs().max()))
    return dict(bit_equal=g.digest(x)==g.digest(y),rel_l2=(err/max(den,1e-30))**.5,max_abs=peak)

@torch.no_grad()
def screen(dev,shape):
    cuda=dev=='cuda'
    arms=['stock','fused','sym2','sym4']
    if max(shape[1:])>=3*min(shape[1:]):arms.append('gram')
    data={k:dict(checks=[],samples=[]) for k in arms}
    for seed in (1234,1235):
        torch.manual_seed(seed)
        x=torch.randn(*shape,device=dev)
        if seed==1235:
            x[:,0]=0
            x[:,1]=x[:,2]
        ref=stock(x)
        for arm in arms:
            y=transform(x,arm)
            metrics=compare(y,ref)
            metrics['repeat']=torch.equal(y,transform(x,arm))
            data[arm]['checks'].append(metrics)
            del y
        del ref
    for i in range(10 if cuda else 3):
        for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
            start=time.perf_counter()
            y=transform(x,arm)
            if cuda:torch.cuda.synchronize()
            t=1000*(time.perf_counter()-start)
            if i>=2:
                data[arm]['samples'].append(t)
                if cuda:data[arm]['extra_mib']=(torch.cuda.max_memory_allocated()-base)/2**20
            del y
    for arm,row in data.items():
        row['ms']=statistics.median(row['samples'])
        row['eligible']=all(z['repeat'] and z['bit_equal'] for z in row['checks'])
    return dict(status='ok',arms=data,compute=str(stock(x).dtype))

def main(dev,mode,arg,out):
    if dev=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(.90)
    if mode=='screen':return screen(dev,tuple(map(int,arg.split('x'))))
    choices=json.loads(arg)
    hits={}
    first={}
    def dispatch(G,steps=5,eps=1e-7):
        arm=choices.get(key(G.shape),'stock')
        hits[key(G.shape)]=arm
        result=transform(G,arm,steps,eps)
        if arm!='stock' and key(G.shape) not in first:
            first[key(G.shape)]=compare(result,stock(G,steps,eps))
        return result
    args=SimpleNamespace(device=dev,v=1287967 if dev=='cuda' else 512,width=4096 if dev=='cuda' else 128,
        seed=1234,batch=4,layers=2,amp=False,arm='stock',bn=64,bv=64,cell_dtype='fp32',
        replay=True,reference=mode=='baseline',runs=7 if dev=='cuda' else 1,output=out)
    with patch.object(optim,'zeropower_batched',dispatch):
        row=train(args)
    row['dispatch']=hits
    row['first_update_checks']=first
    return row

if __name__=='__main__':
    path=Path(sys.argv[4])
    try:result=main(*sys.argv[1:4],path)
    except torch.cuda.OutOfMemoryError:result={'status':'oom'}
    path.write_text(json.dumps(result,allow_nan=False))
