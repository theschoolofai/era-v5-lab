import os,glob,re,sys,hashlib,unicodedata,numpy as np,pyarrow.parquet as pq
import regex, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra_loaders import EXTRA, iter_texts
from tokenizers import Tokenizer
ROOT=os.environ['ROOT']
tk=Tokenizer.from_file(os.environ['TOKENIZER_P1536'])
CAP=int(os.environ.get('CAP','32'));LIMIT=int(os.environ.get('LIMIT','80000000'))
ROUNDS=int(os.environ.get('ROUNDS','120'));MM=int(os.environ.get('MM','2500'))
CK=[int(x) for x in os.environ.get('CK','4,20,40,120').split(',')]
W=r'[\p{L}\p{M}\p{N}_\u200c\u200d]'
NL=r'\n+[ \t]*'
PAT=regex.compile(rf'{NL}|\\[A-Za-z]+| ?{W}+(?:[.\-:/@]{W}+)*| ?(?:(?!{W})[^\s])+| +|\s')
NORM=tk.normalizer
def _blen(c): return len(c.encode())
def _ok(s,k):
    c=s[k]; p=s[k-1]
    return not (unicodedata.category(c).startswith('M') or c in '\u200c\u200d' or unicodedata.combining(p)==9)
def split_cap(s):
    if len(s.encode())<=CAP: return [s]
    out=[];i=0;n=len(s)
    while i<n:
        j=i;b=0
        while j<n and b+_blen(s[j])<=CAP: b+=_blen(s[j]); j+=1
        if j>=n: out.append(s[i:]); break
        k=j
        while k>i+1 and not _ok(s,k): k-=1
        if not (k>i and _ok(s,k)): k=j
        out.append(s[i:k]); i=k
    return out
T_LONG=int(os.environ.get('T_LONG','24'))
def _is_indic(ch): return 0x0900<=ord(ch)<=0x0DFF
def aksharas(s):
    """clusters: a new cluster starts at every character except a combining mark (M*), ZWJ/ZWNJ, or the character after a virama (combining class 9)."""
    out=[];cur=''
    for ch in s:
        if cur and not (unicodedata.category(ch).startswith('M') or ch in '\u200c\u200d' or unicodedata.combining(cur[-1])==9):
            out.append(cur);cur=ch
        else: cur+=ch
    if cur: out.append(cur)
    if len(out)>1 and out[0]==' ': out=[' '+out[1]]+out[2:]      # the leading space belongs to the first akshara
    return out
def atom_pieces(m):
    if len(m.encode())>T_LONG and any(_is_indic(c) for c in m): return aksharas(m)
    return split_cap(m)
def atoms(docs):
    out=[]
    for d in docs:
        out.append(None)
        for m in PAT.findall(NORM.normalize_str(d)): out.extend(atom_pieces(m))
    return out
def _texts(pack):
    if pack in EXTRA:
        yield from iter_texts(pack); return
    for f in sorted(glob.glob(ROOT+pack+'/*.parquet')):
        pf=pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            yield from pf.read_row_group(rg,columns=['text']).column('text').to_pylist()
def load(pack,LIMIT=LIMIT):
    docs=[];n=0;seen=set();dup=0
    for t in _texts(pack):
        if not (50<len(t)<200000): continue
        h=hashlib.md5(t.encode()).digest()
        if h in seen: dup+=1; continue
        seen.add(h); docs.append(t); n+=len(t)
        if n>=LIMIT: return docs,dup
    return docs,dup
def build(al,vocab):
    ids=[]
    for a in al:
        if a is None: ids.append(0)
        else:
            i=vocab.get(a)
            if i is None: i=len(vocab)+1; vocab[a]=i
            ids.append(i)
    return np.array(ids,dtype=np.int64)
def apply(arr,sel,ids):
    key=(arr[:-1]<<24)|arr[1:]
    pos=np.searchsorted(sel,key); pos[pos>=len(sel)]=0
    cand=(sel[pos]==key)&(arr[:-1]!=0)&(arr[1:]!=0)
    if not cand.any(): return arr
    idx=np.flatnonzero(cand); starts=np.r_[True,np.diff(idx)!=1]
    runid=np.cumsum(starts)-1; first=idx[starts]; off=idx-first[runid]
    chosen=idx[off%2==0]; new=arr.copy(); new[chosen]=ids[pos[chosen]]
    keep=np.ones(len(arr),bool); keep[chosen+1]=False
    return new[keep]

import json,time
SCALE=float(os.environ.get('SCALE','1.0')); OUT=os.environ.get('OUT','supertok_v0'); os.makedirs(OUT,exist_ok=True)
MIX={'code-python':140,'code-cpp':115,'code-js-ts':115,'code-java':100,'code-go':100,'code-rust':100,'cadj-notebooks':15,'cadj-commits':15,
 'math-megamath':90,'math-finemath':74,'sci-finepdfs':25,'pes2o':21,'cadj-stackexchange':20,
 'en-fineweb-edu':115,'en-dclm':115,'en-nemotroncc':113,
 'agentic-search':6,'agentic-swe':6,'agentic-openswe':6,
 'ind-hi-fw2':6.4,'ind-mr-fw2':3.2,'ind-bn-fw2':3.2,'ind-ta-fw2':3.2,'ind-sa-fw2':3.2,'ind-te-fw2':2.4,'ind-ml-fw2':4.0,'ind-kn-fw2':2.4,'ind-gu-fw2':3.2,'ind-or-fw2':2.4,
 'fw2-pan':3.2,'fw2-asm':2.4,'fw2-npi':3.2,'fw2-mai':2.4,'fw2-gom':1.2,'fw2-mni':1.2}
tr_docs=[];te_by={}
for p,mb in MIX.items():
    try: d,_=load(p,int(mb*1e6*SCALE))
    except Exception as e: print('skip',p,e,flush=True); continue
    k=max(1,int(len(d)*0.95)); tr_docs+=d[:k]; te_by[p]=d[k:] if len(d)>k else d[-1:]
    HO=os.environ.get('HELDOUT_DIR')
    if HO:
        os.makedirs(HO,exist_ok=True)
        with open(f'{HO}/{p}.jsonl','w') as f_:
            for t_ in te_by[p]: f_.write(json.dumps({'text':t_},ensure_ascii=False)+'\n')
    print('loaded',p,len(d),flush=True)
vocab={}; arr=build(atoms(tr_docs),vocab)
te_ids={p:build(atoms(ds),vocab) for p,ds in te_by.items()}
strs=['']*(len(vocab)+1)
for s_,i in vocab.items(): strs[i]=s_
n_atoms=len(strs); blen=np.array([len(x.encode()) for x in strs],dtype=np.int64); blen[0]=999
nxt=len(strs); allsel=[]
ROUNDS=int(os.environ.get('ROUNDS','100')); MM=int(os.environ.get('MM','6000'))
t0=time.time()
for r in range(1,ROUNDS+1):
    a=arr[:-1];b=arr[1:]; ok=(a!=0)&(b!=0)
    key=(a[ok]<<24)|b[ok]; u,c=np.unique(key,return_counts=True)
    ua=u>>24;ub=u&((1<<24)-1); good=(blen[ua]+blen[ub]<=CAP)&(c>=4); u,c=u[good],c[good]
    if len(u)==0: break
    top=np.argsort(-c)[:MM]; sel=np.sort(u[top]); ids=np.arange(nxt,nxt+len(sel)); nxt+=len(sel)
    sa=sel>>24;sb=sel&((1<<24)-1)
    strs+=[strs[x]+strs[y] for x,y in zip(sa,sb)]; blen=np.concatenate([blen,blen[sa]+blen[sb]])
    arr=apply(arr,sel,ids); allsel.append((sel,ids))
    if r%10==0: print('round',r,'merges',nxt-n_atoms,'train units',len(arr),'t',int(time.time()-t0),flush=True)
# save artifacts
fr=np.bincount(arr[arr!=0],minlength=len(strs))
json.dump({'cap_bytes':CAP,'atom_regex':PAT.pattern,'n_atoms_in_training':n_atoms-1,'merge_rounds':len(allsel),'note':'units are byte strings; merges apply in round order; within a round, runs of overlapping candidate pairs take every other pair from the run start (see apply()).'},open(OUT+'/spec.json','w'),indent=1)
with open(OUT+'/units.tsv','w') as f:
    for i in range(1,len(strs)):
        if fr[i]>=1: f.write(f'{i}\t{fr[i]}\t{json.dumps(strs[i],ensure_ascii=False)}\n')
np.savez_compressed(OUT+'/merges.npz',**{f'sel{j}':s_ for j,(s_,_) in enumerate(allsel)},**{f'ids{j}':i_ for j,(_,i_) in enumerate(allsel)})
# evaluate per pack on held-out, with OOV and lossless
print('| Pack | BPE tokens/KB | x (frozen BPE tokens / units) | bytes/unit | OOV positions (unit never seen in training) | seen <5x | lossless |',flush=True)
tot_b=0;tot_bpe=0;tot_u=0
for p,ids_ in te_ids.items():
    ds=te_by[p]; nb=sum(len(d.encode()) for d in ds); bpe=sum(len(e.ids) for e in tk.encode_batch(ds))
    cur=ids_
    for sel,ids in allsel: cur=apply(cur,sel,ids)
    pos=cur[cur!=0]; n=len(pos)
    oov=100*float((fr[pos]==0).sum())/n; lt5=100*float((fr[pos]<5).sum())/n
    out=[];buf=[]
    for i in cur:
        if i==0: out.append(''.join(buf)); buf=[]
        else: buf.append(strs[i])
    out.append(''.join(buf)); out=out[1:]
    ok=sum(1 for x,y in zip(out,ds) if x==y)
    tot_b+=nb;tot_bpe+=bpe;tot_u+=n
    print(f'| {p} | {1000*bpe/nb:.0f} | {bpe/n:.2f} | {nb/n:.1f} | {oov:.1f}% | {lt5:.1f}% | {ok}/{len(ds)} |',flush=True)
print(f'ALL | x={tot_bpe/tot_u:.2f} bytes/unit {tot_b/tot_u:.1f} dictionary entries (train count>=1): {(fr>=1).sum()} (count>=5: {(fr>=5).sum()})',flush=True)
