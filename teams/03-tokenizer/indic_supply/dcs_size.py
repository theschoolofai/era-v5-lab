"""p1536 size of ambuda-org/dcs (DCS, CC-BY 4.0): first column (SLP1 word forms, sandhi split) -> Devanagari,
words joined by spaces, one line per DCS sentence id."""
import sys,glob,os,json
from tokenizers import Tokenizer
from indic_transliteration import sanscript as S
tok=Tokenizer.from_file(sys.argv[2])
res={}; T=W=B=0
for f in sorted(glob.glob(os.path.join(sys.argv[1],'*.txt'))):
    sents=[];cur=[]
    for l in open(f,encoding='utf-8'):
        l=l.rstrip('\n')
        if l.startswith('#'): continue
        if not l.strip():
            if cur: sents.append(' '.join(cur)); cur=[]
            continue
        cur.append(l.split('\t')[0])
    if cur: sents.append(' '.join(cur))
    deva=[S.transliterate(s,S.SLP1,S.DEVANAGARI) for s in sents]
    t=sum(len(e.ids) for e in tok.encode_batch(deva,add_special_tokens=False))
    w=sum(len(s.split()) for s in deva); b=sum(len(s.encode()) for s in deva)
    res[os.path.basename(f)]={'sentences':len(sents),'words':w,'bytes':b,'tokens':t}; T+=t;W+=w;B+=b
res['_total']={'words':W,'bytes':B,'tokens':T}
json.dump(res,open(sys.argv[3],'w'),indent=1); print(json.dumps(res['_total']), res['mahabharatam.txt'], res['ramayanam.txt'])
print(deva[0][:120] if deva else '')
