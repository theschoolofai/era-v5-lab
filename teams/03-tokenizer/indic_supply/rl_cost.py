import json,sys,collections,statistics,hashlib
from tokenizers import Tokenizer
items,tokjson,yaml_path,out=sys.argv[1:5]
tok=Tokenizer.from_file(tokjson)
by=collections.defaultdict(list); tpl=collections.defaultdict(set); elig=collections.Counter()
rows=[json.loads(l) for l in open(items,encoding='utf-8')]
encs=tok.encode_batch([r['prompt'] for r in rows],add_special_tokens=False)
for r,e in zip(rows,encs):
    L=r['language']; by[L].append((len(e.ids),len(r['prompt'].encode()),r.get('eligibility')))
    tpl[L].add(r.get('template') or r['id'].rsplit('-',1)[0])
res={}
for L,v in sorted(by.items()):
    t=[a for a,_,_ in v]; b=[x for _,x,_ in v]
    res[L]={'templates':len(tpl[L]),'items':len(v),'train_items':sum(1 for *_,g in v if g=='train'),
            'prompt_tokens_mean':statistics.mean(t),'prompt_tokens_median':statistics.median(t),
            'prompt_tokens_min':min(t),'prompt_tokens_max':max(t),'bytes_per_token':sum(b)/sum(t)}
meta={'items_sha256':hashlib.sha256(open(items,'rb').read()).hexdigest(),'templates_sha256':hashlib.sha256(open(yaml_path,'rb').read()).hexdigest(),
      'tokenizer_sha256':hashlib.sha256(open(tokjson,'rb').read()).hexdigest(),'generate':'--per-template 200 --seed 1234 --allow-fewer'}
json.dump({'meta':meta,'results':res},open(out,'w'),ensure_ascii=False,indent=1)
print(meta); [print(L,r) for L,r in res.items()]
print(collections.Counter(r.get('eligibility') for r in rows))
