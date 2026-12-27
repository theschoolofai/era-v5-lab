"""p1536 token cost of native-script vs rule-based romanised Indic text.
Input: G5 held-out v1 (teams/05-architecture/heldout_v1/data/heldout_v1.jsonl, FineWeb-2 test splits + C4 en val).
Romanisation: indic_transliteration sanscript -> ISO 15919 (exact, with diacritics), then an ASCII fold
(NFD, drop combining marks) as a rough stand-in for how people type. Words = whitespace-split, same text."""
import json, sys, unicodedata, collections, hashlib
from tokenizers import Tokenizer
from indic_transliteration import sanscript as S
import indic_transliteration
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('heldout'); ap.add_argument('tokjson'); ap.add_argument('out')
ap.add_argument('--extra',action='append',default=[],help='LABEL=path.jsonl with {"lang","text"} per line; adds slice LABEL')
A=ap.parse_args(); heldout,tokjson,out=A.heldout,A.tokjson,A.out
tok = Tokenizer.from_file(tokjson)
SCRIPT = {'sa':S.DEVANAGARI,'hi':S.DEVANAGARI,'mr':S.DEVANAGARI,'bn':S.BENGALI,'as':S.BENGALI,'gu':S.GUJARATI,'pa':S.GURMUKHI,
          'kn':S.KANNADA,'ml':S.MALAYALAM,'or':S.ORIYA,'ta':S.TAMIL,'te':S.TELUGU}
FIX={'\u0D7A':'ṇ','\u0D7B':'n','\u0D7C':'r','\u0D7D':'l','\u0D7E':'ḷ','\u0D7F':'k','\u0D57':'au','\u0B71':'w','\u09F1':'w','\u09F0':'r','\u093C':''}
def iso_(t,sc):
    x=S.transliterate(t,sc,S.ISO)
    for a,b in FIX.items(): x=x.replace(a,b)
    return x
def fold(s):
    return unicodedata.normalize('NFC',''.join(c for c in unicodedata.normalize('NFD',s) if not unicodedata.combining(c)))
def indic_chars(s): return sum(1 for c in s if 0x0900<=ord(c)<=0x0DFF and c not in '\u0964\u0965\u09F7')  # dandas/currency-numerator are punctuation
docs=collections.defaultdict(list)
for l in open(heldout,encoding='utf-8'):
    d=json.loads(l); p=d['id'].rsplit('-',1)[0]
    if p.startswith('fw2-'): docs[p.split('-')[1]].append(d['text'])
    elif p=='c4-val': docs['en'].append(d['text'])
extra_meta={}
for spec in A.extra:
    label,path=spec.split('=',1); n=0
    for l in open(path,encoding='utf-8'):
        d=json.loads(l); docs[label].append(d['text']); n+=1
    extra_meta[label]={'path':path.rsplit('/',1)[-1],'sha256':hashlib.sha256(open(path,'rb').read()).hexdigest(),'docs':n}
LANG_OF=lambda k: k.split(':')[0]
def ntok(texts): return sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False))
def nwords(texts): return sum(len(t.split()) for t in texts)
def nbytes(texts): return sum(len(t.encode()) for t in texts)
res={}
for lang,texts in docs.items():
    r={'docs':len(texts),'words':nwords(texts),'bytes':nbytes(texts),'tokens':ntok(texts)}
    r['tok_per_word']=r['tokens']/r['words']
    if LANG_OF(lang) in SCRIPT:
        iso=[iso_(t,SCRIPT[LANG_OF(lang)]) for t in texts]
        asc=[fold(t) for t in iso]
        assert nwords(iso)==r['words'] and nwords(asc)==r['words']
        for k,tt in (('iso15919',iso),('ascii',asc)):
            r[k+'_tokens']=ntok(tt); r[k+'_tok_per_word']=r[k+'_tokens']/r['words']
            r[k+'_ratio_vs_native']=r[k+'_tokens']/r['tokens']; r[k+'_bytes']=nbytes(tt)
        r['indic_chars_left_after_iso']=sum(indic_chars(t) for t in iso)
        r['indic_chars_native']=sum(indic_chars(t) for t in texts)
    res[lang]=r
meta={'heldout_sha256':hashlib.sha256(open(heldout,'rb').read()).hexdigest(),
      'tokenizer_sha256':hashlib.sha256(open(tokjson,'rb').read()).hexdigest(),
      'indic_transliteration':__import__('importlib.metadata').metadata.version('indic_transliteration'),
      'tokenizers':__import__('tokenizers').__version__,'words':'whitespace split','special_tokens':False,'extra':extra_meta}
json.dump({'meta':meta,'results':res},open(out,'w'),ensure_ascii=False,indent=1)
print(json.dumps(meta))
print('lang docs words native_tpw iso_tpw ascii_tpw iso_x ascii_x indic_left/native')
for l in ['en','hi','mr','bn','gu','pa','or','kn','te','ta','ml','as']+[k for k in res if ':' in k]:
    r=res[l]
    if l=='en': print(l,r['docs'],r['words'],round(r['tok_per_word'],3)); continue
    print(l,r['docs'],r['words'],round(r['tok_per_word'],3),round(r['iso15919_tok_per_word'],3),round(r['ascii_tok_per_word'],3),
          round(r['iso15919_ratio_vs_native'],2),round(r['ascii_ratio_vs_native'],2),f"{r['indic_chars_left_after_iso']}/{r['indic_chars_native']}")
