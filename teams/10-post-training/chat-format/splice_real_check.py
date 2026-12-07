import sys,os
sys.path.insert(0,os.path.expanduser('~/e2e/work_v14/teams/10-post-training/chat-format'))
sys.path.insert(0,os.path.expanduser('~/e2e/work_v14/teams/01-data-a/pipeline'))
import numpy as np
from tokenize_stage import Dictionary, UnitTokenizer
from splice_encode import ChatSplicer, load_marker_ids
D=os.path.expanduser('~/e2e/work/out/top1m/top1m-v5p-top1m-indic3-forced6-2026-12-06')
d=Dictionary(D,verify=False)
tok=UnitTokenizer(d,threads=2,binary=os.path.expanduser('~/e2e/work/supertok_enc'),eos=False,rt_check=True)
mk=load_marker_ids(D+'/tokenizer_p1536.json')
print({k:v for k,v in list(mk.items())[:6]})
sp=ChatSplicer(lambda ts:[x.ids for x in tok.encode_batch(list(ts))],mk,decode_rows=tok.decode)
chats=["<|im_start|>user\nनमस्ते, 2+2 क्या है?<|im_end|>\n<|im_start|>assistant\n<|think|>2+2=4<|/think|>उत्तर 4 है।<|im_end|><|endoftext|>",
"<|im_start|>assistant\n<|tool_call|>{\"name\":\"add\",\"a\":1}<|/tool_call|><|im_end|>\n<|im_start|>tool\n<|tool_result|>2<|/tool_result|><|im_end|>",
"<|repo_name|>x<|file_sep|>a.py\n<|fim_prefix|>def f():\n<|fim_suffix|>\n<|fim_middle|>    return 1<|fim_pad|>"]
ok=True
for c in chats:
    ids=sp.encode(c); back=sp.decode(ids)
    n_mark=sum(1 for i in ids if int(i) in set(mk.values()))
    exp=sum(c.count(m) for m in mk)
    print(len(ids),n_mark,exp,back==c)
    ok&=(back==c and n_mark==exp)
print("ALL OK" if ok else "FAIL")
