"""Build the screen's training text (the #892 screen's file): the first 10,000 documents of the sample-v0 shard
en-fineweb-edu-train-000000, decoded with the frozen p1536 tokenizer and checked to re-encode to the same tokens.
    python make_train_data.py --shard <shard prefix, without .bin/.idx.npy> --tokenizer <tokenizer.json> --out <train.jsonl>
The shard and the tokenizer are Team 1 / Team 3 artifacts that are not in this repository."""
import argparse, json, numpy as np
from tokenizers import Tokenizer
ap = argparse.ArgumentParser()
ap.add_argument("--shard", required=True, help="shard path without the .bin / .idx.npy suffix")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--docs", type=int, default=10000)
ap.add_argument("--eos", type=int, default=130822)
a = ap.parse_args()
tok = Tokenizer.from_file(a.tokenizer)
idx = np.load(a.shard + ".idx.npy"); b = np.memmap(a.shard + ".bin", dtype=np.uint32, mode="r")
hdr = len(b) - int(idx[-1]); print("header words", hdr)
EOS = a.eos
out = open(a.out, "w", encoding="utf8")
tot = 0; same = 0; checked = 0; first_bad = []
for d in range(a.docs):
    ids = b[hdr + idx[d]:hdr + idx[d + 1]].tolist()
    if ids and ids[-1] == EOS: ids = ids[:-1]
    elif d < 3: print("doc", d, "no trailing EOS", ids[-3:])
    text = tok.decode(ids, skip_special_tokens=False)
    tot += len(ids)
    if d < 200 or d % 100 == 0:
        checked += 1
        re = tok.encode(text, add_special_tokens=False).ids
        if re == ids: same += 1
        elif len(first_bad) < 3: first_bad.append((d, len(ids), len(re)))
    out.write(json.dumps({"id": "fwedu-%06d" % d, "text": text}, ensure_ascii=False) + "\n")
out.close()
print("tokens (no EOS)", tot, "re-encode identical", same, "/", checked, first_bad)
