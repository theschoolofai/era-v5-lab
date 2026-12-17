"""Export the unit-encoder tables for the Rust encoder (same sources and rules as unit_encode_topk.py). usage: dump_tables.py OUTDIR [TOPK]"""
import sys, os, json, numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.environ["V5_SRC"])
from v5.data.tokenizer_p1536 import token_bytes as _tb
TOKP = os.environ["TOKENIZER_P1536"]
TBP = _tb(TOKP); NG = len(TBP)
OUT = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 1000000
os.makedirs(OUT, exist_ok=True)
SRC = os.environ["SRC"]; spec = json.load(open(SRC + '/spec.json'))
strs = {}
for line in open(SRC + '/units_full.tsv', encoding='utf8'):
    i, s = line.rstrip('\n').split('\t', 1); strs[int(i)] = json.loads(s)
z = np.load(SRC + '/merges.npz'); R = spec['merge_rounds']; rounds = [(z[f'sel{j}'], z[f'ids{j}']) for j in range(R)]
NTR = int(open(SRC + '/n_train_atoms.txt').read()); maxid = max(strs)
left = np.zeros(maxid + 1, np.int64); right = np.zeros(maxid + 1, np.int64)
for sel, ids in rounds: left[ids] = sel >> 24; right[ids] = sel & ((1 << 24) - 1)
atom_id = {}
for i, s in strs.items():
    if left[i] == 0 and i <= NTR: atom_id.setdefault(s, i)
cnt = {}
for line in open(SRC + "/units.tsv", encoding="utf8"):
    i_, c_, _s = line.rstrip("\n").split("\t", 2); cnt[int(i_)] = int(c_)
top = sorted(cnt, key=lambda i: -cnt[i])[:K]; allids = sorted(top); pos_of = {i: k for k, i in enumerate(allids)}
rowpos = np.full(maxid + 1, 0xFFFFFFFF, np.uint64)
for i, k in pos_of.items(): rowpos[i] = NG + k
TB = list(TBP) + [strs[i].encode('utf-8', errors='surrogateescape') for i in allids]
LEN = np.array([len(b) if b else 1 for b in TB]); ORDER = np.argsort(LEN, kind='stable'); INV = np.empty(len(TB), np.int64); INV[ORDER] = np.arange(len(TB))
left.astype(np.uint32).tofile(OUT + '/left.u32'); right.astype(np.uint32).tofile(OUT + '/right.u32')
rowpos.astype(np.uint32).tofile(OUT + '/rowpos.u32'); INV.astype(np.uint32).tofile(OUT + '/inv.u32')
with open(OUT + '/rules.u32', 'wb') as f:
    for r, (sel, ids) in enumerate(rounds):
        a = (sel >> 24).astype(np.uint32); b = (sel & ((1 << 24) - 1)).astype(np.uint32)
        np.stack([np.full(len(sel), r, np.uint32), a, b, ids.astype(np.uint32)], 1).tofile(f)
import struct
with open(OUT + '/atoms.bin', 'wb') as f:
    for s, i in atom_id.items():
        b = s.encode('utf-8', errors='surrogateescape'); f.write(struct.pack('<II', i, len(b))); f.write(b)
json.dump({"NG": NG, "maxid": maxid, "V": len(TB), "rounds": R, "n_atoms": len(atom_id), "n_rules": int(sum(len(s) for s, _ in rounds)), "K": K, "cap": spec["cap_bytes"], "t_long": 24, "atom_regex": spec["atom_regex"]}, open(OUT + '/meta.json', 'w'), indent=1)
import pickle
TBS = [TB[i] if TB[i] else b'\x00' for i in ORDER]
pickle.dump(TBS, open(OUT + '/units_bytes.pkl', 'wb'))
print("dumped", len(atom_id), "atoms", sum(len(s) for s, _ in rounds), "rules, V", len(TB), "maxid", maxid)
