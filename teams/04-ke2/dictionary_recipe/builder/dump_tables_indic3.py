"""Variant dictionary tables: production top-1M + Indic extra rows appended AFTER the 12 forced rows (all old ids stay). Option B id space (identity inv, units_bytes in dictionary order).
Rule (KE2 5 Dec 2026): seven scripts (Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam) raised to a floor of FLOOR kept rows each, chosen by training count among the units that exist and are not kept;
Devanagari +DEV and Bengali-Assamese +BEN rows by training count. usage: dump_tables_indic2.py OUTDIR"""
import sys, os, json, time, collections, struct, pickle, numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.environ["V5_SRC"])
from v5.data.tokenizer_p1536 import token_bytes as _tb
T0 = time.time()
TOKP = os.environ["TOKENIZER_P1536"]; TBP = _tb(TOKP); NG = len(TBP)
OUT = sys.argv[1]; K = 1000000; FLOOR = int(os.environ.get("FLOOR", 20000)); DEV = int(os.environ.get("DEV", 10000)); BEN = int(os.environ.get("BEN", 4000))
os.makedirs(OUT, exist_ok=True)
SRC = os.environ["SRC"]; spec = json.load(open(SRC + "/spec.json"))
strs = {}
for line in open(SRC + "/units_full.tsv", encoding="utf8"):
    i, s = line.rstrip("\n").split("\t", 1); strs[int(i)] = json.loads(s)
z = np.load(SRC + "/merges.npz"); R = spec["merge_rounds"]; rounds = [(z[f"sel{j}"], z[f"ids{j}"]) for j in range(R)]
NTR = int(open(SRC + "/n_train_atoms.txt").read()); maxid = max(strs)
FORCE = ["EMAIL", "PHONE", "ADDRESS", "NAME", "ID", "SECRET"]
FS = [f"<{n}>" for n in FORCE] + [f" <{n}>" for n in FORCE]
maxid0 = maxid; FID = {}
for j, t in enumerate(FS): strs[maxid0 + 1 + j] = t; FID[maxid0 + 1 + j] = t
maxid = maxid0 + len(FS)
left = np.zeros(maxid + 1, np.int64); right = np.zeros(maxid + 1, np.int64)
for sel, ids in rounds: left[ids] = sel >> 24; right[ids] = sel & ((1 << 24) - 1)
atom_id = {}
for i, s in strs.items():
    if i in FID: atom_id[s] = i
    elif left[i] == 0 and i <= NTR: atom_id.setdefault(s, i)
cnt = {}
for line in open(SRC + "/units.tsv", encoding="utf8"):
    i_, c_, _s = line.rstrip("\n").split("\t", 2); cnt[int(i_)] = int(c_)
top = sorted(cnt, key=lambda i: -cnt[i])[:K]; topset = set(top)
print("loaded", int(time.time() - T0), "s", flush=True)
RANGES = [("Devanagari", 0x0900, 0x097F), ("Bengali/Assamese", 0x0980, 0x09FF), ("Gurmukhi", 0x0A00, 0x0A7F), ("Gujarati", 0x0A80, 0x0AFF), ("Odia", 0x0B00, 0x0B7F), ("Tamil", 0x0B80, 0x0BFF), ("Telugu", 0x0C00, 0x0C7F), ("Kannada", 0x0C80, 0x0CFF), ("Malayalam", 0x0D00, 0x0D7F)]
def script_of(s):
    c = collections.Counter()
    for ch in s:
        o = ord(ch)
        for n, a, b in RANGES:
            if a <= o <= b: c[n] += 1; break
    return c.most_common(1)[0][0] if c else None
sc = {i: script_of(s) for i, s in strs.items() if i not in FID}
kept_by = collections.Counter(sc[i] for i in top if sc.get(i))
cands = sorted((i for i in sc if sc[i] and i not in topset and cnt.get(i, 0) > 0 and len(strs[i].encode("utf-8", errors="surrogateescape")) <= 32), key=lambda i: -cnt[i])
by = collections.defaultdict(list)
for i in cands: by[sc[i]].append(i)
want = {}
for n, _, _ in RANGES:
    want[n] = DEV if n == "Devanagari" else BEN if n == "Bengali/Assamese" else max(0, FLOOR - kept_by[n])
extra = []
for n, w in want.items(): extra += by[n][:w]
extra = sorted(extra)
assert len(set(extra)) == len(extra) and not (set(extra) & topset)
print("kept by script", dict(kept_by), "rows added by script", {n: min(w, len(by[n])) for n, w in want.items()}, "total", len(extra), flush=True)
json.dump({"floor": FLOOR, "dev": DEV, "ben": BEN, "kept_by_script": dict(kept_by), "rows_added": {n: min(w, len(by[n])) for n, w in want.items()}, "total_added": len(extra)}, open(OUT + "/variant_rule.json", "w"), indent=1)
allids = sorted(top) + sorted(FID) + extra; pos_of = {i: k for k, i in enumerate(allids)}
rowpos = np.full(maxid + 1, 0xFFFFFFFF, np.uint64)
for i, k in pos_of.items(): rowpos[i] = NG + k
TB = list(TBP) + [strs[i].encode("utf-8", errors="surrogateescape") for i in allids]
# extra rows: bytes must be new and 1..32 long
seen = set(); dup = 0
for b in TB: 
    if b in seen: dup += 1
    seen.add(b)
print("duplicate byte strings among all rows (production has the same p1536/unit overlap, see note):", dup, flush=True)
INV = np.arange(len(TB), dtype=np.uint32)
left.astype(np.uint32).tofile(OUT + "/left.u32"); right.astype(np.uint32).tofile(OUT + "/right.u32")
rowpos.astype(np.uint32).tofile(OUT + "/rowpos.u32"); INV.tofile(OUT + "/inv.u32")
with open(OUT + "/rules.u32", "wb") as f:
    for r, (sel, ids) in enumerate(rounds):
        a = (sel >> 24).astype(np.uint32); b = (sel & ((1 << 24) - 1)).astype(np.uint32)
        np.stack([np.full(len(sel), r, np.uint32), a, b, ids.astype(np.uint32)], 1).tofile(f)
with open(OUT + "/atoms.bin", "wb") as f:
    for s, i in atom_id.items():
        b = s.encode("utf-8", errors="surrogateescape"); f.write(struct.pack("<II", i, len(b))); f.write(b)
json.dump({"NG": NG, "maxid": maxid, "V": len(TB), "rounds": R, "n_atoms": len(atom_id), "n_rules": int(sum(len(s) for s, _ in rounds)), "K": K, "cap": spec["cap_bytes"], "t_long": 24, "atom_regex": spec["atom_regex"], "forced": FS}, open(OUT + "/meta.json", "w"), indent=1)
TBS = [b if b else b"\x00" for b in TB]
pickle.dump(TBS, open(OUT + "/units_bytes.pkl", "wb"))
print("dumped V", len(TB), "extra rows", len(extra), "lens", min(len(b) for b in TB[NG:]), max(len(b) for b in TB[NG:]), "sec", int(time.time() - T0), flush=True)
