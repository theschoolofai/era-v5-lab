"""MIXED-TEXT version (train.txt / val.txt of the 900 MB mix, held-out = last 5% of each pack). FULL-dictionary unit encoder (v4 300-round dictionary, 8,341,653 strings) for the equal-compute test, no top-K cap.
Rule = eval_v3.py mode v3 (one deterministic rule): NFC+chillu normalizer of p1536 -> property regex atoms -> an atom seen in training (id <= n_train_atoms) and <= T_LONG bytes
(or non-Indic) stays one atom; an unseen or long Indic atom -> aksharas; any other unseen atom -> its p1536 tokens -> merge rounds in order.
Vocabulary = p1536 tokens (ids 0..NG-1, fallback) + all dictionary strings, stable-sorted by byte length (same layout as E1).
usage: python unit_encode_full.py OUTDIR [NBYTES_LIMIT]"""
import sys, os, json, pickle, time, unicodedata, numpy as np, regex
from tokenizers import Tokenizer
from multiprocessing import Pool
TOKP = os.environ["TOKENIZER_P1536"]; TOKZ = Tokenizer.from_file(TOKP); NORM = TOKZ.normalizer
sys.path.insert(0, os.environ["V5_SRC"])
from v5.data.tokenizer_p1536 import token_bytes as _tb
TBP = _tb(TOKP); NG = len(TBP)
OUT = sys.argv[1]; FILES = sys.argv[2:]   # usage: unit_encode_forced_ref.py OUTDIR TEXT1 [TEXT2 ...] (env SRC_DIR, FORCE)
SRC = os.environ["SRC_DIR"]; DATA = os.environ["DATA_DIR"]
spec = json.load(open(SRC + '/spec.json')); CAP = spec['cap_bytes']; T_LONG = 24
PAT = regex.compile(spec['atom_regex'])
def _blen(c): return len(c.encode())
def _ok(s, k): c = s[k]; p = s[k - 1]; return not (unicodedata.category(c).startswith('M') or c in '‌‍' or unicodedata.combining(p) == 9)
def split_cap(s):
    if len(s.encode()) <= CAP: return [s]
    out = []; i = 0; n = len(s)
    while i < n:
        j = i; b = 0
        while j < n and b + _blen(s[j]) <= CAP: b += _blen(s[j]); j += 1
        if j >= n: out.append(s[i:]); break
        k = j
        while k > i + 1 and not _ok(s, k): k -= 1
        if not (k > i and _ok(s, k)): k = j
        out.append(s[i:k]); i = k
    return out
def aksharas(s):
    out = []; cur = ''
    for ch in s:
        if cur and not (unicodedata.category(ch).startswith('M') or ch in '‌‍' or unicodedata.combining(cur[-1]) == 9): out.append(cur); cur = ch
        else: cur += ch
    if cur: out.append(cur)
    if len(out) > 1 and out[0] == ' ': out = [' ' + out[1]] + out[2:]
    return out
def indic(s): return any(0x0900 <= ord(c) <= 0x0DFF for c in s)
def apply(arr, sel, ids):
    key = (arr[:-1] << 24) | arr[1:]
    pos = np.searchsorted(sel, key); pos[pos >= len(sel)] = 0
    cand = (sel[pos] == key) & (arr[:-1] != 0) & (arr[1:] != 0)
    if not cand.any(): return arr
    idx = np.flatnonzero(cand); starts = np.r_[True, np.diff(idx) != 1]
    runid = np.cumsum(starts) - 1; first = idx[starts]; off = idx - first[runid]
    chosen = idx[off % 2 == 0]; new = arr.copy(); new[chosen] = ids[pos[chosen]]
    keep = np.ones(len(arr), bool); keep[chosen + 1] = False
    return new[keep]
t0 = time.time()
strs = {}
for line in open(SRC + '/units_full.tsv', encoding='utf8'):
    i, s = line.rstrip('\n').split('\t', 1); strs[int(i)] = json.loads(s)
z = np.load(SRC + '/merges.npz'); R = spec['merge_rounds']; rounds = [(z[f'sel{j}'], z[f'ids{j}']) for j in range(R)]
NTR = int(open(SRC + '/n_train_atoms.txt').read())
maxid = max(strs)
FORCE = [x for x in os.environ.get('FORCE', '').split(',') if x]
FS = [f'<{n}>' for n in FORCE] + [f' <{n}>' for n in FORCE]
FID = {maxid + 1 + j: t for j, t in enumerate(FS)}; maxid += len(FS)
for i, t in FID.items(): strs[i] = t
PATF = regex.compile(' ?<(?:' + '|'.join(FORCE) + ')>') if FORCE else None
left = np.zeros(maxid + 1, np.int64)
for sel, ids in rounds: left[ids] = sel >> 24
atom_id = {}
for i, s in strs.items():
    if i in FID: atom_id[s] = i
    elif left[i] == 0 and i <= NTR: atom_id.setdefault(s, i)
K = int(os.environ.get("TOPK", "1000000"))
cnt = {}
for line in open(SRC + "/units.tsv", encoding="utf8"):
    i_, c_, _s = line.rstrip("\n").split("\t", 2); cnt[int(i_)] = int(c_)
right = np.zeros(maxid + 1, np.int64)
for sel, ids in rounds: right[ids] = sel & ((1 << 24) - 1)
top = sorted(cnt, key=lambda i: -cnt[i])[:K]; allids = sorted(top) + sorted(FID); pos_of = {i: k for k, i in enumerate(allids)}
print("kept", len(allids), "min count kept", min(cnt.get(i, 0) for i in allids), flush=True)
_memo = {}
def expand(i):
    r = _memo.get(i)
    if r is not None: return r
    if i in pos_of: r = (NG + pos_of[i],)
    elif left[i] != 0: r = expand(int(left[i])) + expand(int(right[i]))
    else: r = tuple(TOKZ.encode(strs[i], add_special_tokens=False).ids)       # atom not kept: p1536 pieces
    _memo[i] = r; return r       # dictionary id -> row in the vocabulary after the NG base tokens
print('loaded', len(strs), 'strings; train atoms', len(atom_id), 'sec', int(time.time() - t0), flush=True)
def pieces_of(atom):
    if atom in atom_id and (len(atom.encode()) <= T_LONG or not indic(atom)): return [atom]
    if indic(atom): return aksharas(atom)
    return split_cap(atom) if atom in atom_id else None
def enc_chunk(text):
    ids = [0]; fb = {}
    nt = NORM.normalize_str(text)
    atoms_ = []
    if PATF is None: atoms_ = PAT.findall(nt)
    else:
        prev = 0
        for fm in PATF.finditer(nt):
            atoms_ += PAT.findall(nt[prev:fm.start()]); atoms_.append(fm.group()); prev = fm.end()
        atoms_ += PAT.findall(nt[prev:])
    for a in atoms_:
        ps = pieces_of(a)
        if ps is None: ps = [a]
        for p in ps:
            i = atom_id.get(p)
            if i is None:
                i = fb.get(p)
                if i is None: i = maxid + 1 + len(fb); fb[p] = i
            ids.append(i)
    arr = np.array(ids, dtype=np.int64)
    for sel, idv in rounds: arr = apply(arr, sel, idv)
    inv = {v: k for k, v in fb.items()}; out = []
    for i in arr[1:].tolist():
        if i > maxid: out.extend(TOKZ.encode(inv[i], add_special_tokens=False).ids)        # p1536 base tokens (ids 0..NG-1)
        else: out.extend(expand(i))
    return np.array(out, dtype=np.uint32)
TB = list(TBP) + [strs[i].encode('utf-8', errors='surrogateescape') for i in allids]
def chunks(buf, target=2_000_000):
    pos = 0; n = len(buf)
    while pos < n:
        end = min(n, pos + target)
        if end < n:
            j = buf.find(b' ', end); end = n if j < 0 else j
        yield buf[pos:end]; pos = end
LEN = np.array([len(b) if b else 1 for b in TB]); ORDER = np.argsort(LEN, kind='stable'); INV = np.empty(len(TB), np.int64); INV[ORDER] = np.arange(len(TB))
TBS = [TB[i] if TB[i] else b'\x00' for i in ORDER]
def run(split, txt):
    buf = open(txt, "rb").read()
    texts = [c.decode("utf-8", errors="surrogateescape") for c in chunks(buf)]
    t1 = time.time()
    with Pool(int(os.environ.get("NP", "8"))) as p: parts = p.map(enc_chunk, texts, chunksize=1)
    ids = np.concatenate(parts)
    u, c = np.unique(ids, return_counts=True); nb = int(sum(len(TB[i]) * k for i, k in zip(u, c)))
    ids = INV[ids].astype(np.uint32); ids.tofile(f"{OUT}/{split}.bin")
    print(split, "bytes in", len(buf), "bytes out", nb, "unit positions", len(ids), "bytes/unit %.2f" % (nb / len(ids)), "distinct rows", len(u), "sec", int(time.time() - t1), flush=True)
    return len(buf), nb
os.makedirs(OUT, exist_ok=True)
for f in FILES: run(os.path.basename(f).rsplit('.', 1)[0], f)
pickle.dump(TBS, open(OUT + '/units_bytes.pkl', 'wb'))
print('done', int(time.time() - t0), flush=True)
