"""Check of the plain byte table and the tokenizer.json export against the two loaders (KE2, 6 Dec 2026).
usage: check_exports.py BYTE_TABLE_DIR EXPORT_DIR TEAM5_RAW_VOCAB_PY TEAM4_SRC_DIR
  BYTE_TABLE_DIR   output of export_byte_table.py        EXPORT_DIR  output of export_tokenizer_json.py (tokenizer.json, duplicate_rows.tsv)
  TEAM5_RAW_VOCAB_PY  path of teams/05-architecture/harness/week2/raw_vocab.py      TEAM4_SRC_DIR  path of teams/04-ke2/src (holds the ke2 package)
Every id that has its own entry in tokenizer.json is renumbered 0..n-1 (the loaders need a hole-free id space), run through the REAL loader code of Team 5 (raw_token_bytes) and Team 4 (ke2.tokenizer.raw_bytes_for_id)
and compared with the byte table. Duplicate rows are not in the json by design; the check confirms the list equals the repeats found in the byte table."""
import importlib.util, json, os, sys
from types import SimpleNamespace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_byte_table import load_byte_table

tdir, edir, t5, t4src = sys.argv[1:5]
rows = load_byte_table(tdir); V = len(rows)
d = json.load(open(os.path.join(edir, "tokenizer.json"), encoding="utf8"))
id2piece = {i: p for p, i in d["model"]["vocab"].items()}; added = {a["id"]: a["content"] for a in d["added_tokens"]}
listed = {}
for line in list(open(os.path.join(edir, "duplicate_rows.tsv")))[1:]:
    i, j = map(int, line.split("\t")); listed[i] = j
first = {}; repeats = {}
for i, b in enumerate(rows):
    if b in first: repeats[i] = first[b]
    else: first[b] = i
assert listed == repeats, "duplicate_rows.tsv differs from the repeats in the byte table"
D = [i for i in range(V) if i not in repeats]
missing = [i for i in D if i not in id2piece and i not in added]
assert not missing, f"{len(missing)} distinct ids have no entry, first {missing[:5]}"
# Team 5, real function on a renumbered spec
sp = importlib.util.spec_from_file_location("raw_vocab", t5); rv = importlib.util.module_from_spec(sp); sp.loader.exec_module(rv)
vocab2, added2 = {}, []
for k, i in enumerate(D):
    if i in added: added2.append({"id": k, "content": added[i]})
    else: vocab2[id2piece[i]] = k
got5 = rv.raw_token_bytes({"model": {"vocab": vocab2}, "added_tokens": added2}, len(D))
bad5 = [D[k] for k in range(len(D)) if got5[k] != rows[D[k]]]
# Team 4, real function on the same entries
sys.path.insert(0, t4src)
from ke2 import tokenizer as k4
tb = SimpleNamespace(added={i: {"content": c} for i, c in added.items()}, id_to_piece=id2piece)
bad4 = [i for i in D if k4.raw_bytes_for_id(tb, i) != rows[i]]
forced = [rows[i] for i in range(1131072, 1131084)] if V > 1131084 else []
print(f"byte table rows {V}; ids with their own entry in tokenizer.json {len(D)}; duplicate rows listed by design {len(listed)} (equal to the repeats in the byte table)")
print(f"mismatches against Team 5 raw_token_bytes: {len(bad5)}; against Team 4 raw_bytes_for_id: {len(bad4)}")
print("forced rows, bytes and lengths:", [(r.decode(), len(r)) for r in forced])
try:
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(os.path.join(edir, "tokenizer.json")); hv = t.get_vocab(with_added_tokens=True)
    id_bad = [i for i in D if i in id2piece and hv.get(id2piece[i]) != i]
    print("Hugging Face tokenizers loads the file; vocab size (with added)", t.get_vocab_size(), "; ids that differ between the file and the library:", len(id_bad), id_bad[:5])
    fz = [(i, id2piece.get(i), hv.get(id2piece.get(i))) for i in range(1131072, 1131084) if i in id2piece]; print("forced rows with their own entry (id, piece, library id):", fz)
    if id_bad: bad5 = bad5 + id_bad
except Exception as e:
    print("Hugging Face tokenizers did not load the file:", type(e).__name__, str(e)[:120])
sys.exit(1 if (bad5 or bad4) else 0)
