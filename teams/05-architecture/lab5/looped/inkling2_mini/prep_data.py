#!/usr/bin/env python3
"""Select a fixed per-slice subset of heldout_v1 (docs in file order, about --bytes-per-slice UTF-8 bytes per slice)
and write it as TSV lines '<slice>\\t<id>\\t<hex utf8 text>' for the nll tool. Also writes a manifest json (ids, bytes, sha256).
The TSV holds held-out text: keep it outside the repository (it is an input of the runs, not a result)."""
import argparse, collections, hashlib, json, os
from pathlib import Path
D = Path(__file__).resolve().parents[3] / "heldout_v1" / "data"   # teams/05-architecture/heldout_v1/data
ap = argparse.ArgumentParser()
ap.add_argument("--heldout", default=str(D / "heldout_v1.jsonl"))
ap.add_argument("--sources", default=str(D / "heldout_v1_sources.jsonl"))
ap.add_argument("--bytes-per-slice", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--slices", default="", help="comma list to restrict (default all)")
a = ap.parse_args()
src = {}
for l in open(a.sources):
    r = json.loads(l); src[r["id"]] = r["slice"]
order = []; per = collections.OrderedDict(); tot = collections.Counter()
want = set(a.slices.split(",")) if a.slices else None
rows = []
for l in open(a.heldout):
    r = json.loads(l); s = src[r["id"]]
    if want and s not in want: continue
    b = len(r["text"].encode())
    if tot[s] + b > a.bytes_per_slice:
        continue  # skip docs that would overshoot the byte budget (even the first); later (shorter) docs may still fit; file order is preserved
    tot[s] += b
    rows.append((s, r["id"], r["text"], b))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    for s, i, t, b in rows: f.write(f"{s}\t{i}\t{t.encode().hex()}\n")
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
man = dict(bytes_per_slice_target=a.bytes_per_slice, n_docs=len(rows), heldout_sha256=sha(a.heldout), sources_sha256=sha(a.sources),
           slices={s: dict(docs=sum(1 for r in rows if r[0] == s), bytes=tot[s]) for s in tot},
           ids=[r[1] for r in rows], tsv_sha256=hashlib.sha256(open(a.out, "rb").read()).hexdigest())
json.dump(man, open(a.manifest, "w"), indent=1)
print(json.dumps(man["slices"]), man["n_docs"])
