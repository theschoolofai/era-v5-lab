"""E2c: each partition group's share of the full supply, by documents (docs_est) and by p1536 tokens, from #959's
dataset_list.csv (head fd2ce863), and how many corpus-v1 cross-pack matches a finer English split would miss.

  python3 -I e2c_shares.py <dataset_list.csv> <corpus-v1 returned files folder> <out json>
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

rows = list(csv.DictReader(open(sys.argv[1])))
src, out = Path(sys.argv[2]), Path(sys.argv[3])


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def group(part, pack):
    if part in ("code", "code-adjacent", "synthetic code"):
        return "code+cadj"
    if part == "Indic" or (pack or "").startswith("ind-"):
        return "indic:" + (pack.split("-")[1] if pack else "?")
    return "english:" + part   # English real, English synthetic, math, science


docs, toks, missing = defaultdict(float), defaultdict(float), []
for r in rows:
    d, t = num(r.get("docs_est")), num(r.get("tokens_p1536")) or num(r.get("tokens_card"))
    g = group(r["part"], r.get("pack_id"))
    if d is None:
        missing.append(f"{r['dataset']} ({r['part']})")
        # estimate from tokens and the row's tokens_per_doc when given
        tpd = num(r.get("tokens_per_doc"))
        d = (t / tpd) if (t and tpd) else None
    if d:
        docs[g] += d
    if t:
        toks[g] += t


def shares(m, merge_english):
    agg = defaultdict(float)
    for g, v in m.items():
        agg["english (all)" if merge_english and g.startswith("english:") else g] += v
    tot = sum(agg.values())
    return {g: f"{v / tot:.1%} ({v:,.0f})" for g, v in sorted(agg.items(), key=lambda kv: -kv[1])}, tot


res = {"source": "#959 dataset_list.csv at fd2ce863", "rows_without_docs_est": missing}
for merge in (True, False):
    key = "english merged" if merge else "english split by part"
    res[key] = {"by_documents": shares(docs, merge)[0], "by_tokens": shares(toks, merge)[0]}
res["documents_total"] = f"{sum(docs.values()):,.0f}"

# corpus-v1: cross-pack matches between English packs (en-fineweb-edu, math-megamath, sci-finepdfs)
eng = lambda p: p.startswith(("en-", "math-", "sci-"))
cm = [(r["source_a"], r["source_b"], int(r["matched_documents"])) for r in csv.DictReader(open(src / "overlap_matrix_counts.csv"))
      if r["source_a"] != r["source_b"] and eng(r["source_a"]) and eng(r["source_b"])]
res["corpus_v1_matched_documents_between_english_packs"] = {f"{a} -> {b}": n for a, b, n in cm if n}
res["corpus_v1_matched_documents_between_english_packs_total"] = sum(n for *_, n in cm)
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
