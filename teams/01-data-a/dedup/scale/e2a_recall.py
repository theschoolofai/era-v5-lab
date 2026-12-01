"""E2a: of corpus-v1's cross-pack matches, how many fall between the groups of each candidate partition.

  python3 -I e2a_recall.py <corpus-v1 returned files folder> <out json>

A pass limited to each group would miss exactly the between-group matches. Two measures from corpus-v1's returned CSVs:
- overlap_matrix_counts.csv: documents of pack a with at least one qualifying H1/H2 match in pack b (a != b);
- overlap_by_pack.csv: verified pairs at the 'exact' and '0.80' levels between two different packs.
"""
import csv
import json
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
domains = json.loads((src / "overlap_summary.json").read_text())["pack_domains"]


def lang(p):
    if p.startswith("ind-"):
        return p.split("-")[1]
    return {"en": "en", "math": "en", "sci": "en", "code": "code", "cadj": "cadj"}[p.split("-")[0]]


def family(p):
    return "indic" if p.startswith("ind-") else p.split("-")[0]


groupings = {
    "pack (no cross-pack pass)": lambda p: p,
    "language (en/math/sci together; code; cadj; each Indic language)": lang,
    "family (en, math, sci, code, cadj, indic)": family,
    "domain (prose, math, code)": lambda p: domains[p],
    "language x domain": lambda p: (lang(p), domains[p]),
    "language, with cadj joined to code": lambda p: "code" if lang(p) == "cadj" else lang(p),
    "three groups: code+cadj, en+math+sci, indic": lambda p: {"cadj": "code"}.get(family(p), family(p))
    if family(p) in ("code", "cadj", "indic") else "en",
}
docs = [(r["source_a"], r["source_b"], int(r["matched_documents"]))
        for r in csv.DictReader(open(src / "overlap_matrix_counts.csv")) if r["source_a"] != r["source_b"]]
pairs = {lvl: [(r["pack_a"], r["pack_b"], int(r["pairs"])) for r in csv.DictReader(open(src / "overlap_by_pack.csv"))
               if r["level"] == lvl and r["pack_a"] != r["pack_b"]] for lvl in ("exact", "0.80")}
res = {"cross_pack_matched_documents_total": sum(n for *_, n in docs),
       "cross_pack_pairs_total": {lvl: sum(n for *_, n in v) for lvl, v in pairs.items()}, "groupings": {}}
for name, g in groupings.items():
    between_docs = sum(n for a, b, n in docs if g(a) != g(b))
    between_pairs = {lvl: sum(n for a, b, n in v if g(a) != g(b)) for lvl, v in pairs.items()}
    top = sorted(((n, a, b) for a, b, n in docs if g(a) != g(b) and n), reverse=True)[:5]
    res["groupings"][name] = {"groups": len({g(p) for p in domains}), "between_group_matched_documents": between_docs,
                              "between_group_pairs": between_pairs,
                              "largest_between_group_pack_pairs": [f"{a} -> {b}: {n}" for n, a, b in top]}
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
