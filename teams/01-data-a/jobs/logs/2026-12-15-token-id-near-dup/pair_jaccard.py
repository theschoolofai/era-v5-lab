#!/usr/bin/env python3
"""Step 1: does Jaccard on token-id k-grams reproduce v1's duplicate decisions? No LSH here: this isolates the shingle.

For every pair a v1 overlap run stored (word Jaccard >= its floor, overlap_pairs.csv) or matched (its duplicate rules,
overlap_matches.csv: H1 exact, H2 near), the exact Jaccard of the two documents' token-id k-gram sets, for each --k.

    python3 pair_jaccard.py --repo ~/era-v5-lab --tokenizer TOKENIZER_JSON --sample SAMPLE_ROOT \
        --v1 out/overlap_tsai --k 5 8 10 --out OUT_DIR [--packs ...]

Writes OUT_DIR/pair_jaccard.csv (v1 rows, packs, v1 rule and Jaccard, token Jaccard per k; no text) and
pair_jaccard_summary.json / .md: per lane, the correlation with v1's word Jaccard, and for each token threshold how many
of v1's H2 matches reach it (recall) and how many pairs v1 did not match reach it (candidates for extras; prose pairs
under v1's 50-word guard are not counted). The threshold that keeps recall high with few extras is the one to try in
token_lsh.py.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokshingle_common as tc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sample", required=True, help="the cleaned sample root (train/, heldout/) the v1 run read")
    ap.add_argument("--v1", required=True, help="the v1 overlap run's folder (overlap_docs.parquet, _pairs.csv, _matches.csv)")
    ap.add_argument("--k", type=int, nargs="+", default=[5, 8, 10])
    ap.add_argument("--packs", nargs="*", help="only pairs whose two packs are among these (default: all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mo = tc.use_repo(a.repo)
    tok = tc.load_tokenizer(a.tokenizer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    docs, pairs = tc.load_v1(a.v1, a.packs)
    rows = sorted({r for k in pairs for r in k})
    located, missing = tc.locate(a.sample, docs, rows)
    sh = tc.shingle_rows(a.sample, located, tok, a.k, mo.mix)

    recs, skipped = [], 0
    for (ra, rb), p in sorted(pairs.items()):
        if ra not in sh or rb not in sh:
            skipped += 1
            continue
        pa, pb = docs.loc[ra, "pack"], docs.loc[rb, "pack"]
        la, lb = tc.lane(pa), tc.lane(pb)
        rec = {"row_a": ra, "row_b": rb, "pack_a": pa, "pack_b": pb, "lane": la if la == lb else "cross-lane",
               "words_a": int(docs.loc[ra, "words"]), "words_b": int(docs.loc[rb, "words"]),
               "v1_rule": p["rule"], "v1_word_j": p["v1_word_j"], "v1_code_j": p["v1_code_j"]}
        for k in a.k:
            rec[f"tok_j_k{k}"] = round(float(mo.exact_jaccard(sh[ra][k], sh[rb][k])[0]), 6)
        recs.append(rec)
    if not recs:
        sys.exit("no pair could be located in --sample")
    with open(out / "pair_jaccard.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)

    res = {"pairs": len(recs), "pairs_skipped_doc_not_in_sample": skipped, "rows_not_in_sample": missing,
           "k": a.k, "seconds": round(time.time() - t0, 1), "by_lane": {}}
    lanes = defaultdict(list)
    for r in recs:
        lanes[r["lane"]].append(r)
        lanes["all"].append(r)
    md = [f"# Token Jaccard against v1's decisions ({len(recs):,} v1 pairs)", ""]
    for ln, rs in sorted(lanes.items()):
        h2 = [r for r in rs if r["v1_rule"] == "H2"]
        h1 = [r for r in rs if r["v1_rule"] == "H1"]
        non = [r for r in rs if not r["v1_rule"]
               and not ("prose" in {mo.domain(r["pack_a"]), mo.domain(r["pack_b"])} and min(r["words_a"], r["words_b"]) < 50)]
        d = {"pairs": len(rs), "v1_H1": len(h1), "v1_H2": len(h2), "v1_not_matched_compared": len(non)}
        wj = [(r["v1_word_j"], r) for r in rs if r["v1_word_j"] is not None]
        for k in a.k:
            dk = {}
            if len(wj) > 2:
                dk["corr_with_v1_word_j"] = round(float(np.corrcoef([x for x, _ in wj], [r[f"tok_j_k{k}"] for _, r in wj])[0, 1]), 4)
            dk["H1_token_j_1"] = sum(r[f"tok_j_k{k}"] == 1.0 for r in h1)
            dk["by_threshold"] = {}
            for t in tc.THRESHOLDS:
                dk["by_threshold"][f"{t:.2f}"] = {"H2_recall": round(sum(r[f"tok_j_k{k}"] >= t for r in h2) / len(h2), 4) if h2 else None,
                                                  "not_matched_at_or_above": sum(r[f"tok_j_k{k}"] >= t for r in non)}
            d[f"k{k}"] = dk
        res["by_lane"][ln] = d
        md += [f"## {ln}: {len(rs):,} pairs; v1 matched H1 {len(h1):,}, H2 {len(h2):,}", "",
               "| token threshold | " + " | ".join(f"k={k}: H2 recall / extras" for k in a.k) + " |",
               "|---|" + "---|" * len(a.k)]
        for t in tc.THRESHOLDS:
            cells = []
            for k in a.k:
                x = d[f"k{k}"]["by_threshold"][f"{t:.2f}"]
                cells.append(f"{x['H2_recall'] if x['H2_recall'] is not None else '-'} / {x['not_matched_at_or_above']}")
            md.append(f"| {t:.2f} | " + " | ".join(cells) + " |")
        md += ["", "correlation with v1 word Jaccard: " + ", ".join(
            f"k={k} {d[f'k{k}'].get('corr_with_v1_word_j')}" for k in a.k), ""]
    (out / "pair_jaccard_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "pair_jaccard_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps({k: res[k] for k in ("pairs", "pairs_skipped_doc_not_in_sample", "rows_not_in_sample", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
