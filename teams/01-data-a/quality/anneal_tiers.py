r"""D7: the annealing keep-list, the highest-scoring documents of each scored pack, for the proxy trainer's `--anneal-keep`.

    python -I teams/01-data-a/quality/anneal_tiers.py --scores <score_quality.py's scores/ folder> \
        --train-ids <d6_train_doc_ids.parquet> [--share 0.10] --out out/d7_tiers

THE TOP TIER mirrors D5's bottom tier (quality_tiers.py): only the proxy runs' train documents count; in each scored pack they are ranked by
the classifier's continuous score, highest first (ties by doc_id), and the tier takes documents while the tokens ranked before them are
under --share of the pack's tokens. The same share in every scored pack; packs without scores are not listed (the trainer leaves them as
they are).

WRITES, in --out:
  d7_anneal_top<share>.csv   doc_id, pack_id: the top tier, sorted by pack_id, doc_id (the trainer holds these back until the decay and
                             serves only them in it)
  anneal_summary.json        inputs (sha256), settings, per pack: documents and tokens in all and in the tier, the score cut, tokens by
                             int_score in all and in the tier; the file's sha256 and rows. No text.
Every train document of a scored pack must have a score (the same checks as quality_tiers.py).
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_tiers import scores, sha256, train_ids  # noqa: E402


def top_tier(rows, share):
    """rows: (score, doc_id, int_score, n_tokens). Ranked by score high to low, ties by doc_id; in while the tokens ranked before it
    are under share x total."""
    rows = sorted(rows, key=lambda r: (-r[0], r[1]))
    target = share * sum(r[3] for r in rows)
    out, before = [], 0
    for r in rows:
        if before >= target:
            break
        out.append(r)
        before += r[3]
    return out


def build(scores_dir, train_path, out, share=0.10):
    if not 0 < share < 1:
        sys.exit("ERROR: --share must be between 0 and 1")
    train = train_ids(train_path)
    by_pack, extra, score_files = scores(scores_dir, train)
    in_pack = Counter(p for p, _ in train.values())
    unscored = {p: in_pack[p] - len(by_pack.get(p, [])) for p in {Path(f).stem for f in score_files}}
    unscored = {p: n for p, n in unscored.items() if n}
    if unscored:
        sys.exit(f"ERROR: train documents of scored packs without a score: {unscored}")
    packs, keep = {}, []
    for pack in sorted(by_pack):
        rows = by_pack[pack]
        t = top_tier(rows, share)
        keep += [(r[1], pack) for r in t]
        tok, ttok = sum(r[3] for r in rows), sum(r[3] for r in t)
        all_i, t_i = Counter(), Counter()
        for r in rows:
            all_i[r[2]] += r[3]
        for r in t:
            t_i[r[2]] += r[3]
        packs[pack] = {"documents": len(rows), "tokens": tok, "tier_documents": len(t), "tier_tokens": ttok,
                       "tier_token_share": round(ttok / tok, 6), "tier_document_share": round(len(t) / len(rows), 6),
                       "score_cut": round(t[-1][0], 6) if t else None,
                       "tokens_by_int_score": {str(i): all_i[i] for i in range(6)},
                       "tier_tokens_by_int_score": {str(i): t_i[i] for i in range(6)}, "scored_not_in_train": extra[pack]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"d7_anneal_top{round(share * 100):d}.csv"
    with open(f, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["doc_id", "pack_id"])
        for d, p in sorted(keep, key=lambda x: (x[1], x[0])):
            w.writerow([d, p])
    summary = {"task": "D7 annealing keep-list (top tier per scored pack)",
               "settings": {"share": share, "rank": "continuous score, highest first; ties by doc_id",
                            "tier_rule": "in while the tokens ranked before it are under share x pack tokens"},
               "inputs": {"train_ids": {"file": Path(train_path).name, "sha256": sha256(train_path), "documents": len(train),
                                        "packs": len(in_pack), "tokens": sum(n for _, n in train.values())},
                          "score_files": score_files, "tool_sha256": sha256(Path(__file__))},
               "scored_packs": len(packs), "unlisted_packs": sorted(set(in_pack) - set(packs)),
               "tier_documents": len(keep), "tier_tokens": sum(p["tier_tokens"] for p in packs.values()),
               "file": {"file": f.name, "sha256": sha256(f), "rows": len(keep)}, "packs": packs}
    (out / "anneal_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", required=True, help="score_quality.py's scores/ folder (<pack>.parquet)")
    ap.add_argument("--train-ids", required=True, help="the proxy runs' train documents: parquet with pack_id, doc_id, n_tokens")
    ap.add_argument("--share", type=float, default=0.10, help="top tier: this share of each scored pack's tokens")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    s = build(a.scores, a.train_ids, a.out, a.share)
    print(f"{s['scored_packs']} scored packs; top tier {s['tier_documents']:,} documents, {s['tier_tokens']:,} tokens; "
          f"{s['file']['file']} {s['file']['sha256'][:8]} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
