r"""D5: the bottom quality tier of each scored pack, and the two weight files for the proxy runs' drop and down-weight arms.

    python -I teams/01-data-a/quality/quality_tiers.py --scores <score_quality.py's scores/ folder> \
        --train-ids <d6_train_doc_ids.parquet> [--share 0.20] [--downweight 0.5] --out out/d5_tiers

THE TIER. Only documents of the proxy runs' train shards count (--train-ids: pack_id, doc_id, n_tokens). In each scored pack
they are ranked by the classifier's continuous score, lowest first (ties by doc_id), and the bottom tier is the lowest-scoring
documents up to --share of the pack's tokens: a document is in the tier if the tokens ranked before it are under the target,
so the tier ends on the document that reaches it. The same share in every scored pack keeps the scored packs' shares inside a
lane where every pack is scored (the trainer's pack shares follow the tokens left). Packs without scores are not touched.

THE FILES (columns doc_id, weight; the trainer's --doc-weights; a document not listed keeps weight 1):
  d5_drop_b<share>.csv              weight 0 for every bottom-tier document
  d5_down_b<share>_w<downweight>.csv  weight --downweight (kept with that probability in each epoch of its pack)
  tiers_summary.json                inputs (sha256), settings, per pack: documents and tokens in all and in the tier, the score
                                    cut, tokens by int_score in all and in the tier; the files' sha256 and rows. No text.

Every train document of a scored pack must have a score, and every listed doc_id is a train document, so the trainer's
unmatched-id check sees 0. A train document of a scored pack without a score, a score file whose rows name another pack,
or a doc_id twice stops the run.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag(x):
    """0.2 -> '20' (share, percent), 0.5 -> '050' (weight, hundredths)."""
    return f"{round(x * 100):d}"


def train_ids(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["pack_id", "doc_id", "n_tokens"]).to_pydict()
    out = {}
    for p, d, n in zip(t["pack_id"], t["doc_id"], t["n_tokens"]):
        if d in out:
            sys.exit(f"ERROR: doc_id {d} appears twice in {path}")
        out[d] = (p, int(n))
    return out


def scores(folder, train):
    """{pack: [(score, doc_id, int_score, n_tokens)]} for the train documents of each scored pack; and per pack the scored rows
    that are not train documents (left out by cleaning, dedup or the validation split)."""
    import pyarrow.parquet as pq
    by_pack, extra = defaultdict(list), Counter()
    files = sorted(Path(folder).glob("*.parquet"))
    if not files:
        sys.exit(f"ERROR: no score files in {folder}")
    for f in files:
        pack = f.stem
        t = pq.read_table(f, columns=["doc_id", "part", "score", "int_score"]).to_pydict()
        seen = set()
        for d, part, s, i in zip(t["doc_id"], t["part"], t["score"], t["int_score"]):
            if f"/{pack}/" not in f"/{part}":
                sys.exit(f"ERROR: {f.name}: row {d} is from part {part}, not pack {pack}")
            if d in seen:
                sys.exit(f"ERROR: {f.name}: doc_id {d} twice")
            seen.add(d)
            hit = train.get(d)
            if hit is None:
                extra[pack] += 1
            elif hit[0] != pack:
                sys.exit(f"ERROR: {d} is scored in {pack} but is a train document of {hit[0]}")
            else:
                by_pack[pack].append((float(s), d, int(i), hit[1]))
    return by_pack, extra, {f.name: sha256(f) for f in files}


def tier(rows, share):
    """The bottom tier: rows ranked by (score, doc_id); in while the tokens ranked before it are under share x total."""
    rows = sorted(rows)
    target = share * sum(r[3] for r in rows)
    out, before = [], 0
    for r in rows:
        if before >= target:
            break
        out.append(r)
        before += r[3]
    return out


def write_weights(path, ids, weight):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["doc_id", "weight"])
        for d in sorted(ids):
            w.writerow([d, weight])
    return {"file": Path(path).name, "sha256": sha256(path), "rows": len(ids), "weight": weight}


def build(scores_dir, train_path, out, share=0.20, downweight=0.5):
    if not 0 < share < 1:
        sys.exit("ERROR: --share must be between 0 and 1")
    if not 0 < downweight < 1:
        sys.exit("ERROR: --downweight must be between 0 and 1 (0 is the drop arm, 1 is the baseline)")
    train = train_ids(train_path)
    by_pack, extra, score_files = scores(scores_dir, train)
    in_pack = Counter(p for p, _ in train.values())
    unscored = {p: in_pack[p] - len(by_pack.get(p, [])) for p in {Path(f).stem for f in score_files}}
    unscored = {p: n for p, n in unscored.items() if n}
    if unscored:
        sys.exit(f"ERROR: train documents of scored packs without a score: {unscored}")
    packs, bottom = {}, []
    for pack in sorted(by_pack):
        rows = by_pack[pack]
        t = tier(rows, share)
        bottom += [r[1] for r in t]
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
                       "tier_tokens_by_int_score": {str(i): t_i[i] for i in range(6)},
                       "scored_not_in_train": extra[pack]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    drop = write_weights(out / f"d5_drop_b{tag(share)}.csv", bottom, 0)
    down = write_weights(out / f"d5_down_b{tag(share)}_w{round(downweight * 100):03d}.csv", bottom, downweight)
    summary = {"task": "D5 bottom quality tier and proxy-run weight files",
               "settings": {"share": share, "downweight": downweight, "rank": "continuous score, lowest first; ties by doc_id",
                            "tier_rule": "in while the tokens ranked before it are under share x pack tokens"},
               "inputs": {"train_ids": {"file": Path(train_path).name, "sha256": sha256(train_path), "documents": len(train),
                                        "packs": len(in_pack), "tokens": sum(n for _, n in train.values())},
                          "score_files": score_files, "tool_sha256": sha256(Path(__file__))},
               "scored_packs": len(packs), "unscored_packs_weight_1": sorted(set(in_pack) - set(packs)),
               "tier_documents": len(bottom), "tier_tokens": sum(p["tier_tokens"] for p in packs.values()),
               "files": {"drop": drop, "downweight": down}, "packs": packs}
    (out / "tiers_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", required=True, help="score_quality.py's scores/ folder (<pack>.parquet)")
    ap.add_argument("--train-ids", required=True, help="the proxy runs' train documents: parquet with pack_id, doc_id, n_tokens")
    ap.add_argument("--share", type=float, default=0.20, help="bottom tier: this share of each scored pack's tokens")
    ap.add_argument("--downweight", type=float, default=0.5, help="the down-weight arm's weight for the bottom tier")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    s = build(a.scores, a.train_ids, a.out, a.share, a.downweight)
    print(f"{s['scored_packs']} scored packs; tier {s['tier_documents']:,} documents, {s['tier_tokens']:,} tokens; "
          f"{s['files']['drop']['file']} {s['files']['drop']['sha256'][:8]}, "
          f"{s['files']['downweight']['file']} {s['files']['downweight']['sha256'][:8]} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
