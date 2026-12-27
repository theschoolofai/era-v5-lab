#!/usr/bin/env python3
"""Steps 2 and 3: MinHash + LSH on token-id k-gram shingles over a whole cleaned sample, compared with a v1 overlap
run's duplicate decisions on the same sample, and timed.

    python3 token_lsh.py --repo ~/era-v5-lab --tokenizer TOKENIZER_JSON --sample SAMPLE_ROOT --v1 out/overlap_tsai \
        --k 8 --thresholds english=0.65 indic=0.65 code=0.5 math=0.7 science=0.65 \
        --work WORK_DIR --out OUT_DIR --workers 12

1. sign: per part, in --workers processes: encode (as shard_writer's p1536 path), token k-gram shingles, MinHash
   signature (main's signature(), --hashes, --seed). Times are kept per piece. Encode is NOT a cost of the real pass
   (the shards already hold the ids); shingle + signature is. Resumable: a part whose files are in WORK_DIR is kept.
2. LSH: main's band_pairs (--bands, --max-bucket); each candidate's exact token Jaccard.
3. compare with v1: of v1's H1 and H2 matches, how many the token pass finds at the lane's threshold (recall), and the
   token matches v1 did not make (extras), with their word Jaccard (v1's key and shingles) and v1's 50-word guard.

Writes OUT_DIR/k<k>/token_matches.csv (packs, doc ids, Jaccard, v1 status; no text), token_lsh_summary.json and .md.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokshingle_common as tc  # noqa: E402

G = {}


def init(repo, tokenizer, k, hashes, seed):
    tc.single_thread_tokenizer()
    G["mo"] = tc.use_repo(repo)
    G["tok"] = tc.load_tokenizer(tokenizer)
    G["k"] = k
    G["ab"] = G["mo"].hash_params(hashes, seed)


def stem_of(work, split, pack, path):
    return Path(work) / f"{split}__{pack}__{Path(path).stem}"


def sign_part(job):
    split, pack, path, work, batch = job
    stem = stem_of(work, split, pack, path)
    if Path(f"{stem}.meta.json").exists():
        return json.loads(Path(f"{stem}.meta.json").read_text())
    import pyarrow.parquet as pq
    mo, tok, k, (a, b) = G["mo"], G["tok"], G["k"], G["ab"]
    t = {"read": 0.0, "encode": 0.0, "shingle": 0.0, "signature": 0.0}
    sigs, doc_ids, n_tok, n_bytes, n_sh = [], [], 0, 0, 0
    c = time.perf_counter()
    for rb in pq.ParquetFile(path).iter_batches(batch_size=batch, columns=["doc_id", "text"]):
        texts = rb.column(1).to_pylist()
        doc_ids += rb.column(0).to_pylist()
        t["read"] += time.perf_counter() - c; c = time.perf_counter()
        ids = tc.encode(tok, texts)
        t["encode"] += time.perf_counter() - c; c = time.perf_counter()
        sh = [tc.token_shingles(x, k, mo.mix) for x in ids]
        t["shingle"] += time.perf_counter() - c; c = time.perf_counter()
        sigs += [mo.signature(s, a, b) for s in sh]
        t["signature"] += time.perf_counter() - c; c = time.perf_counter()
        n_tok += sum(len(x) for x in ids)
        n_bytes += sum(len((x or "").encode("utf-8")) for x in texts)
        n_sh += sum(len(s) for s in sh)
    sig = np.stack(sigs).T if sigs else np.zeros((len(a), 0), np.uint64)
    np.save(f"{stem}.sig.npy", np.ascontiguousarray(sig))
    Path(f"{stem}.ids.json").write_text(json.dumps(doc_ids))
    meta = {"split": split, "pack": pack, "part": f"{pack}/{Path(path).name}", "documents": len(doc_ids),
            "tokens": n_tok, "text_bytes": n_bytes, "shingles": n_sh, "seconds": {x: round(v, 3) for x, v in t.items()}}
    Path(f"{stem}.meta.json").write_text(json.dumps(meta))
    return meta


def shingles_job(job):
    """(split, part, rows, sample, kind) -> {row: shingles}; kind "token" (token-id k-grams) or "word" (v1's key)."""
    split, part, rows, sample, kind = job
    mo, k = G["mo"], G["k"]
    order, cols = tc.read_rows(Path(sample) / split / part, rows)
    if kind == "word":      # v1's key: its word shingles, its word count (prose guard), its numbers (math guard)
        out = {}
        for r, t in zip(order, cols["text"]):
            key = mo.h1_key(t or "")
            blob, n_words = mo.shingles(key, 5)
            out[r] = (np.frombuffer(blob, dtype=np.uint64), n_words, mo.Counter(mo.NUMBERS.findall(key)))
        return (split, part), out
    ids = tc.encode(G["tok"], cols["text"])
    return (split, part), {r: tc.token_shingles(x, k, mo.mix) for r, x in zip(order, ids)}


def signature_estimates(stems, fa, ra, fb, rb, chunk=50000):
    """MinHash's own Jaccard estimate (share of equal signature rows) of each candidate, from the signature files."""
    est = np.zeros(len(fa), np.float32)
    maps = {}
    for lo in range(0, len(fa), chunk):
        sl = slice(lo, lo + chunk)
        for f in np.unique(np.r_[fa[sl], fb[sl]]):
            if f not in maps:
                maps[f] = np.load(f"{stems[f]}.sig.npy", mmap_mode="r")
        n = min(chunk, len(fa) - lo)
        A = np.empty((maps[next(iter(maps))].shape[0], n), np.uint64)
        B = np.empty_like(A)
        for f in np.unique(fa[sl]):
            m = fa[sl] == f
            A[:, m] = maps[f][:, ra[sl][m]]
        for f in np.unique(fb[sl]):
            m = fb[sl] == f
            B[:, m] = maps[f][:, rb[sl][m]]
        est[lo:lo + n] = (A == B).mean(axis=0)
        if len(maps) > 64:
            maps = {}
    return est


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--v1", required=True, help="the v1 overlap run's folder on the same sample")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--thresholds", nargs="*", default=[], help="lane=token Jaccard (default: --floor for every lane)")
    ap.add_argument("--floor", type=float, default=0.5, help="token Jaccard kept from LSH candidates")
    ap.add_argument("--hashes", type=int, default=128)
    ap.add_argument("--bands", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--max-bucket", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--batch", type=int, default=2000, help="rows read and encoded at once")
    ap.add_argument("--reload-workers", type=int, default=4, help="processes that re-read candidates' text (memory)")
    ap.add_argument("--margin", type=float, default=0.15,
                    help="exact Jaccard only for candidates whose MinHash estimate is >= the lane threshold minus this")
    ap.add_argument("--packs", nargs="*", help="only these packs (default: all)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.hashes % a.bands:
        ap.error("--hashes must be a multiple of --bands")
    thr = {x.split("=")[0]: float(x.split("=")[1]) for x in a.thresholds}
    work, out = Path(a.work) / f"k{a.k}", Path(a.out) / f"k{a.k}"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    mo = tc.use_repo(a.repo)
    all_parts = [p for p in tc.parts(a.sample) if not a.packs or p[1] in a.packs]
    if not all_parts:
        sys.exit(f"{a.sample}: no parts")
    paths = ("tokenizer", "sample", "v1", "work", "out")                 # names only: no local folders in the record
    res = {"settings": {x: (Path(v).name if x in paths else v) for x, v in vars(a).items() if x != "repo"},
           "cpu_count": os.cpu_count()}
    initargs = (a.repo, a.tokenizer, a.k, a.hashes, a.seed)

    # 1. sign
    t0 = time.time()
    with Pool(a.workers, initializer=init, initargs=initargs) as pool:
        metas = []
        for i, m in enumerate(pool.imap(sign_part, [(s, p, str(f), str(work), a.batch) for s, p, f in all_parts]), 1):
            metas.append(m)
            print(f"[sign {i}/{len(all_parts)}] {m['split']}/{m['part']}: {m['documents']:,} docs, encode "
                  f"{m['seconds']['encode']:.1f} s, shingle+signature {m['seconds']['shingle'] + m['seconds']['signature']:.1f} s",
                  flush=True)
    res["sign_wall_s"] = round(time.time() - t0, 1)
    cost = defaultdict(lambda: defaultdict(float))
    for m in metas:
        for key in (tc.lane(m["pack"]), "all"):
            for f in ("documents", "tokens", "text_bytes", "shingles"):
                cost[key][f] += m[f]
            for f, v in m["seconds"].items():
                cost[key][f"{f}_s"] += v
    for d in cost.values():
        mb = d["text_bytes"] / 1e6
        d["pass_s"] = d["shingle_s"] + d["signature_s"]
        d["pass_s_per_MB"] = round(d["pass_s"] / mb, 4) if mb else None
        d["encode_s_per_MB"] = round(d["encode_s"] / mb, 4) if mb else None
    res["cost_by_lane"] = {x: {f: (round(v, 2) if isinstance(v, float) else v) for f, v in d.items()} for x, d in sorted(cost.items())}

    # 2. LSH over every document of the sample
    stems = [stem_of(work, s, p, f) for s, p, f in all_parts]
    ids = [json.loads(Path(f"{st}.ids.json").read_text()) for st in stems]
    offs = np.r_[0, np.cumsum([len(x) for x in ids])]
    N = int(offs[-1])
    t1 = time.time()
    keys, stats = mo.band_pairs([f"{st}.sig.npy" for st in stems], N, a.bands, a.hashes // a.bands, np.ones(N, bool), a.max_bucket)
    res["lsh"] = {"documents": N, "candidates": int(len(keys)), **{x: int(v) for x, v in stats.items()},
                  "seconds": round(time.time() - t1, 1)}
    print(f"LSH: {N:,} documents, {len(keys):,} candidate pairs", flush=True)
    ga, gb = keys // N, keys % N
    fa, fb = np.searchsorted(offs, ga, side="right") - 1, np.searchsorted(offs, gb, side="right") - 1
    ra, rb = ga - offs[fa], gb - offs[fb]

    def ident(f, r):
        split, pack, path = all_parts[f]
        return (pack, ids[f][r]), (split, f"{pack}/{Path(path).name}", r)

    # v1's decisions, by (pack, doc_id)
    docs, v1pairs = tc.load_v1(a.v1, a.packs)
    words = {(p, d): w for p, d, w in zip(docs["pack"], docs["doc_id"], docs["words"])}
    v1 = {}
    for (r1, r2), p in v1pairs.items():
        key = frozenset(((docs.loc[r1, "pack"], docs.loc[r1, "doc_id"]), (docs.loc[r2, "pack"], docs.loc[r2, "doc_id"])))
        v1[key] = p
    where = {}
    for f in range(len(all_parts)):
        for r in range(len(ids[f])):
            who, loc = ident(f, r)
            where.setdefault(who, loc)

    def lane_of(key):
        lanes = {tc.lane(p) for p, _ in key}
        return lanes.pop() if len(lanes) == 1 else "cross-lane"

    # MinHash estimate first (from the signatures on disk), exact Jaccard only near or above the lane's threshold
    t2 = time.time()
    est = signature_estimates([str(st) for st in stems], fa, ra, fb, rb)
    keep, cand_keys, same_id = [], set(), 0
    for i, (f1, r1, f2, r2) in enumerate(zip(fa.tolist(), ra.tolist(), fb.tolist(), rb.tolist())):
        w1, l1 = ident(f1, r1)
        w2, l2 = ident(f2, r2)
        if w1 == w2:          # two rows with one (pack, doc_id), e.g. in a train and a held-out part: not comparable by id
            same_id += 1
            continue
        key = frozenset((w1, w2))
        cand_keys.add(key)
        if est[i] >= thr.get(lane_of(key), a.floor) - a.margin:
            keep.append((key, w1, w2))
    res["lsh"]["kept_for_exact_jaccard"] = len(keep)
    res["lsh"]["candidates_with_one_doc_id_twice"] = same_id
    res["lsh"]["estimate_seconds"] = round(time.time() - t2, 1)
    print(f"exact Jaccard for {len(keep):,} of {len(cand_keys):,} candidates (estimate within {a.margin} of the threshold)", flush=True)

    def reload(whos, kind):
        need = defaultdict(set)
        for who in whos:
            l = where[who]
            need[l[:2]].add(l[2])
        got = {}
        with Pool(a.reload_workers, initializer=init, initargs=initargs) as pool:
            for part, d in pool.imap_unordered(shingles_job, [(s_, pt, sorted(r), a.sample, kind) for (s_, pt), r in need.items()]):
                for r, v in d.items():
                    got[(part[0], part[1], r)] = v
        return {who: got[where[who]] for who in whos}

    v1_missing = 0
    whos = set()
    for key, w1, w2 in keep:
        whos |= {w1, w2}
    for key, p in v1.items():
        if p["rule"]:
            for who in key:
                if who in where:
                    whos.add(who)
                else:
                    v1_missing += 1
    t3 = time.time()
    tok_sh = reload(whos, "token")
    res["reload_s"] = round(time.time() - t3, 1)
    token_j = {key: float(mo.exact_jaccard(tok_sh[w1], tok_sh[w2])[0]) for key, w1, w2 in keep}

    # 3. compare. A token match: token Jaccard >= the lane's threshold AND v1's own guards (overlap_rules): prose, both
    # >= 50 words; math, identical signed number multisets; mixed domains, both. v1's code guard (>= 20 nonblank lines
    # after comment removal) needs Pygments and is not applied.
    over = {key: jv for key, jv in token_j.items() if jv >= thr.get(lane_of(key), a.floor)}
    info = reload({w for key in over for w in key}, "word") if over else {}

    def guard(key):
        (pa, da), (pb, db) = sorted(key)
        doms = {mo.domain(pa), mo.domain(pb)}
        why = []
        if "prose" in doms and min(info[(pa, da)][1], info[(pb, db)][1]) < 50:
            why.append("prose_under_50_words")
        if "math" in doms and info[(pa, da)][2] != info[(pb, db)][2]:
            why.append("math_numbers_differ")
        return why

    reasons = {key: guard(key) for key in over}
    recall = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))   # [v1, found, found without guards, LSH candidate]
    for key, p in v1.items():
        if not p["rule"] or len(key) < 2 or any(w not in where for w in key):
            continue
        ln = lane_of(key)
        for L in (ln, "all"):
            r = recall[L][p["rule"]]
            r[0] += 1
            r[1] += int(key in over and (p["rule"] == "H1" or not reasons[key]))   # v1's H1 bypasses the H2 guards
            r[2] += int(key in over)
            r[3] += int(key in cand_keys)
    res["recall"] = {L: {rule: {"v1": n, "found": f, "found_without_guards": f0, "candidates": c,
                                "recall": round(f / n, 4) if n else None}
                         for rule, (n, f, f0, c) in sorted(d.items())} for L, d in sorted(recall.items())}
    res["v1_match_documents_not_in_sample"] = v1_missing
    extras = defaultdict(lambda: defaultdict(int))
    rows = []
    for key, jv in over.items():
        ln = lane_of(key)
        p = v1.get(key)
        (pa, da), (pb, db) = sorted(key)
        wj = p["v1_word_j"] if p and p["v1_word_j"] is not None else float(mo.exact_jaccard(info[(pa, da)][0], info[(pb, db)][0])[0])
        rec = {"pack_a": pa, "doc_a": da, "pack_b": pb, "doc_b": db, "lane": ln, "token_j": round(jv, 6),
               "word_j": round(wj, 6), "guard_fails": "+".join(reasons[key]), "v1_rule": p["rule"] if p else ""}
        rows.append(rec)
        if rec["v1_rule"]:
            continue
        for L in (ln, "all"):
            e = extras[L]
            e["over_threshold"] += 1
            for why in reasons[key]:
                e[f"removed_{why}"] += 1
            if not reasons[key]:
                e["after_guards"] += 1
                e["word_j_ge_0.8"] += int(wj >= 0.8)
                e["word_j_0.5_0.8"] += int(0.5 <= wj < 0.8)
                e["word_j_lt_0.5"] += int(wj < 0.5)
    res["token_matches_over_threshold"] = len(over)
    res["token_matches_after_guards"] = sum(1 for key in over if not reasons[key])
    res["extras"] = {L: dict(d) for L, d in sorted(extras.items())}
    with open(out / "token_matches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pack_a", "doc_a", "pack_b", "doc_b", "lane", "token_j", "word_j", "guard_fails", "v1_rule"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["lane"], -r["token_j"], r["doc_a"])))
    res["total_wall_s"] = round(time.time() - t0, 1)
    (out / "token_lsh_summary.json").write_text(json.dumps(res, indent=1) + "\n")

    md = [f"# Token-id shingles, k = {a.k}: {N:,} documents, {len(all_parts)} parts, {a.workers} workers", "",
          "Thresholds: " + ", ".join(f"{x} {v}" for x, v in sorted(thr.items())) + f" (others {a.floor}); "
          "with v1's guards on H2 (prose >= 50 words, math identical numbers; code's 20-line guard not applied); "
          "H1 bypasses them, as in v1", "",
          "## v1's matches the token pass finds", "",
          "| Lane | rule | v1 | found | recall | found without guards | LSH candidates |", "|---|---|---:|---:|---:|---:|---:|"]
    for L, d in res["recall"].items():
        for rule, x in d.items():
            md.append(f"| {L} | {rule} | {x['v1']:,} | {x['found']:,} | {x['recall']} | {x['found_without_guards']:,} | {x['candidates']:,} |")
    md += ["", "## Token matches v1 did not make", "",
           "| Lane | over threshold | removed: prose < 50 words | removed: math numbers | after guards | word J >= 0.8 | 0.5-0.8 | < 0.5 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for L, e in res["extras"].items():
        md.append(f"| {L} | {e.get('over_threshold', 0):,} | {e.get('removed_prose_under_50_words', 0):,} | "
                  f"{e.get('removed_math_numbers_differ', 0):,} | {e.get('after_guards', 0):,} | {e.get('word_j_ge_0.8', 0):,} | "
                  f"{e.get('word_j_0.5_0.8', 0):,} | {e.get('word_j_lt_0.5', 0):,} |")
    md += ["", "## Cost (CPU seconds, summed over workers)", "",
           "| Lane | documents | text MB | encode s (not a cost: the shards hold the ids) | shingle s | signature s | shingle+signature s per MB |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for L, d in res["cost_by_lane"].items():
        md.append(f"| {L} | {int(d['documents']):,} | {d['text_bytes'] / 1e6:,.1f} | {d['encode_s']:,.1f} | "
                  f"{d['shingle_s']:,.1f} | {d['signature_s']:,.1f} | {d['pass_s_per_MB']} |")
    md += ["", f"LSH: {res['lsh']['candidates']:,} candidates ({res['lsh']['seconds']} s). Sign wall {res['sign_wall_s']} s, "
           f"total wall {res['total_wall_s']} s."]
    (out / "token_lsh_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
