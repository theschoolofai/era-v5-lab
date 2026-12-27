"""Shared helpers for the token-id shingle trial (Team 1, Dec 2026; evidence only, not a pipeline stage).

Idea: near-duplicate shingles from the token ids that the shard writer already wrote, instead of re-splitting the text
(word 5-grams of the H1 key, Pygments tokens for code). The ids here are made the way shard_writer.py's p1536 path makes
them: Tokenizer.encode_batch_fast(texts, add_special_tokens=False), no EOS (the EOS shard_writer appends is not a shingle).

The MinHash, LSH and Jaccard code is main's dedup/minhash_overlap.py (hash_params, mix, signature, band_pairs,
exact_jaccard), imported from the repository checkout given with --repo, so only the shingles differ from v1.
"""
import os
import sys
from pathlib import Path

import numpy as np

P = np.uint64(0x9E3779B97F4A7C15)        # odd multiplier for the polynomial k-gram hash (mod 2^64)


def use_repo(repo):
    """Put main's dedup/ on sys.path and return the minhash_overlap module."""
    dedup = Path(repo).resolve() / "teams" / "01-data-a" / "dedup"
    if not (dedup / "minhash_overlap.py").exists():
        sys.exit(f"{dedup}: no minhash_overlap.py; --repo must be a checkout of main")
    sys.path.insert(0, str(dedup))
    import minhash_overlap as mo
    return mo


def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def encode(tok, texts):
    """Token ids per text (uint32 arrays), as shard_writer.py's p1536 path: add_special_tokens=False, no EOS."""
    texts = [t or "" for t in texts]
    enc = tok.encode_batch_fast(texts, add_special_tokens=False) if hasattr(tok, "encode_batch_fast") \
        else tok.encode_batch(texts, add_special_tokens=False)
    return [np.asarray(e.ids, dtype=np.uint32) for e in enc]


def token_shingles(ids, k, mix):
    """The set of k-grams of token ids as 64-bit hashes (sorted, unique). Fewer than k ids: one shingle, the whole
    sequence (as v1 does for a key of fewer than k words). No ids: empty."""
    n = len(ids)
    if n == 0:
        return np.zeros(0, np.uint64)
    x = ids.astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        if n < k:
            h = np.zeros(1, np.uint64)
            for v in x:
                h = h * P + v
            return mix(h ^ np.uint64(n))
        m = n - k + 1
        h = np.zeros(m, np.uint64)
        for j in range(k):
            h = h * P + x[j:j + m]
        return np.unique(mix(h))


def lane(pack):
    # cadj-* (commits, notebooks, StackExchange) is prose to v1 (overlap_rules.domain): its own lane, not code
    for prefix, name in (("code-", "code"), ("cadj-", "code-adjacent"), ("en-", "english"), ("ind-", "indic"),
                         ("math-", "math"), ("sci-", "science")):
        if pack.startswith(prefix):
            return name
    return "other"


def parts(sample):
    """(split, pack, part path) for every parquet part of the cleaned sample, in a fixed order."""
    out = []
    for split in ("train", "heldout"):
        root = Path(sample) / split
        if root.is_dir():
            for f in sorted(root.glob("*/*.parquet")):
                out.append((split, f.parent.name, f))
    return out


def read_rows(path, rows=None, columns=("doc_id", "text"), batch=4000):
    """The given rows (row numbers in file order) of a parquet part, or all rows: (rows, dict of column -> list).
    Reads batch by batch and keeps only the wanted rows, so a large part never sits in memory whole."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    want = None if rows is None else set(rows)
    order, out, base = [], {c: [] for c in columns}, 0
    for rb in pf.iter_batches(batch_size=batch, columns=list(columns)):
        n = rb.num_rows
        if want is None:
            take = list(range(n))
        else:
            take = [i - base for i in sorted(want) if base <= i < base + n]
        if take:
            for c in columns:
                col = rb.column(c).to_pylist() if want is None else [rb.column(c)[i].as_py() for i in take]
                out[c] += col
            order += [base + i for i in take]
        base += n
    return order, out


def single_thread_tokenizer():
    """One worker process = one tokenizer thread, so --workers sets the parallelism (no oversubscription)."""
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")




THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(14)]          # 0.30 .. 0.95


def load_v1(v1dir, packs=None):
    """A v1 overlap run (minhash_overlap.py's output folder): its document table and every pair it stored or matched.

    Returns (docs, pairs): docs is a DataFrame indexed by v1's global row (pack, split, part, doc_id, words); pairs is a
    dict (row_a, row_b) -> {"v1_word_j", "v1_code_j", "rule" (H1, H2 or ""), "exact"}, from overlap_pairs.csv (word
    Jaccard >= the run's floor) and overlap_matches.csv (the pairs v1's duplicate rules matched; some of these have a
    word Jaccard below the floor, e.g. code pairs matched on code tokens)."""
    import csv
    import pyarrow.parquet as pq
    v1dir = Path(v1dir)
    docs = pq.read_table(v1dir / "overlap_docs.parquet",
                         columns=["row", "pack", "split", "part", "doc_id", "words"]).to_pandas().set_index("row")
    pairs = {}
    for p in csv.DictReader(open(v1dir / "overlap_pairs.csv", newline="", encoding="utf-8")):
        key = tuple(sorted((int(p["row_a"]), int(p["row_b"]))))
        pairs[key] = {"v1_word_j": float(p["jaccard"]), "v1_code_j": None, "rule": "", "exact": p["exact"] == "True"}
    for m in csv.DictReader(open(v1dir / "overlap_matches.csv", newline="", encoding="utf-8")):
        key = tuple(sorted((int(m["row_a"]), int(m["row_b"]))))
        d = pairs.setdefault(key, {"v1_word_j": None, "v1_code_j": None, "rule": "", "exact": False})
        d["rule"] = m["rule"]
        if m["word_jaccard"]:
            d["v1_word_j"] = float(m["word_jaccard"]) if d["v1_word_j"] is None else d["v1_word_j"]
        if m["code_jaccard"]:
            d["v1_code_j"] = float(m["code_jaccard"])
    if packs:
        keep = set(docs.index[docs["pack"].isin(packs)])
        pairs = {k: v for k, v in pairs.items() if k[0] in keep and k[1] in keep}
    return docs, pairs


def locate(sample, docs, rows):
    """v1 rows -> (split, part, row in the current --sample part), found by doc_id (v1's own row numbers are not used:
    a part re-made since v1, such as a held-out part, can hold other rows). Rows whose doc_id is not in the current
    part are left out and counted."""
    import pyarrow.parquet as pq
    want = {}
    for r in rows:
        d = docs.loc[r]
        want.setdefault((d["split"], d["part"]), {}).setdefault(d["doc_id"], []).append(r)
    out, missing = {}, 0
    for (split, part), ids in want.items():
        path = Path(sample) / split / part
        if not path.exists():
            missing += sum(len(v) for v in ids.values())
            continue
        col = pq.read_table(path, columns=["doc_id"]).column(0).to_pylist()
        first = {}
        for i, d in enumerate(col):
            first.setdefault(d, i)
        for d, rs in ids.items():
            for r in rs:
                if d in first:
                    out[r] = (split, part, first[d])
                else:
                    missing += 1
    return out, missing


def shingle_rows(sample, located, tok, ks, mix, words_fn=None):
    """{v1 row: {k: token shingles, "w": v1 word shingles (if words_fn)}} for the located rows."""
    by_part = {}
    for r, (split, part, i) in located.items():
        by_part.setdefault((split, part), []).append((i, r))
    out = {}
    for (split, part), items in by_part.items():
        order, cols = read_rows(Path(sample) / split / part, [i for i, _ in items])
        pos = {i: j for j, i in enumerate(order)}
        texts = [cols["text"][pos[i]] for i, _ in items]
        ids = encode(tok, texts)
        for (i, r), x, t in zip(items, ids, texts):
            d = {k: token_shingles(x, k, mix) for k in ks}
            if words_fn is not None:
                d["w"] = words_fn(t)
            out[r] = d
    return out
