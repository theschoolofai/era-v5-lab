"""Check train shards against validation shards for leaks (B4): no validation document may also be in a train shard.

  python -I teams/01-data-a/shards/leak_check.py --train <dir> [<dir> ...] --validation <dir> [<dir> ...] \
      --tokenizer <tokenizer.json> --out <dir> [--workers N]

Reads only the shards (shard_format_v1.md): each shard's manifest (<shard_id>.json), .bin, .idx.npy and docs.parquet,
nothing of the pipeline run, so it runs on any copy of them, and on shards of two runs (a D4 mix). A folder given to both
--train and --validation (a run sharded with --split all) gives each shard to the set of its manifest's split. Dedup
already removes every train copy of a held-out doc within one run (rule 0); this checks the result, on the shards.

Each document is its tokens without the final EOS. A validation doc and a train doc leak when they share a key:
  doc_id  the doc_id in docs.parquet (a hash of the original text)
  tokens  blake2b-128 of the token ids (uint32 little-endian): the model trains on what it is evaluated on. Every match
          is confirmed on the two token arrays; a hash collision is counted and dropped
  h1      blake2b-128 of dedup's H1 key (dedup/h1_sha256.py: match_key, NFKC, casefold, whitespace) of the decoded
          tokens: dedup's exact level, on the text the model sees. A doc whose H1 key is empty has none, as in dedup
Near duplicates (dedup's H2, H3) are not checked here: dedup owns them. The same doc in two validation shards is
counted, not a leak (dedup keeps held-out <-> held-out copies).

Refused, exit code 2, nothing written: a shard of another split under a folder given to one set only; no train or no
validation shard; the same shard id twice; more than one tokenizer_sha256, or a --tokenizer file that is not it; a .bin
without a manifest, or a JSON file that is neither a shard manifest nor a known run file; a shard whose files are not
its manifest's (sha256 of the .bin, .idx.npy and docs.parquet; .bin header and size; index from 0, rising, to
token_count; doc_count rows; EOS at the end of every doc). verify_shards.py checks the rest of a shard.

Writes in --out (IDs, counts and hashes only, never text):
  leaks.csv           one row per leaking (validation doc, train doc) pair: levels (e.g. doc_id+tokens+h1), then shard_id,
                      doc_index, doc_id and pack_id of each, sorted
  leak_summary.json   passed; settings; per set the shard-list hash (sha256 of the "<payload_sha256>  <shard_id>" lines,
                      in shard_id order), shards, docs, tokens and dataset versions; per shard its set, payload_sha256,
                      docs and tokens; per level the leaking pairs, validation docs and train docs; empty H1 keys,
                      validation docs that share a key with another validation doc, hash collisions. Written last
Exit code 0: no leak; 1: a leak. Shards are keyed in shard_id order (validation first) and the results gathered in that
order, so the outputs are the same for any --workers. Needs numpy, pyarrow and tokenizers (no torch).
"""
import sys
sys.dont_write_bytecode = True

import argparse, csv, hashlib, json, multiprocessing, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dedup"))
from verify_shards import HEADER_BYTES, MAGIC, RECORD, SUMMARY, VERSION, sha256  # noqa: E402
from h1_sha256 import NORMALIZE_ID, h1_key  # noqa: E402

LEVELS = ("doc_id", "tokens", "h1")
SETS = ("validation", "train")  # keyed in this order: the validation map is built before any train shard is compared
KEY_BYTES = 16
BATCH = 256  # docs decoded at a time
SUMMARY_OUT, LEAKS_OUT = "leak_summary.json", "leaks.csv"
RUN_FILES = {SUMMARY, RECORD, SUMMARY_OUT, "reconcile_summary.json"}  # JSON files a shard folder may hold that are not shards
REQUIRED = ("shard_id", "split", "pack_id", "payload_uri", "payload_sha256", "payload_bytes", "index_uri", "index_sha256",
            "sample_metadata_uri", "sample_metadata_sha256", "doc_count", "token_count", "eos_token_id", "tokenizer_sha256")
LEAKS_HEADER = ["levels", "validation_shard_id", "validation_doc_index", "validation_doc_id", "validation_pack_id",
                "train_shard_id", "train_doc_index", "train_doc_id", "train_pack_id"]


class Refused(Exception):
    pass


def key_of(data):
    return hashlib.blake2b(data, digest_size=KEY_BYTES).digest()


def find_shards(train_dirs, validation_dirs):
    """{shard_id: (set, folder, manifest)}. A folder's shards go to the set of their split; a folder given to one set only
    must hold that set's split only."""
    given = {}
    for name, dirs in (("train", train_dirs), ("validation", validation_dirs)):
        for d in dirs:
            given.setdefault(Path(d).resolve(), set()).add(name)
    shards = {}
    for folder in sorted(given):
        if not folder.is_dir():
            raise Refused(f"{folder} is not a folder")
        stems = set()
        for p in sorted(folder.glob("*.json")):
            if p.name in RUN_FILES or p.name.endswith(".quality_report.json"):
                continue
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                raise Refused(f"{p}: not valid JSON")
            if not isinstance(m, dict) or m.get("schema_version") != "shard-v1":
                raise Refused(f"{p}: not a shard manifest (schema_version shard-v1) and not a run file")
            missing = [k for k in REQUIRED if m.get(k) is None]
            if missing:
                raise Refused(f"{p}: no {', '.join(missing)}")
            sid, split = m["shard_id"], m["split"]
            if sid != p.stem:
                raise Refused(f"{p}: its shard_id is {sid!r}")
            if split not in SETS:
                raise Refused(f"{sid}: split {split!r}, expected train or validation")
            if split not in given[folder]:
                raise Refused(f"{sid}: a {split} shard in {folder}, which is given as {' and '.join(sorted(given[folder]))} only")
            if sid in shards:
                raise Refused(f"{sid}: in {shards[sid][1]} and in {folder}")
            shards[sid] = (split, folder, m)
            stems.add(sid)
        for b in sorted(folder.glob("*.bin")):
            if b.stem not in stems:
                raise Refused(f"{b}: a .bin with no shard manifest next to it")
    for name in SETS:
        if not any(s == name for s, _, _ in shards.values()):
            raise Refused(f"no {name} shard in {', '.join(str(f) for f in sorted(given) if name in given[f]) or 'the folders given'}")
    return shards


_TOKENIZERS = {}


def tokenizer(path):
    if path not in _TOKENIZERS:
        from tokenizers import Tokenizer
        _TOKENIZERS[path] = Tokenizer.from_file(path)
    return _TOKENIZERS[path]


def shard_files(folder, m):
    return {k: Path(folder) / Path(m.get(f"{k}_uri", "")).name for k in ("payload", "index", "sample_metadata")}


def key_shard(job):
    """(shard_id, problem or None, keys). keys: {"doc_id": [...], "tokens": [16-byte keys], "h1": [16-byte keys or None]}."""
    folder, m, tok_path = job
    sid = m["shard_id"]
    files = shard_files(folder, m)
    for k, f in files.items():
        if not f.is_file():
            return sid, f"{f.name} is missing", None
    raw = files["payload"].read_bytes()
    if hashlib.sha256(raw).hexdigest() != m.get("payload_sha256"):
        return sid, f"{files['payload'].name}: sha256 is not the manifest's payload_sha256", None
    for k in ("index", "sample_metadata"):
        if sha256(files[k]) != m.get(f"{k}_sha256"):
            return sid, f"{files[k].name}: sha256 is not the manifest's {k}_sha256", None
    n, docs = m.get("token_count"), m.get("doc_count")
    header = np.frombuffer(raw[:HEADER_BYTES], dtype="<i4") if len(raw) >= HEADER_BYTES else np.zeros(3, dtype="<i4")
    if (len(raw) != HEADER_BYTES + 4 * n or len(raw) != m.get("payload_bytes")
            or (int(header[0]), int(header[1]), int(header[2])) != (MAGIC, VERSION, n)):
        return sid, f"{files['payload'].name}: header or size is not the manifest's ({n:,} tokens)", None
    ids = np.frombuffer(raw, dtype="<u4", offset=HEADER_BYTES)
    idx = np.load(files["index"])
    if (idx.dtype != np.int64 or idx.ndim != 1 or len(idx) != docs + 1 or idx[0] != 0 or idx[-1] != n
            or not (np.diff(idx) > 0).all()):
        return sid, f"{files['index'].name}: not an int64 index of {docs + 1:,} rising starts from 0 to {n:,}", None
    if not (ids[idx[1:] - 1] == m.get("eos_token_id")).all():
        return sid, f"a document does not end with EOS {m.get('eos_token_id')}", None
    doc_ids = [str(d) for d in pq.read_table(files["sample_metadata"], columns=["doc_id"]).column("doc_id").to_pylist()]
    if len(doc_ids) != docs:
        return sid, f"{files['sample_metadata'].name}: {len(doc_ids):,} rows, doc_count is {docs:,}", None
    tok = tokenizer(tok_path)
    tokens, h1 = [], []
    for s in range(0, docs, BATCH):
        seqs = [ids[a:b - 1] for a, b in zip(idx[s:s + BATCH].tolist(), idx[s + 1:s + BATCH + 1].tolist())]
        tokens += [key_of(x.tobytes()) for x in seqs]
        for text in tok.decode_batch([x.tolist() for x in seqs], skip_special_tokens=False):
            k = h1_key(text)
            h1.append(key_of(k.encode("utf-8")) if k else None)
    return sid, None, {"doc_id": doc_ids, "tokens": tokens, "h1": h1}


def doc_tokens(folder, m, k):
    """The tokens of document k of a shard, without its EOS."""
    files = shard_files(folder, m)
    idx = np.load(files["index"])
    ids = np.memmap(files["payload"], dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(m["token_count"],))
    return np.array(ids[idx[k]:idx[k + 1] - 1])


def shard_list_sha256(entries):
    """sha256 of the "<payload_sha256>  <shard_id>" lines of a set, in shard_id order."""
    return hashlib.sha256("".join(f"{e['payload_sha256']}  {sid}\n" for sid, e in sorted(entries.items())).encode()).hexdigest()


def check(train_dirs, validation_dirs, tokenizer_path, out, workers=1):
    """Run the check; write leaks.csv and leak_summary.json in out. Returns the summary. Raises Refused."""
    out = Path(out)
    for name in (SUMMARY_OUT, LEAKS_OUT):  # never leave an earlier run's result next to a refused one
        (out / name).unlink(missing_ok=True)
    shards = find_shards(train_dirs, validation_dirs)
    shas = sorted({m.get("tokenizer_sha256") for _, _, m in shards.values()}, key=str)
    if len(shas) != 1:
        raise Refused(f"the shards were made with {len(shas)} tokenizers ({', '.join(str(s)[:12] for s in shas)}): tokens compare under one only")
    tok_sha = sha256(tokenizer_path)
    if tok_sha != shas[0]:
        raise Refused(f"{tokenizer_path}: sha256 {tok_sha}, the shards' tokenizer_sha256 is {shas[0]}")

    order = [sid for name in SETS for sid in sorted(s for s, (x, _, _) in shards.items() if x == name)]
    jobs = [(str(shards[sid][1]), shards[sid][2], str(Path(tokenizer_path).resolve())) for sid in order]
    vmap = {level: {} for level in LEVELS}  # key -> [(shard_id, doc index)] of validation docs
    vdocs, pairs = {}, {}  # vdocs: validation shard_id -> doc_ids; pairs: (validation doc, train doc) -> levels
    empty_h1 = {name: 0 for name in SETS}
    # spawn, not fork: a forked child of a process that has used the tokenizer's threads can hang
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    try:
        for sid, problem, keys in (pool.map(key_shard, jobs) if pool else map(key_shard, jobs)):
            if problem:
                raise Refused(f"{sid}: {problem}")
            name = shards[sid][0]
            empty_h1[name] += sum(k is None for k in keys["h1"])
            if name == "validation":
                vdocs[sid] = keys["doc_id"]
                for level in LEVELS:
                    for k, key in enumerate(keys[level]):
                        if key is not None:
                            vmap[level].setdefault(key, []).append((sid, k))
                continue
            for level in LEVELS:
                for k, key in enumerate(keys[level]):
                    for v in vmap[level].get(key, ()) if key is not None else ():
                        pairs.setdefault((v, (sid, k, keys["doc_id"][k])), set()).add(level)
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)

    collisions = 0
    for (v, t), levels in list(pairs.items()):
        if "tokens" in levels and not np.array_equal(doc_tokens(shards[v[0]][1], shards[v[0]][2], v[1]),
                                                     doc_tokens(shards[t[0]][1], shards[t[0]][2], t[1])):
            collisions += 1
            levels.discard("tokens")
            if not levels:
                del pairs[(v, t)]

    rows = sorted([["+".join(x for x in LEVELS if x in levels), v[0], v[1], vdocs[v[0]][v[1]], shards[v[0]][2].get("pack_id"),
                    t[0], t[1], t[2], shards[t[0]][2].get("pack_id")] for (v, t), levels in pairs.items()],
                  key=lambda r: (r[1], r[2], r[5], r[6]))
    by_level = {level: {"pairs": sum(level in ls for ls in pairs.values()),
                        "validation_docs": len({v for (v, _), ls in pairs.items() if level in ls}),
                        "train_docs": len({t[:2] for (_, t), ls in pairs.items() if level in ls})} for level in LEVELS}
    entries = {sid: {"set": s, "payload_sha256": m["payload_sha256"], "dataset_version": m.get("dataset_version"),
                     "docs": m["doc_count"], "tokens": m["token_count"]} for sid, (s, _, m) in sorted(shards.items())}
    sets = {}
    for name in SETS:
        mine = {sid: e for sid, e in entries.items() if e["set"] == name}
        sets[name] = {"shard_list_sha256": shard_list_sha256(mine), "shards": len(mine),
                      "docs": sum(e["docs"] for e in mine.values()), "tokens": sum(e["tokens"] for e in mine.values()),
                      "dataset_versions": sorted({str(e["dataset_version"]) for e in mine.values()})}
    summary = {
        "passed": not pairs,
        "settings": {"levels": list(LEVELS), "key": f"blake2b, {KEY_BYTES} bytes", "h1_normalize_id": NORMALIZE_ID,
                     "tokenizer_sha256": tok_sha, "code_sha256": sha256(Path(__file__).resolve())},
        "sets": sets,
        "leaks": {"pairs": len(pairs), "validation_docs": len({v for v, _ in pairs}), "train_docs": len({t[:2] for _, t in pairs}),
                  "by_level": by_level},
        "validation_docs_sharing_a_key": {level: sum(len(v) for v in vmap[level].values() if len(v) > 1) for level in LEVELS},
        "empty_h1_keys": empty_h1,
        "hash_collisions": collisions,
        "shards": entries,
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / LEAKS_OUT).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(LEAKS_HEADER)
        w.writerows(rows)
    tmp = out / (SUMMARY_OUT + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out / SUMMARY_OUT)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, nargs="+", required=True, help="folders with the train shards")
    ap.add_argument("--validation", type=Path, nargs="+", required=True, help="folders with the validation shards")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the tokenizer.json the shards were made with")
    ap.add_argument("--out", type=Path, required=True, help="where leaks.csv and leak_summary.json go")
    ap.add_argument("--workers", type=int, default=1, help="processes keying shards (default 1)")
    a = ap.parse_args(argv)
    if a.workers < 1:
        ap.error("--workers must be at least 1")
    try:
        s = check(a.train, a.validation, a.tokenizer, a.out, a.workers)
    except Refused as e:
        print(f"leak_check: refused: {e}", file=sys.stderr)
        return 2
    t, v, lk = s["sets"]["train"], s["sets"]["validation"], s["leaks"]
    print(f"leak_check: {t['shards']} train shards ({t['docs']:,} docs, {t['tokens']:,} tokens) against {v['shards']} "
          f"validation shards ({v['docs']:,} docs, {v['tokens']:,} tokens)")
    if s["passed"]:
        print("leak_check: passed, no validation doc is in a train shard (doc_id, tokens, h1)")
        return 0
    levels = ", ".join(f"{x} {lk['by_level'][x]['pairs']}" for x in LEVELS)
    print(f"leak_check: LEAKS: {lk['pairs']} pairs ({levels}); {lk['validation_docs']} validation docs, "
          f"{lk['train_docs']} train docs; see {a.out / LEAKS_OUT}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
