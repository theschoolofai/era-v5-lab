"""Check the loader's train shards against the held-out file a run scores on (TSAI's review of #1006, 30 Nov).

Data A's leak check (teams/01-data-a/shards/leak_check.py) compares train shards with Data A's *validation shards*.
A G5 run scores on `--heldout-data` (heldout_v1.jsonl), a different set. This runs the same check against that file:

  python -I teams/05-architecture/lab5/heldout_guard/heldout_leak_check.py --train <shard dir> [<dir> ...] \
      --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --tokenizer <tokenizer.json> --out <dir> \
      [--byte-table <folder>]      # dictionary shards: the dictionary's plain byte table

The train shards are keyed by Data A's own code (`leak_check.key_shard`: the manifest's file hashes, header, index and
EOS checks, then the keys). Each held-out document is encoded with the same tokenizer (no special tokens) and keyed the
same way:
  tokens  blake2b-128 of its token ids (uint32 little-endian); every match is confirmed on the two token arrays
  h1      blake2b-128 of dedup's H1 key of the decoded tokens (dedup/h1_sha256.py)
The doc_id level does not apply: the held-out file has no shard doc_id.

Dictionary shards (#2009): their manifests have a dictionary_sha256, and the ids are the dictionary's, not the
tokenizer's. The tokenizer decodes an id it does not have as nothing, without an error, so it must not read them. They are
decoded with the dictionary's plain byte table, whose pin is the one committed for that dictionary (Team 6's
configs/mixture/byte_table_pins.json), and compared at the h1 level: equal text gives an equal key, so h1 finds an exact
copy too. The tokens level needs the dictionary's encoder and is left out. --tokenizer stays the manifests' file: it gives
the normalizer the shard writer used.

Writes in --out (IDs, counts and hashes only, never text):
  leaks.csv          one row per leaking (held-out doc, train doc) pair: levels, held-out line, train shard_id, doc index
  leak_summary.json  Data A's layout (passed, settings, sets.train with its shard_list_sha256, leaks, shards) plus
                     `heldout_sets`: [{path, sha256, docs, tokens, empty_h1}]. The trainer's guard (#1006) needs the
                     sha256 of the file the run scores to appear there, with zero leaks.
Exit code 0: no leak; 1: a leak; 2: refused (no train shard; the tokenizer is not the shards'; an id outside it; shards of
two dictionaries; a dictionary shard without its byte table, or a held-out document with no h1 key to compare with one).
"""
import sys
sys.dont_write_bytecode = True

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

TEAM = Path(__file__).resolve().parents[2]
DATA_A = TEAM.parent / "01-data-a" / "shards"
sys.path.insert(0, str(DATA_A))
import leak_check as L  # noqa: E402  (Data A's code; also puts dedup/ and pipeline/ on the path)
from byte_table import ByteTable, ByteTableError  # noqa: E402
from h1_sha256 import NORMALIZE_ID, h1_key  # noqa: E402

LEVELS = ("tokens", "h1")
PINS = TEAM.parent / "06-performance" / "configs" / "mixture" / "byte_table_pins.json"  # dictionary -> its byte table's pin


class TableText:
    """Takes the tokenizer's place in Data A's key_shard: the text of dictionary ids, from the dictionary's byte table."""

    def __init__(self, table):
        self.table = table

    def decode_batch(self, seqs, skip_special_tokens=False):
        return [self.table.decode(ids).decode("utf-8") for ids in seqs]


def dictionary_table(folder, dictionary):
    """The plain byte table in `folder`, checked against the pin committed for this dictionary."""
    if folder is None:
        raise L.Refused(f"the shards hold the ids of dictionary {dictionary}: give its plain byte table with --byte-table")
    entry = json.loads(PINS.read_text(encoding="utf-8")).get(dictionary)
    if entry is None:
        raise L.Refused(f"dictionary {dictionary} has no byte table pin in {PINS.name}")
    try:
        return ByteTable.load(folder, entry["byte_table_sha256"], entry.get("rows"))
    except ByteTableError as e:
        raise L.Refused(f"--byte-table: {e}")


def train_shards(dirs):
    """{shard_id: (folder, manifest)} of every train shard manifest under the folders."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if not isinstance(m, dict) or not all(k in m for k in L.REQUIRED) or m.get("split") != "train":
                continue
            if m["shard_id"] in out:
                raise L.Refused(f"shard {m['shard_id']} appears twice")
            out[m["shard_id"]] = (f.parent, m)
    if not out:
        raise L.Refused("no train shard under " + ", ".join(map(str, dirs)))
    return out


def heldout_keys(path, tok, levels):
    """Per held-out document: (token ids, {level: key or None}). Without the tokens level (dictionary shards) the ids are
    None and the text is the normalized text, which is what the shard writer makes a dictionary's ids stand for."""
    docs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        text, ids, keys = json.loads(line)["text"], None, {}
        if "tokens" in levels:
            ids = np.array(tok.encode(text, add_special_tokens=False).ids, dtype="<u4")
            keys["tokens"] = L.key_of(ids.tobytes())
            text = tok.decode(ids.tolist(), skip_special_tokens=False)
        elif tok.normalizer is not None:
            text = tok.normalizer.normalize_str(text)
        h = h1_key(text)
        docs.append((ids, {**keys, "h1": L.key_of(h.encode("utf-8")) if h else None}))
    return docs


def key_train_shard(folder, m, tokenizer_path, table):
    """Data A's keys of one train shard. With a table (a dictionary shard) its h1 keys are of the table's text."""
    sid, reader = m["shard_id"], str(Path(tokenizer_path).resolve())
    if table is not None:
        # key_shard asks L.tokenizer(reader) for its text, so the table's reader goes into that cache under its own name.
        # If #1990 changes how Data A's leak_check.py loads its reader, change this line with it.
        reader = f"byte table {table.pin}"
        L._TOKENIZERS[reader] = TableText(table)
    try:
        _, problem, keys = L.key_shard((str(folder), m, reader))
    except (ByteTableError, UnicodeDecodeError) as e:
        raise L.Refused(f"{sid}: {e}")
    if problem:
        raise L.Refused(f"{sid}: {problem}")
    if table is None and m["token_count"]:                               # a shard without a token has no id to check
        ids = np.memmap(L.shard_files(folder, m)["payload"], dtype="<u4", mode="r", offset=L.HEADER_BYTES)
        if int(ids.max()) >= L.tokenizer(reader).get_vocab_size():
            raise L.Refused(f"{sid}: id {int(ids.max())} is not in the tokenizer, which would decode it as nothing")
    return keys


def check(train_dirs, heldout, tokenizer_path, out, byte_table=None):
    out = Path(out)
    for name in (L.SUMMARY_OUT, L.LEAKS_OUT):
        (out / name).unlink(missing_ok=True)
    shards = train_shards(train_dirs)
    shas = sorted({m.get("tokenizer_sha256") for _, m in shards.values()}, key=str)
    tok_sha = L.sha256(tokenizer_path)
    if len(shas) != 1 or tok_sha != shas[0]:
        raise L.Refused(f"{tokenizer_path}: sha256 {tok_sha}; the shards' tokenizer_sha256 is {', '.join(map(str, shas))}")
    dictionaries = sorted({m.get("dictionary_sha256") for _, m in shards.values()}, key=str)
    if len(dictionaries) != 1:
        raise L.Refused(f"the shards are of {len(dictionaries)} dictionaries ({', '.join(map(str, dictionaries))}): check each alone")
    dictionary, table, all_levels = dictionaries[0], None, LEVELS
    if dictionary is not None:
        table, all_levels = dictionary_table(byte_table, dictionary), ("h1",)
    elif byte_table is not None:
        raise L.Refused("--byte-table is for dictionary shards; these manifests have no dictionary_sha256")
    tok = L.tokenizer(str(Path(tokenizer_path).resolve()))
    docs = heldout_keys(heldout, tok, all_levels)
    no_key = [n + 1 for n, (_, keys) in enumerate(docs) if all(k is None for k in keys.values())]
    if no_key:
        raise L.Refused(f"{len(no_key)} held-out documents have no key to compare (first: document {no_key[0]})")
    hmap = {level: {} for level in all_levels}
    for n, (_, keys) in enumerate(docs):
        for level in all_levels:
            if keys[level] is not None:
                hmap[level].setdefault(keys[level], []).append(n)
    pairs = {}
    for sid in sorted(shards):
        folder, m = shards[sid]
        keys = key_train_shard(folder, m, tokenizer_path, table)
        for level in all_levels:
            for k, key in enumerate(keys[level]):
                for h in hmap[level].get(key, ()) if key is not None else ():
                    pairs.setdefault((h, sid, k), set()).add(level)
    collisions = 0
    for (h, sid, k), levels in list(pairs.items()):
        if "tokens" in levels and not np.array_equal(docs[h][0], L.doc_tokens(shards[sid][0], shards[sid][1], k)):
            collisions += 1
            levels.discard("tokens")
            if not levels:
                del pairs[(h, sid, k)]
    entries = {sid: {"set": "train", "payload_sha256": m["payload_sha256"], "dataset_version": m.get("dataset_version"),
                     "docs": m["doc_count"], "tokens": m["token_count"]} for sid, (_, m) in sorted(shards.items())}
    summary = {
        "passed": not pairs,
        "kind": "train shards against the held-out file a run scores (#1006 follow-up)",
        "settings": {"levels": list(all_levels), "key": f"blake2b, {L.KEY_BYTES} bytes", "h1_normalize_id": NORMALIZE_ID,
                     "tokenizer_sha256": tok_sha, "dictionary_sha256": dictionary,
                     "byte_table_sha256": table.pin if table else None, "code_sha256": L.sha256(Path(__file__).resolve()),
                     "data_a_leak_check_sha256": L.sha256(DATA_A / "leak_check.py")},
        "sets": {"train": {"shard_list_sha256": L.shard_list_sha256(entries), "shards": len(entries),
                           "docs": sum(e["docs"] for e in entries.values()), "tokens": sum(e["tokens"] for e in entries.values()),
                           "dataset_versions": sorted({str(e["dataset_version"]) for e in entries.values()})}},
        "heldout_sets": [{"path": str(heldout), "sha256": L.sha256(heldout), "docs": len(docs),
                          "tokens": int(sum(len(ids) for ids, _ in docs)) if table is None else None,
                          "empty_h1": sum(keys["h1"] is None for _, keys in docs)}],
        "leaks": {"pairs": len(pairs), "heldout_docs": len({h for h, _, _ in pairs}),
                  "train_docs": len({(s, k) for _, s, k in pairs}),
                  "by_level": {level: {"pairs": sum(level in ls for ls in pairs.values())} for level in all_levels}},
        "hash_collisions": collisions,
        "shards": entries,
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / L.LEAKS_OUT).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["levels", "heldout_line", "train_shard_id", "train_doc_index"])
        w.writerows(sorted(["+".join(x for x in all_levels if x in ls), h + 1, s, k] for (h, s, k), ls in pairs.items()))
    tmp = out / (L.SUMMARY_OUT + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out / L.SUMMARY_OUT)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", nargs="+", required=True, help="folders of the loader's train shards")
    ap.add_argument("--heldout", required=True, help="the held-out JSONL file the run scores (--heldout-data)")
    ap.add_argument("--tokenizer", required=True, help="the manifests' tokenizer_sha256 (for a dictionary: its p1536 file)")
    ap.add_argument("--byte-table", help="dictionary shards: the folder of the dictionary's plain byte table")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        s = check(a.train, a.heldout, a.tokenizer, a.out, a.byte_table)
    except L.Refused as e:
        print("refused:", e)
        return 2
    print(f"{'passed' if s['passed'] else 'LEAK'}: {s['leaks']['pairs']} pairs; {s['heldout_sets'][0]['docs']} held-out "
          f"docs against {s['sets']['train']['shards']} train shards ({s['sets']['train']['docs']} docs)")
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
