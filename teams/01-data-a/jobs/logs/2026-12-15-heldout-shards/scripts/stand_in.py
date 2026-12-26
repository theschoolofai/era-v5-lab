"""The stand-in dictionary, byte table and encoder of the writer's tests (shards/tests/dictionary_stand_in.py), for a run of
heldout_shards.py on a real held-out set, and the checks of what it wrote. The real dictionary and encoder are not public, so the
ids here are the stand-in's (mostly one per byte), not production ids. IDs, counts and hashes only, never text.

    python3 stand_in.py make <folder>                  the stand-in in <folder>/dictionary; prints heldout_shards.py's arguments
                                                       (with --rt-check, as the production command has)
    python3 stand_in.py check <folder> <set .jsonl>    the shards in <folder>/out against the set, Team 9's shard contract and
                                                       Team 6's read_shards (the reader of the trainer's --heldout-shards)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[6]
for p in ("teams/01-data-a/shards/tests", "teams/01-data-a/shards", "teams/01-data-a/pipeline", "teams/09-evaluation/val_bpb"):
    sys.path.insert(0, str(REPO / p))
import byte_table as bt  # noqa: E402
import dictionary_stand_in as si  # noqa: E402
import heldout_shards  # noqa: E402,F401  (puts G6's dataio on the path)
import shard_contract  # noqa: E402
from dataio.loader import open_shard  # noqa: E402
from dataio.mixture.shards import doc_tables, read_shards  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make(folder):
    d = si.make(folder / "dictionary", n_words=20, dup_rows=3)
    program = si.executable_encoder(folder)
    print(" ".join(["--dictionary", str(d.package), "--encoder", str(program), "--threads", "2", "--byte-table", str(d.byte_table),
                    "--byte-table-sha256", d.pin, "--vocab-size", str(len(d.rows)), "--eos-id", str(d.eos_id),
                    "--tokenizer-sha256", d.dictionary_sha256, "--special-start", str(d.eos_id), "--special-end", str(d.eos_id + 1),
                    "--rt-check"]))  # as the production command: the encoder checks each round trip too


def check(folder, set_path):
    out, d = folder / "out", folder / "dictionary"
    lines = [json.loads(line) for line in Path(set_path).read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((d / "package" / "MANIFEST.json").read_text(encoding="utf-8"))
    rows = manifest["vocab_size"]
    pin = sha(d / "byte_table" / "byte_table.sha256")
    lengths = bt.ByteTable.load(d / "byte_table", pin, rows).lengths
    cat = shard_contract.discover(out, "validation", out / "heldout_manifests.json")
    first = cat.items[0][1]
    profile = shard_contract.Profile(first["tokenizer_sha256"], eos_id=manifest["eos_token_id"], vocab=rows,
                                     dictionary_sha=manifest["dictionary_sha256"], encoder_sha=sha(folder / "supertok_enc"))
    ids, rows_read, tokens = [], [], 0
    for mpath, m in cat.items:
        raw = (out / m["payload_uri"]).read_bytes()
        shard_contract.check_binding(mpath.name, m, np.frombuffer(raw[:1024], dtype="<i4"), profile)
        meta = pq.read_table(out / m["sample_metadata_uri"]).to_pydict()
        idx = np.load(out / m["index_uri"])
        toks = open_shard(out / m["payload_uri"])
        shard_contract.check_structure(mpath.name, m, len(raw), idx, meta, vocab=rows, tokens=np.frombuffer(raw[1024:], dtype="<u4"))
        text = np.ones(len(toks), dtype=bool)
        text[idx[1:] - 1] = False   # each document's EOS
        per_doc = np.add.reduceat(np.where(text, lengths[toks].astype(np.int64), 0), idx[:-1])
        assert per_doc.tolist() == meta["n_bytes"], f"{m['shard_id']}: n_bytes is not the bytes of the ids"
        assert m["heldout_input_sha256"] == sha(set_path) and m["heldout_docs"] == len(lines)
        ids += meta["doc_id"]
        rows_read += meta["input_row"]
        tokens += m["token_count"]
    assert ids == [x["id"] for x in lines] and rows_read == list(range(len(lines))), "not every document once, in file order"
    shards = read_shards(out, first["tokenizer_sha256"], manifest["eos_token_id"], split="validation", verify="full",
                         dictionary_sha256=manifest["dictionary_sha256"])
    (table,) = doc_tables(shards).values()
    assert len(table.length) == len(lines) and {(s.lane, s.language) for s in shards} == {(first["capability_lane"], first["language"])}
    print(f"check: {len(cat.items)} shard(s) pass Team 9's shard contract (pinned list, dictionary and encoder binding, structure) "
          f"and load through Team 6's read_shards (verify full; capability_lane {first['capability_lane']}, language {first['language']}); "
          f"{len(ids):,} docs = every line of {Path(set_path).name}, once, in file order; n_bytes = the ids' bytes in the byte table "
          f"for every doc; {tokens:,} tokens; heldout_input_sha256 {first['heldout_input_sha256'][:12]}")


if __name__ == "__main__":
    {"make": lambda: make(Path(sys.argv[2])), "check": lambda: check(Path(sys.argv[2]), sys.argv[3])}[sys.argv[1]]()
