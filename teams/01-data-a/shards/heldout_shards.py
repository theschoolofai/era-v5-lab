"""Write a fixed held-out set as validation shards with the dictionary's unit encoder, so it is scored on the ids the model trains
on (#2047).

  python teams/01-data-a/shards/heldout_shards.py --input teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
      --input-sha256 <the file's sha256 in that folder's SHA256SUMS> --dictionary <dictionary dir> --encoder <supertok_enc> \
      --byte-table <byte table dir> --byte-table-sha256 SHA --vocab-size N --eos-id ID --tokenizer-sha256 <dictionary_sha256> \
      [--special-start ID [--special-end ID]] [--rt-check] --out <new dir>

Input: a .jsonl of {"id": ..., "text": ...}, one document a line, such as Team 5's heldout_v1, the set every run is scored on.
Its sha256 must be --input-sha256. Every line has exactly those two fields, both strings; an id is not empty and not repeated.
The texts are not cleaned: the set is scored as it stands. The whole set is held in memory (heldout_v1: 1,059 documents, 3.8 MB
of text), since every document is checked before any shard is written.

Encoding: shard_writer.py's dictionary mode: KE2's encoder over the dictionary's tables (UnitTokenizer, with its golden-id check at
start), the p1536 normalizer inside the dictionary, and the ids decoded with the pinned byte table. A document therefore gets the
ids a training shard holds for the same text.

Every document is written, in file order, or nothing is. A document that shard_writer.py would leave out stops the run, named by
its id and reason: secret (a key-like string, shard_writer.KEY_PATTERN), empty (no text, or no ids), oversize (more UTF-8 bytes
than --max-doc-bytes, or more tokens with its EOS than --tokens), special (a special or reserved id inside it), roundtrip (its ids
are not the normalized text: the byte table, the encoder's byte count and, with --rt-check, the encoder's own flag must all
agree). A held-out set is fixed, so it is never changed quietly.

Output, in --out (a new or empty folder):
  <set>-validation-<n>.{bin,idx.npy,docs.parquet,json}   shard_writer.py's payload and index layout: the .bin header slots 3-10
      hold the dictionary_sha256, and each document ends with --eos-id. docs.parquet has, per document in file order: doc_id (its
      id in the input), input_row (its line, from 0), n_tokens (EOS included), n_chars, n_bytes (UTF-8 bytes of the normalized
      text, which its ids decode to) and n_raw_bytes (UTF-8 bytes of the text as stored). The manifest names the input
      (heldout_input, heldout_input_sha256, heldout_docs: the documents in the whole set) and the dictionary, its tokenizer and
      the encoder by sha256. capability_lane and language are --lane and --language (default heldout and mixed): Team 6's
      read_shards (dataio/mixture/shards.py), which the trainer reads shards through, refuses a manifest without them. heldout is
      not one of the training lanes (pack_table.LANES), so a mix that selects by lane never takes the held-out set. created_by is
      the commit of the code that writes the shards: --script-commit, or else this git checkout's HEAD, as stream_v1.py pins it
      in its done markers. Without either (an unpacked worker bundle has no .git), or with tracked files changed and not
      committed, the run stops before it reads the set: the shard auditors fail a shard without that commit. Each manifest
      is written last for its shard.
  heldout_manifests.json   the set's manifest list, [{"path": <manifest>, "sha256": ...}] in shard order: the --manifest-list
      format of Team 9's shard contract (val_bpb/shard_contract.py). Written after every shard, so a set without it is incomplete.
<set> is --set-id, by default the input's name without .jsonl; it is also the manifests' pack_id and dataset_version. Shards
roll over at --tokens (at most 2^26, the most the shard auditors take in a shard of more than one document), as in
shard_writer.py; a document is never split. Needs numpy, pyarrow, tokenizers and torch (shard_writer.py's imports).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pj
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shard_writer as sw  # noqa: E402  (its dictionary mode, payload layout and checks; it puts pipeline/ and G6's dataio on the path)
import byte_table  # noqa: E402
from supertok_serve import ServeError  # noqa: E402
from tokenize_stage import Dictionary, DictionaryError, EncoderError, UnitTokenizer  # noqa: E402
from dataio.loader import HEADER_BYTES, open_shard  # noqa: E402

SPLIT = "validation"
MANIFEST_LIST = "heldout_manifests.json"
MAX_TOKENS = 2 ** 26  # audit/check_shard.py and check_dictionary_shard.py fail a shard of more tokens and more than one document
HEX40 = re.compile(r"[0-9a-f]{40}")
REASONS = ("secret", "empty", "oversize", "special", "roundtrip")  # shard_writer.LEFT_OUT's reasons, here each a reason to stop
MAX_INPUT_BYTES = 1 << 30  # the whole set is read in one block and held in memory
SHOWN = 20  # ids named per reason in the message; the rest are counted
SET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def fail(message):
    sys.exit(f"heldout_shards: {message}")


class Stages:
    """The wall time of each stage of a run, printed to stderr at the end as one line: the speed rule's stage table."""

    def __init__(self):
        self.last, self.rows = time.perf_counter(), []

    def done(self, name):
        now = time.perf_counter()
        self.rows.append((name, now - self.last))
        self.last = now

    def line(self):
        return "stages: " + " | ".join(f"{n} {s:.2f} s" for n, s in self.rows) + f" | total {sum(s for _, s in self.rows):.2f} s"


def script_commit_of(folder):
    """(the commit of the git checkout that holds `folder`, None) for each manifest's created_by, as stream_v1.script_commit_of;
    (None, why) when it is not a git checkout, git is not installed, or a tracked file has changes that are not committed (the
    commit would not name the code that runs)."""
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
        except OSError:
            return None, "git is not installed"
        return (r.stdout.strip(), None) if r.returncode == 0 else (None, f"git {args[0]} failed in {folder} ({r.stderr.strip()[:160]})")
    head, why = git("rev-parse", "HEAD")
    if head is None:
        return None, why
    changed, why = git("status", "--porcelain", "--untracked-files=no")
    if changed is None:
        return None, why
    if changed:
        lines = changed.splitlines()
        return None, (f"{len(lines)} tracked file(s) have changes that are not committed (first: {lines[0].strip()}), so commit "
                      f"{head[:12]} is not the code that runs")
    return head, None


def read_set(path):
    """(ids, texts) of a .jsonl of {"id", "text"}: two pyarrow string arrays in file order, read in one pass. Exits when a line is not
    JSON, has another field or misses one, a value is not a string, or an id is empty or repeated."""
    size = path.stat().st_size
    if size > MAX_INPUT_BYTES:
        fail(f"{path} has {size:,} bytes, over {MAX_INPUT_BYTES:,}: a held-out set is read whole")
    try:
        t = pj.read_json(path, read_options=pj.ReadOptions(use_threads=False, block_size=size + 1))
    except (pa.ArrowInvalid, OSError) as e:
        fail(f"{path} is not a .jsonl of objects: {e}")
    if sorted(t.column_names) != ["id", "text"]:
        fail(f"{path}: each line must have exactly the fields id and text; found {', '.join(sorted(t.column_names))}")
    ids, texts = (t.column(k).combine_chunks() for k in ("id", "text"))
    for name, col in (("id", ids), ("text", texts)):
        if not pa.types.is_string(col.type) or col.null_count:
            fail(f"{path}: every {name} must be a string; the column is {col.type} with {col.null_count} missing")
    if pc.any(pc.equal(pc.utf8_length(ids), 0)).as_py():
        fail(f"{path}: an empty id (line {pc.index(pc.utf8_length(ids), 0).as_py()})")
    counts = pc.value_counts(ids)
    repeated = pc.filter(counts.field("values"), pc.greater(counts.field("counts"), 1))
    if len(repeated):
        fail(f"{path}: a repeated id: {', '.join(repeated.to_pylist()[:SHOWN])}")
    return ids, texts


def fill(sizes, limit):
    """[(first, end)) ranges of consecutive items, in order, each adding up to at most `limit`; an item over it alone is a range of
    its own. One searchsorted a range: the loop runs over ranges (shards), not over items."""
    ends = np.cumsum(sizes, dtype=np.int64)
    out, first = [], 0
    while first < len(ends):
        base = int(ends[first - 1]) if first else 0
        end = max(int(np.searchsorted(ends, base + limit, side="right")), first + 1)
        out.append((first, end))
        first = end
    return out


def doc_of(positions, ends):
    """The document of each position, given each document's end (exclusive), as an array of document numbers."""
    return np.searchsorted(ends, positions, side="right")


def secrets(texts_list, n_chars):
    """Documents with a key-like string, in one regex pass over the texts joined by newlines: no pattern of KEY_PATTERN matches a
    newline, and a newline is a non-word character as a text's start and end are, so each match is the one the text alone gives."""
    starts = np.fromiter((m.start() for m in sw.KEY_PATTERN.finditer("\n".join(texts_list))), dtype=np.int64)
    return np.unique(doc_of(starts, np.cumsum(n_chars + 1)))


def unpack(docs):
    """The encoder's replies as arrays: all ids back to back, and per document its id count (EOS included), the encoder's count of
    the normalized text's bytes, and its round-trip flag (True when it was not asked). The client (supertok_serve, UnitTokenizer)
    gives one reply per document, so this is the one pass over the replies; every check then runs on these arrays."""
    if not docs:
        return np.zeros(0, np.uint32), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool)
    per_doc = np.array([(len(d.ids), d.n_bytes_nfc, d.rt_ok is not False) for d in docs], dtype=np.int64)
    ids = np.concatenate([d.ids for d in docs]).astype(np.uint32, copy=False)
    return ids, per_doc[:, 0], per_doc[:, 1], per_doc[:, 2].astype(bool)


def problems_of(a, spec, specials, table, ids, counts, nfc, flags, normed, chosen):
    """{reason: document numbers} for the encoded documents `chosen`: their ids back to back, per document its id count, the
    encoder's byte count and flag (unpack), and its normalized text (`normed`), in the same order. Each check runs once on the
    concatenated ids."""
    n = len(counts)
    ends = np.cumsum(counts)
    is_end = np.zeros(len(ids), dtype=bool)
    is_end[ends[counts > 0] - 1] = True
    out = {r: [] for r in REASONS}
    out["empty"] += chosen[counts <= 1].tolist()   # no ids, or the EOS alone
    if (ids[is_end] != spec.eos_id).any() or (ids >= spec.vocab_size).any():  # the encoder's own guards (supertok_serve) failed
        fail("the encoder wrote an id outside the dictionary or a document without the EOS at its end: a broken encoder")
    inside = np.flatnonzero(np.isin(ids, np.array(sorted(specials), dtype=np.uint32)) & ~is_end)
    out["special"] += chosen[np.unique(doc_of(inside, ends))].tolist()
    out["oversize"] += chosen[counts > a.tokens].tolist()
    # Round trip: the byte table's bytes of each document's ids against the normalized text, counted per document, then compared
    # byte for byte on the whole set at once; the encoder's byte count and (--rt-check) its flag are compared per document too.
    n_bytes = pc.binary_length(pa.array(normed, type=pa.large_string())).to_numpy().astype(np.int64)
    text_ids = ids[~is_end]
    text_counts = counts - (counts > 0)   # each document's ids without its EOS
    text_ends = np.cumsum(text_counts)
    byte_ends = np.concatenate([[0], np.cumsum(table.lengths[text_ids].astype(np.int64))])
    got_bytes = byte_ends[text_ends] - byte_ends[text_ends - text_counts]
    bad = (got_bytes != n_bytes) | (nfc != n_bytes) | ~flags   # flags: the encoder's own check (--rt-check), else all True
    if not bad.any():   # every document's byte count agrees: compare the bytes themselves, the whole set at once
        decoded = np.frombuffer(table.decode(text_ids), dtype=np.uint8)
        joined = np.frombuffer("".join(normed).encode("utf-8"), dtype=np.uint8)
        bad[np.unique(doc_of(np.flatnonzero(decoded != joined), np.cumsum(n_bytes)))] = True
    out["roundtrip"] += chosen[bad & (counts > 1)].tolist()
    return out


def stop_message(path, problems, ids):
    named = {r: sorted(set(v)) for r, v in problems.items() if v}
    total = len(set().union(*named.values()))
    parts = []
    for r in REASONS:
        if r in named:
            shown = ids.take(pa.array(named[r][:SHOWN])).to_pylist()
            more = len(named[r]) - len(shown)
            parts.append(f"{r}: {', '.join(shown)}" + (f" (and {more} more)" if more else ""))
    return (f"{total} document(s) of {path.name} cannot be written as they stand, so no shard is written (a held-out set is not "
            f"changed quietly): " + "; ".join(parts))


def write_shard(a, ctx, shard_id, ids, counts, meta):
    """One shard: the .bin (header slots 3-10: the dictionary_sha256), the index, docs.parquet and, last, the manifest; each read
    back and checked the way G6's loader reads it. Returns (the manifest's file name, its sha256)."""
    out, spec = a.out, ctx["spec"]
    bin_path, idx_path, meta_path = (out / f"{shard_id}{x}" for x in (".bin", ".idx.npy", ".docs.parquet"))
    starts = np.concatenate([[0], np.cumsum(counts)]).astype("<i8")
    sw.write_payload(bin_path, ids, spec.vocab_size)
    sw.stamp_tokenizer_sha(bin_path, ctx["dictionary_sha256"])
    np.save(idx_path, starts)
    pq.write_table(meta, meta_path)
    tokens = open_shard(bin_path)
    header = np.fromfile(bin_path, dtype="<i4", count=HEADER_BYTES // 4)
    assert len(tokens) == len(ids) and np.array_equal(tokens, ids), "the .bin read back is not the ids written"
    assert sw.header_sha(header) == ctx["dictionary_sha256"] and not header[sw.SHA_SLOTS.stop:].any(), "the header's dictionary_sha256"
    assert (tokens[starts[1:] - 1] == spec.eos_id).all() and np.array_equal(np.load(idx_path), starts)
    assert pq.read_table(meta_path).column("n_tokens").to_pylist() == counts.tolist()
    del tokens
    manifest = {
        "schema_version": "shard-v1", "dataset_version": ctx["set_id"], "shard_id": shard_id,
        "format": "brahmic_u32_v2+doc_index", "token_dtype": "uint32",
        "payload_uri": bin_path.name, "payload_sha256": sw.sha(bin_path), "payload_bytes": bin_path.stat().st_size,
        "index_uri": idx_path.name, "index_sha256": sw.sha(idx_path),
        "doc_count": int(len(counts)), "token_count": int(starts[-1]), "eos_token_id": spec.eos_id,
        "tokenizer_sha256": ctx["tokenizer_sha256"], "dictionary_sha256": ctx["dictionary_sha256"], "encoder_sha256": ctx["encoder_sha256"],
        "pack_id": ctx["set_id"], "language": a.language, "capability_lane": a.lane, "split": SPLIT,
        "heldout_input": a.input.name, "heldout_input_sha256": ctx["input_sha256"], "heldout_docs": ctx["docs"],
        "sample_metadata_uri": meta_path.name, "sample_metadata_sha256": sw.sha(meta_path),
        "created_by": ctx["commit"],
    }
    path = out / f"{shard_id}.json"
    tmp = out / f".{shard_id}.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    print(json.dumps({"shard_id": shard_id, "docs": manifest["doc_count"], "tokens": manifest["token_count"]}))
    return {"path": path.name, "sha256": sw.sha(path)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", type=Path, required=True, help="the held-out set: a .jsonl of {\"id\", \"text\"}, one document a line")
    ap.add_argument("--input-sha256", required=True, help="the input's sha256 (heldout_v1: its folder's SHA256SUMS); another file is refused")
    ap.add_argument("--set-id", help="the shards' pack_id and dataset_version, and the start of their ids (default: the input's name without .jsonl)")
    ap.add_argument("--lane", default="heldout", help="the manifests' capability_lane (default heldout: not a training lane)")
    ap.add_argument("--language", default="mixed", help="the manifests' language (default mixed: the set has several)")
    ap.add_argument("--dictionary", type=Path, required=True, help="the dictionary directory (MANIFEST.json, tokenizer_p1536.json, tables/); "
                                                                   "--tokenizer-sha256 is its dictionary_sha256")
    ap.add_argument("--encoder", type=Path, help="the supertok_enc binary (default $SUPERTOK_ENC or supertok_enc on PATH)")
    ap.add_argument("--threads", type=int, default=8, help="encoder threads")
    byte_table.add_arguments(ap)
    ap.add_argument("--rt-check", action="store_true", help="encoder v2: the encoder checks each document's round trip too, and must agree")
    sw.add_spec_arguments(ap)
    ap.add_argument("--max-doc-bytes", type=int, default=sw.DEFAULT_MAX_DOC_BYTES, help="a document of more UTF-8 bytes stops the run")
    ap.add_argument("--encode-timeout", type=float, default=sw.DEFAULT_ENCODE_TIMEOUT, help="seconds one encoder batch may take")
    ap.add_argument("--tokens", type=int, default=MAX_TOKENS, help="fill each shard up to this many tokens, then roll over (at most 2^26)")
    ap.add_argument("--script-commit", help="the commit of the code that runs (40 hex), each manifest's created_by (default: this git "
                    "checkout's HEAD; refused when a tracked file has changes that are not committed). Give it where there is no .git, "
                    "as in an unpacked worker bundle")
    ap.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    a = ap.parse_args(argv)
    stages = Stages()
    a.input = a.input.resolve()
    set_id = a.set_id or a.input.name.removesuffix(".jsonl")
    if not SET_ID.fullmatch(set_id):
        fail(f"set id {set_id!r} must be letters, digits, '_', '.' or '-', starting with a letter or digit")
    for name, value in (("--lane", a.lane), ("--language", a.language)):
        if not SET_ID.fullmatch(value):   # Team 6's read_shards refuses an empty one
            fail(f"{name} {value!r} must be letters, digits, '_', '.' or '-', starting with a letter or digit")
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        fail(f"--out {a.out} is not empty: give a new folder")
    if not 2 <= a.tokens <= MAX_TOKENS or a.max_doc_bytes < 1:
        fail(f"--tokens must be 2 to 2^26 ({MAX_TOKENS:,}) and --max-doc-bytes at least 1: the shard auditors fail a shard of more "
             "than 2^26 tokens and more than one document")
    commit = a.script_commit
    if commit is None:
        commit, why = script_commit_of(sw.REPO)
        if commit is None:
            fail(f"{why}: each manifest's created_by is the commit of the code that writes it, and the shard auditors fail a shard "
                 "without one. Give --script-commit <40 hex> (an unpacked worker bundle has no .git)")
    if not HEX40.fullmatch(commit):
        fail(f"--script-commit {commit!r} is not a 40-character lowercase hex commit")
    if not a.input.is_file():
        fail(f"--input {a.input} is not a file")
    input_sha = sw.sha(a.input)
    if input_sha != a.input_sha256:
        fail(f"{a.input.name} has sha256 {input_sha[:12]}…, not the --input-sha256 {a.input_sha256[:12]}… given")
    problem = byte_table.arguments_problem(a)
    if problem:
        fail(problem)
    spec = sw.spec_from_args(a)
    ids, texts = read_set(a.input)
    stages.done("read")

    try:
        dic = Dictionary(a.dictionary, expect_sha=spec.tokenizer_sha256)
    except DictionaryError as e:
        fail(str(e))
    if dic.vocab_size != spec.vocab_size or dic.eos_id != spec.eos_id:
        fail(f"the dictionary has vocab {dic.vocab_size}, EOS {dic.eos_id}; --vocab-size {spec.vocab_size} --eos-id {spec.eos_id}")
    try:
        table = byte_table.ByteTable.load(a.byte_table, a.byte_table_sha256, dic.vocab_size)
    except byte_table.ByteTableError as e:
        fail(str(e))
    tok = Tokenizer.from_file(str(dic.tokenizer_path))   # the p1536 file inside the dictionary: its normalizer and its specials
    norm = tok.normalizer.normalize_str if tok.normalizer is not None else (lambda t: t)
    specials = sw.special_ids(tok, spec)
    stages.done("dictionary")

    # Checks that need no encoder, on whole columns: a key-like string, no text, more bytes than --max-doc-bytes.
    texts_list = texts.to_pylist()
    n_chars = pc.utf8_length(texts).to_numpy().astype(np.int64)
    raw_bytes = pc.binary_length(texts).to_numpy().astype(np.int64)
    problems = {r: [] for r in REASONS}
    problems["secret"] += secrets(texts_list, n_chars).tolist()
    problems["empty"] += np.flatnonzero(raw_bytes == 0).tolist()
    problems["oversize"] += np.flatnonzero(raw_bytes > a.max_doc_bytes).tolist()
    pre = np.zeros(len(texts_list), dtype=bool)
    pre[np.concatenate([np.asarray(problems[r], dtype=np.int64) for r in REASONS])] = True
    chosen = np.flatnonzero(~pre)
    chosen_texts = texts.take(pa.array(chosen)).to_pylist()
    stages.done("pre-checks")
    try:
        with UnitTokenizer(dic, threads=a.threads, binary=a.encoder, rt_check=a.rt_check, max_doc_bytes=a.max_doc_bytes,
                           reply_timeout=a.encode_timeout or None) as tk:
            all_ids, counts, nfc, flags = unpack(tk.encode_batch(chosen_texts))
            enc_sha = sw.encoder_binary_sha(tk.binary)
    except (DictionaryError, EncoderError, ServeError) as e:
        fail(f"the encoder: {e}")
    stages.done("encode")
    normed = [norm(t) for t in chosen_texts]   # the p1536 normalizer takes one string at a time; one call on the joined texts was no faster
    stages.done("normalize")
    for r, v in problems_of(a, spec, specials, table, all_ids, counts, nfc, flags, normed, chosen).items():
        problems[r] += v
    if any(problems.values()):
        fail(stop_message(a.input, problems, ids))
    stages.done("checks")

    # Every document is written: the encoder's ids in file order, shards filled up to --tokens.
    n_bytes = pc.binary_length(pa.array(normed, type=pa.large_string())).to_numpy().astype(np.int64)
    meta = pa.table({"doc_id": ids, "input_row": pa.array(np.arange(len(counts), dtype=np.int64)), "n_tokens": pa.array(counts),
                     "n_chars": pa.array(n_chars), "n_bytes": pa.array(n_bytes), "n_raw_bytes": pa.array(raw_bytes)})
    ctx = {"spec": spec, "set_id": set_id, "dictionary_sha256": dic.sha, "tokenizer_sha256": sw.sha(dic.tokenizer_path),
           "encoder_sha256": enc_sha, "input_sha256": input_sha, "docs": len(counts), "commit": commit}
    a.out.mkdir(parents=True, exist_ok=True)
    token_ends = np.cumsum(counts)
    listed = []
    for n, (first, end) in enumerate(fill(counts, a.tokens)):   # one pass a shard
        lo = int(token_ends[first - 1]) if first else 0
        listed.append(write_shard(a, ctx, f"{set_id}-{SPLIT}-{n:06d}", all_ids[lo:int(token_ends[end - 1])], counts[first:end],
                                  meta.slice(first, end - first)))
    tmp = a.out / f".{MANIFEST_LIST}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(listed, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, a.out / MANIFEST_LIST)
    stages.done("write")
    print(json.dumps({"set": set_id, "input_sha256": input_sha, "shards": len(listed), "docs": len(counts),
                      "tokens": int(token_ends[-1]), "dictionary_sha256": dic.sha[:12], "encoder_sha256": enc_sha[:12]}))
    print(stages.line(), file=sys.stderr)
    return listed


if __name__ == "__main__":
    main()
