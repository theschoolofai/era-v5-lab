"""check_shard.py for dictionary shards (shard_writer.py --dictionary, #1540): the same checks, with the vocab, EOS,
special ids and header pin taken from the dictionary, not from p1536.

    python -I teams/01-data-a/audit/check_dictionary_shard.py <folder> <shard_id> [options]      one shard
    python -I teams/01-data-a/audit/check_dictionary_shard.py <folder> [options]                 every shard in <folder>, and the map

Options: check_shard.py's, and --dictionary <folder> (a dictionary folder with MANIFEST.json and tokenizer_p1536.json).

A dictionary shard is one whose manifest has dictionary_sha256. Its header slots 3-10 hold that dictionary_sha256, not
the tokenizer_sha256 (which is the sha256 of the dictionary's tokenizer_p1536.json, the frozen p1536 file), and its ids
run to the dictionary's vocab_size (indic3: 1,287,967), past p1536's 131,072. check_shard.py checks those three against
p1536, so on a good dictionary shard it fails the header, the vocab and the special-id checks. This script runs
check_shard.py's checks unchanged and replaces its p1536 rows (eos_token_id, header slots 3-10, every id < 131072, EOS
at the end, special ids inside a document) with the same checks against the dictionary:

  - the dictionary: the one given with --dictionary (checked by its MANIFEST.json's own sha256), else the frozen entry
    of FROZEN_DICTIONARIES the manifest's dictionary_sha256 names (indic3). Another dictionary FAILs, and its vocab and
    special-id checks are NOT CHECKED.
  - the special ids: the special added tokens of the dictionary's tokenizer_p1536.json and its EOS; for the frozen
    entry, the run's reserved block 130,725..131,071 (G3's) and its EOS, and with --specials-from the special ids below
    130,725 (without it, that row is NOT CHECKED, as in check_shard.py).
  - header slots 3-10: the manifest's dictionary_sha256. Zeros FAIL even with --allow-no-header-sha: the writer stamps
    every dictionary shard (R5 came before #1540).

A tokenizer shard (no dictionary_sha256) gets check_shard.py's rows unchanged. With --dictionary it also FAILs
"dictionary_sha256 is the dictionary given (--dictionary)".

If check_shard.py stops on a dictionary shard (it raises on a streamed shard's cleaning_pipeline.json, whose dedup
overlap is a string), its checks are one FAIL row, "check_shard.py's checks ran to the end", and the dictionary rows
still run. On a tokenizer shard the error is raised, as check_shard.py raises it. On a dictionary shard, a manifest
with no payload_uri, or a dictionary_sha256 that is not a string, is a FAIL row, not an error; with no index_uri, the
EOS and special-id rows are NOT CHECKED.

A held-out shard (shards/heldout_shards.py, #2107) is a dictionary shard that no pipeline run wrote: its manifest has
heldout_input_sha256, and no quality report, cleaning record or F2 set. check_shard.py needs those, so on a held-out shard
heldout_rows() gives its other checks instead: the manifest's own values, the sha256 of every file it names, the index, the .bin
header and size, and the .docs.parquet, whose rows must be consecutive lines of the set. The dictionary rows are the same. In
folder mode the whole set is checked too (heldout_set_rows): heldout_manifests.json, the shard numbers, and every line of the
set once, in file order; with --subset only what some of the shards can show. A manifest that has any of the pipeline's fields
is checked as a pipeline shard.

Keep a held-out set in its own folder (heldout_shards.py's --out), and leave out --expect-dataset-version or give the set's
id: a held-out shard's dataset_version is its set's id, not corpus-v1. In a run's folder with a shards_summary.json, the map
check FAILs the held-out shards as not listed in the summary.

A sha256 compared with another is printed in full when the two differ, and as its first 16 characters when they match.

Like check_shard.py it imports nothing from shards/ or pipeline/, reads the .bin in fixed-size chunks, and prints IDs,
counts and hashes only. It does not re-hash the dictionary's tables (tokenize_stage.Dictionary does). Exit code 1 when a
check fails. Needs numpy, and pyarrow for the .docs.parquet.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("check_shard", HERE / "check_shard.py")  # python -I: no script folder on sys.path
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

PASS, FAIL, NOT_CHECKED = cs.PASS, cs.FAIL, cs.NOT_CHECKED
SPECIAL_LO = cs.SPECIAL_LO
CHUNK = 1 << 22  # tokens read at a time from the .bin (16 MiB)
INDIC3_SHA256 = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"  # teams/02-data-b/pipeline/pins_v1.json
# The frozen dictionaries: vocab, EOS and reserved block as the corpus-v1 run of record gives them
# (teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/pipeline_manifest.json, shards stage).
FROZEN_DICTIONARIES = {INDIC3_SHA256: {"name": "indic3", "vocab_size": 1_287_967, "eos_id": cs.EOS_ID,
                                       "tokenizer_sha256": cs.P1536_SHA256, "block": (SPECIAL_LO, cs.VOCAB)}}
DICTIONARY_FILES = ("MANIFEST.json", "tokenizer_p1536.json")
DIGEST_SKIPS = ("dictionary_sha256", "built_with_encoder_sha256")  # the fields MANIFEST.json's own sha256 leaves out

# check_shard.py's rows that hold p1536's vocab, EOS, specials or header pin; on a dictionary shard each is replaced
EOS_ROW, HEADER_ROW, VOCAB_ROW = "eos_token_id", ".bin header slots 3-10 = tokenizer_sha256", f"every id < vocab {cs.VOCAB}"
P1536_ROWS = {EOS_ROW, HEADER_ROW, VOCAB_ROW, "every document ends with EOS", f"no special id >= {SPECIAL_LO} inside a document",
              f"special ids below {SPECIAL_LO} inside a document"}  # and "none of the N special ids below 130725 ..."
PIN_GIVEN, PIN_FROZEN = "dictionary_sha256 is the dictionary given (--dictionary)", "dictionary_sha256 is a frozen dictionary (indic3)"
TOKENIZER_ROW = "tokenizer_sha256 is the dictionary's tokenizer_p1536.json"
PIN_ROW, ID_ROW, SPECIAL_ROW = ".bin header slots 3-10 = dictionary_sha256", "every id < the dictionary's vocab_size", \
    "no special id of the dictionary inside a document"
STOPPED_ROW = "check_shard.py's checks ran to the end"

# A held-out shard's manifest (heldout_shards.py write_shard), and the pipeline's fields it never has
HELDOUT_KEY, HELDOUT_LIST = "heldout_input_sha256", "heldout_manifests.json"
HELDOUT_FIELDS = ("schema_version", "dataset_version", "shard_id", "format", "token_dtype", "payload_uri", "payload_sha256",
                  "payload_bytes", "index_uri", "index_sha256", "doc_count", "token_count", "eos_token_id", "tokenizer_sha256",
                  "dictionary_sha256", "encoder_sha256", "pack_id", "language", "capability_lane", "split", "heldout_input",
                  HELDOUT_KEY, "heldout_docs", "sample_metadata_uri", "sample_metadata_sha256", "created_by")
PIPELINE_FIELDS = ("quality_report_uri", "quality_report_sha256", "cleaning_pipeline_sha256", "decontam_set_sha256")
HELDOUT_NOTE = "held-out shard: no quality report, cleaning record or F2 set to check"
HELDOUT_STOPPED_ROW = "the held-out shard's checks ran to the end"


def short(v):
    return str(v)[:16]


def shown(expected, observed):
    """expected and observed as a row prints them: in full when they differ (a one-bit change can be past the 16th
    character), else their first 16 characters, as check_shard.py prints them."""
    return (short(expected), short(observed)) if expected == observed else (str(expected), str(observed))


def named_file(folder, m, key):
    """folder / the file name the manifest's key gives, or None when it gives none."""
    uri = m.get(key)
    return folder / Path(uri).name if isinstance(uri, str) and Path(uri).name else None


def dictionary_from(folder):
    """vocab_size, EOS, tokenizer sha256 and special ids of a dictionary folder (make_dictionary_manifest.py), or a
    ValueError. Its MANIFEST.json must carry its own sha256 (dictionary_sha256) and the sha256 of tokenizer_p1536.json."""
    man_path, tok_path = (Path(folder) / name for name in DICTIONARY_FILES)
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        body = {k: v for k, v in man.items() if k not in DIGEST_SKIPS}
    except (OSError, ValueError, AttributeError) as e:
        raise ValueError(f"{man_path.name}: {type(e).__name__}: {e}") from None
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if man.get("dictionary_sha256") != digest:
        raise ValueError(f"{man_path.name}: dictionary_sha256 {man.get('dictionary_sha256')}, its fields give {digest}")
    vocab, eos = man.get("vocab_size"), man.get("eos_token_id")
    if type(vocab) is not int or type(eos) is not int or not 0 <= eos < vocab:
        raise ValueError(f"{man_path.name}: vocab_size {vocab!r}, eos_token_id {eos!r}")
    want = ((man.get("files") or {}).get(DICTIONARY_FILES[1]) or {}).get("sha256")
    got = cs.sha(tok_path) if tok_path.is_file() else None
    if got is None or got != want:
        raise ValueError(f"{DICTIONARY_FILES[1]}: sha256 {got}, {man_path.name} has {want}")
    specials = sorted(set(cs.special_ids_from(tok_path)) | {eos})
    if specials[0] < 0 or specials[-1] >= vocab:
        raise ValueError(f"{DICTIONARY_FILES[1]}: special ids {specials[0]}..{specials[-1]}, outside the vocab {vocab}")
    return {"name": Path(folder).name, "sha256": digest, "vocab_size": vocab, "eos_id": eos, "tokenizer_sha256": got,
            "special_ids": specials}


def frozen(sha256, special_ids=()):
    """The frozen dictionary with this sha256 in dictionary_from()'s shape, or None. Its special ids: the reserved block,
    the EOS, and the special_ids (from --specials-from) below the block."""
    f = FROZEN_DICTIONARIES.get(sha256)
    if f is None:
        return None
    low = {int(i) for i in special_ids if int(i) < f["block"][0]}
    specials = sorted(low | set(range(*f["block"])) | {f["eos_id"]})
    return {"name": f["name"], "sha256": sha256, "vocab_size": f["vocab_size"], "eos_id": f["eos_id"],
            "tokenizer_sha256": f["tokenizer_sha256"], "special_ids": specials, "low_known": bool(low)}


def id_marks(toks, lut, vocab):
    """Largest id and the count of each mark in lut (0 ordinary, 1 special, 2 outside the vocab), in one pass of
    CHUNK tokens at a time: memory stays flat whatever the shard size, and there is no copy of the tokens."""
    top, marks = 0, np.zeros(3, dtype=np.int64)
    clipped = np.empty(min(CHUNK, len(toks)), dtype="<u4")
    for start in range(0, len(toks), CHUNK):
        chunk = toks[start:start + CHUNK]
        top = max(top, int(chunk.max()))
        np.minimum(chunk, vocab, out=clipped[:len(chunk)])  # an id outside the vocab lands on lut[vocab], mark 2
        marks += np.bincount(lut[clipped[:len(chunk)]], minlength=3)
    return top, marks


def dictionary_rows(folder, m, dictionary, special_ids, allow_no_header_sha):
    """The rows that replace check_shard.py's p1536 rows: ({"manifest": rows, "header": rows, "ids": rows}, dictionary
    used or None)."""
    folder, out = Path(folder), {"manifest": [], "header": [], "ids": []}

    def check(where, name, ok, expected="", observed=""):
        status = PASS if ok is True else FAIL if ok is False else NOT_CHECKED
        out[where].append({"check": name, "status": status, "expected": str(expected), "observed": str(observed)})

    pin = m.get("dictionary_sha256")
    named = isinstance(pin, str)  # a list or a dict names no dictionary (and is no key of FROZEN_DICTIONARIES)
    seen = pin if named else f"a {type(pin).__name__}, not a sha256 string"
    known = frozen(pin, special_ids) if named else None
    if dictionary is not None:
        want, got = shown(dictionary["sha256"], seen)
        check("manifest", PIN_GIVEN, pin == dictionary["sha256"], f"{dictionary['name']} {want}", got)
        if pin == dictionary["sha256"]:
            low = {int(i) for i in special_ids if int(i) < SPECIAL_LO}
            known = dict(dictionary, special_ids=sorted(set(dictionary["special_ids"]) | low), low_known=True)
    else:
        check("manifest", PIN_FROZEN, known is not None, "indic3",
              f"{known['name']} {short(pin)}" if known else f"unknown: {seen}")
    eos = known["eos_id"] if known else m.get("eos_token_id")
    if known:
        check("manifest", TOKENIZER_ROW, m.get("tokenizer_sha256") == known["tokenizer_sha256"],
              *shown(known["tokenizer_sha256"], m.get("tokenizer_sha256")))
        check("manifest", EOS_ROW, m.get("eos_token_id") == eos, eos, m.get("eos_token_id"))
    else:
        check("manifest", TOKENIZER_ROW, None, "", f"no dictionary to check against: {short(m.get('tokenizer_sha256'))}")
        check("manifest", EOS_ROW, None, "", f"no dictionary to check against: {m.get('eos_token_id')}")

    def no_file(key):
        return f"the manifest has no {key}" if key not in m else f"{key} {m[key]!r}"

    bp = named_file(folder, m, "payload_uri")
    if bp is None:  # check_shard.py stops on it too (its FAIL row above)
        check("header", PIN_ROW, False, seen, f"no .bin to read: {no_file('payload_uri')}")
        return out, known
    if not bp.is_file():
        return out, known
    head = np.fromfile(bp, dtype="<i4", count=cs.HEADER_BYTES // 4)
    in_header = head[3:11].tobytes().hex() if len(head) >= 11 and head[3:11].any() else None
    if len(head) < 11:
        check("header", PIN_ROW, False, seen, f"{bp.stat().st_size} bytes, no header")
    elif in_header is None:
        note = "; --allow-no-header-sha does not cover a dictionary shard" if allow_no_header_sha else ""
        check("header", PIN_ROW, False, seen, f"zeros (no pin){note}")
    else:
        also = " (the manifest's tokenizer_sha256)" if in_header == m.get("tokenizer_sha256") else ""
        want, got = shown(seen, in_header)
        check("header", PIN_ROW, in_header == pin, want, got + also)
    n_toks = max(bp.stat().st_size - cs.HEADER_BYTES, 0) // 4  # a ragged tail fails check_shard.py's size check
    toks = np.memmap(bp, dtype="<u4", mode="r", offset=cs.HEADER_BYTES, shape=(n_toks,)) if n_toks \
        else np.zeros(0, dtype="<u4")

    idx, tc = None, m.get("token_count")
    ip = named_file(folder, m, "index_uri")
    if ip is not None and ip.is_file():
        try:
            idx = np.load(ip, allow_pickle=False)
        except (ValueError, EOFError, OSError):
            idx = None
    usable = (isinstance(idx, np.ndarray) and idx.ndim == 1 and idx.dtype == np.int64 and len(idx) > 1
              and len(toks) == tc and int(idx[-1]) == tc and bool((idx[1:] > 0).all()) and bool((idx[1:] <= len(toks)).all()))
    last = np.asarray(toks[idx[1:] - 1]) if usable else None
    misaligned = "the index and the .bin do not line up (see the index checks)" if ip is not None \
        else f"no index to read: {no_file('index_uri')}"
    vocab = known["vocab_size"] if known else None
    if known is None:
        check("ids", ID_ROW, None, "", "no dictionary to check against")
    elif not len(toks):
        check("ids", ID_ROW, None, f"< {vocab}", "no tokens")
    else:
        lut = np.zeros(vocab + 1, dtype=np.uint8)  # lut[vocab] stands for every id outside the vocab
        lut[known["special_ids"]] = 1
        lut[vocab] = 2
        top, marks = id_marks(toks, lut, vocab)
        check("ids", ID_ROW, top < vocab, f"< {vocab}", top)
    if usable:
        n_eos = int((last == eos).sum()) if isinstance(eos, int) else 0
        check("ids", "every document ends with EOS", n_eos == len(last), len(last), n_eos)
    else:
        check("ids", "every document ends with EOS", None, "", misaligned)
    if known is None:
        check("ids", SPECIAL_ROW, None, "", "no dictionary to check against")
    elif usable:
        # A special id is allowed only at a document's last position, and only the EOS there (checked above), so the
        # specials inside documents are all specials minus those at the last positions.
        inside = marks - np.bincount(lut[np.minimum(last, vocab)], minlength=3)
        check("ids", SPECIAL_ROW, int(inside[1]) == 0, f"0 (of its {len(known['special_ids'])} special ids)", int(inside[1]))
    else:
        check("ids", SPECIAL_ROW, None, "", misaligned)
    if known is not None and not known["low_known"]:
        check("ids", f"special ids below {SPECIAL_LO} inside a document", None, "", "no --specials-from tokenizer given")
    return out, known


def is_heldout(m):
    """True for a manifest of heldout_shards.py. One that has any of the pipeline's fields is a pipeline shard, so adding
    heldout_input_sha256 to a manifest does not turn the pipeline's checks off."""
    return HELDOUT_KEY in m and not any(k in m for k in PIPELINE_FIELDS)


def row(name, ok, expected="", observed=""):
    """One result in check_shard.py's shape; ok None is NOT CHECKED."""
    status = PASS if ok is True else FAIL if ok is False else NOT_CHECKED
    return {"check": name, "status": status, "expected": str(expected), "observed": str(observed)}


def heldout_rows(folder, shard_id, m, require_files=False, expect_dataset_version=None, expect_tokenizer=None, **_):
    """check_shard.py's checks that apply to a held-out shard, under its row names; the rows that depend on the dictionary
    are dictionary_rows(). require_files as in check_shard.run_checks."""
    folder, rows = Path(folder), []

    def check(*a):
        rows.append(row(*a))

    def is_sha(v):
        return isinstance(v, str) and len(v) == 64 and not set(v) - set("0123456789abcdef")

    # 1. Manifest fields
    tc, dc, n_set = m.get("token_count"), m.get("doc_count"), m.get("heldout_docs")
    check("manifest file sha256 (recorded)", True, "", cs.sha(folder / f"{shard_id}.json"))
    missing, extra = sorted(set(HELDOUT_FIELDS) - set(m)), sorted(set(m) - set(HELDOUT_FIELDS))
    check("all held-out manifest fields present", not missing, "none missing", missing or "none missing")
    check("no fields outside the held-out manifest", not extra, "none extra", extra or "none extra")
    empty = [k for k, v in m.items() if v is None or v == "" or (isinstance(v, str) and v.startswith("<"))]
    check("no empty or placeholder values", not empty, "none", empty or "none")
    malformed = [k for k in ("dictionary_sha256", "encoder_sha256", HELDOUT_KEY) if not is_sha(m.get(k))]
    check(f"dictionary_sha256, encoder_sha256 and {HELDOUT_KEY} are 64 hex characters", not malformed, "64 hex characters",
          malformed or "all three")
    for key, want in (("schema_version", "shard-v1"), ("format", "brahmic_u32_v2+doc_index"), ("token_dtype", "uint32")):
        check(key, m.get(key) == want, want, m.get(key))
    if expect_tokenizer:
        check(f"tokenizer_sha256 is {cs.FROZEN_TOKENIZERS.get(expect_tokenizer) or short(expect_tokenizer)}",
              m.get("tokenizer_sha256") == expect_tokenizer, *shown(expect_tokenizer, m.get("tokenizer_sha256")))
    want = expect_dataset_version or m.get("pack_id")
    check(f"dataset_version is {want}", m.get("dataset_version") == want, want, m.get("dataset_version"))  # the set's id, as pack_id
    check("split is validation", m.get("split") == "validation", "validation", m.get("split"))
    pack = str(m.get("pack_id"))
    number = shard_id[len(pack) + len("-validation-"):]
    ok = shard_id == f"{pack}-validation-{number}" and len(number) == 6 and number.isdecimal() and m.get("shard_id") == shard_id
    check("shard_id = <pack_id>-validation-<6 digits>", ok, f"{pack}-validation-NNNNNN", m.get("shard_id"))
    writer = str(m.get("created_by"))
    check("created_by is a full git commit hash", len(writer) == 40 and not set(writer) - set("0123456789abcdef"), "40 hex characters",
          writer[:40])
    counts_ok = all(type(v) is int and v > 0 for v in (tc, dc, n_set)) and dc <= n_set
    check("token_count, doc_count and heldout_docs are counts, doc_count <= heldout_docs", counts_ok, "whole numbers above 0",
          f"{tc!r}, {dc!r}, {n_set!r}")
    if not counts_ok:  # every check below needs them
        return rows
    size = cs.HEADER_BYTES + 4 * tc
    check("payload_bytes = 1024 + 4 x token_count", m.get("payload_bytes") == size, size, m.get("payload_bytes"))
    check("shard within 2^26 tokens, or one document", tc <= 2**26 or dc == 1, f"<= {2**26}", tc)

    # 2. The sha256 of every file the manifest names
    found = {}
    for name in ("payload", "index", "sample_metadata"):
        path, want = named_file(folder, m, f"{name}_uri"), m.get(f"{name}_sha256")
        label = f"{name}_sha256 ({path.name if path else 'no file named'})"
        if path is not None and path.is_file():
            found[name], got = path, cs.sha(path)
            check(label, got == want, *shown(want, got))
        else:
            check(label, False if require_files or path is None else None, short(want), "file not present")

    # 3. The index
    lens = None
    if "index" in found:
        try:
            idx = np.load(found["index"], allow_pickle=False)
        except (ValueError, EOFError, OSError) as e:
            idx = None
            check("index can be read", False, "readable .npy", f"{type(e).__name__}: {e}")
        if idx is not None:
            ok = isinstance(idx, np.ndarray) and idx.ndim == 1 and idx.dtype == np.int64 and len(idx) > 1
            check("index is a one-dimensional int64 array", ok, "1D int64",
                  f"shape={getattr(idx, 'shape', None)}, dtype={getattr(idx, 'dtype', None)}")
            if ok:
                lens = np.diff(idx)
                check("index length = doc_count + 1", len(idx) == dc + 1, dc + 1, len(idx))
                check("index starts at 0", int(idx[0]) == 0, 0, int(idx[0]))
                check("index ends at token_count", int(idx[-1]) == tc, tc, int(idx[-1]))
                check("every document has >= 2 tokens (text + EOS)", bool((lens >= 2).all()), ">= 2", int(lens.min()))
    else:
        check("index checks", None, "", "index not present")

    # 4. The .bin's size and header (its pin, ids and EOS are dictionary_rows)
    if "payload" in found:
        got = found["payload"].stat().st_size
        check(".bin size = payload_bytes", got == m.get("payload_bytes"), m.get("payload_bytes"), got)
        head = np.fromfile(found["payload"], dtype="<i4", count=cs.HEADER_BYTES // 4)
        seen = head[:3].tolist()
        check(".bin header magic, version and token count", seen == [cs.MAGIC, cs.VERSION, tc], [cs.MAGIC, cs.VERSION, tc], seen)
        check(".bin header slots 11-255 are zeros", len(head) == cs.HEADER_BYTES // 4 and not head[11:].any(), "zeros",
              f"{np.count_nonzero(head[11:])} of {len(head[11:])} slots are not zero")
    else:
        check(".bin size and header", None, "", ".bin not present")

    # 5. The .docs.parquet
    if "sample_metadata" in found:
        import pyarrow.parquet as pq
        try:
            t = pq.read_table(found["sample_metadata"])
            cols = [c for c in ("doc_id", "input_row", "n_tokens") if c in t.column_names]
            check("docs.parquet has doc_id, input_row and n_tokens", len(cols) == 3, "all three", cols)
        except (OSError, ValueError) as e:
            cols = []
            check("docs.parquet can be read", False, "readable parquet", f"{type(e).__name__}: {e}")
        if len(cols) == 3:
            ids, lines = t.column("doc_id"), t.column("input_row").to_numpy()
            check("docs.parquet rows = doc_count", len(t) == dc, dc, len(t))
            check("docs.parquet doc_ids unique", len(ids.unique()) == len(ids), len(ids), len(ids.unique()))
            if lens is not None:
                same = np.array_equal(t.column("n_tokens").to_numpy(), lens)
                check("docs.parquet n_tokens = index lengths", same, "equal", "equal" if same else "differ")
            ok = len(lines) > 0 and bool((np.diff(lines) == 1).all()) and int(lines[0]) >= 0 and int(lines[-1]) < n_set
            check("docs.parquet input_row: consecutive lines of the set", ok, f"within 0..{n_set - 1}",
                  f"{lines[0]}..{lines[-1]}" if len(lines) else "no rows")
    else:
        check(".docs.parquet checks", None, "", ".docs.parquet not present")
    return rows


def heldout_set_rows(folder, shard_ids, subset=False):
    """The checks over all of a held-out set's shards in a folder. subset: some of its shards are not here, so the shard
    numbers and the set's lines are NOT CHECKED, and the manifest list may name others."""
    folder, rows = Path(folder), []
    files = {f"{sid}.json": cs.sha(folder / f"{sid}.json") for sid in shard_ids}
    ms = [json.loads((folder / name).read_text(encoding="utf-8")) for name in files]
    try:
        listed = {e["path"]: e["sha256"] for e in json.loads((folder / HELDOUT_LIST).read_text(encoding="utf-8"))}
        wrong = sorted(n for n in files if listed.get(n) != files[n]) + ([] if subset else sorted(set(listed) - set(files)))
        seen = wrong or f"{len(files)} manifest(s)"
    except (OSError, ValueError, TypeError, KeyError) as e:  # written after every shard: without it the set is not finished
        wrong, seen = True, f"{type(e).__name__}: {e}"
    rows.append(row(f"{HELDOUT_LIST} lists every shard's manifest and its sha256", not wrong, "each manifest", seen))
    keys = ("pack_id", "heldout_input", HELDOUT_KEY, "heldout_docs", "tokenizer_sha256", "dictionary_sha256", "encoder_sha256")
    differ = [k for k in keys if len({json.dumps(m.get(k)) for m in ms}) > 1]
    rows.append(row("one set, input file, dictionary and encoder in every shard", not differ, "the same in each", differ or "the same"))
    numbers, lines_row = "the shards are numbered from 000000 with no gap", "every line of the set is written once, in file order"
    if subset:
        return rows + [row(name, None, "", "--subset") for name in (numbers, lines_row)]
    got, want = [sid[-6:] for sid in shard_ids], [f"{i:06d}" for i in range(len(shard_ids))]
    rows.append(row(numbers, got == want, f"{want[0]}..{want[-1]}", f"{got[0]}..{got[-1]}, {len(got)} shard(s)"))
    n_set, lines = ms[0].get("heldout_docs"), []
    try:
        import pyarrow.parquet as pq
        for m in ms:
            lines.append(pq.read_table(named_file(folder, m, "sample_metadata_uri"), columns=["input_row"]).column(0).to_numpy())
        lines = np.concatenate(lines)
        ok = type(n_set) is int and np.array_equal(lines, np.arange(n_set))
        seen = f"{len(lines)} rows" + ("" if ok or len(lines) != n_set else ", not 0, 1, 2, ...")
    except (OSError, ValueError, TypeError, KeyError) as e:
        ok, seen = False, f"{type(e).__name__}: {e}"
    rows.append(row(lines_row, ok, f"{n_set} lines", seen))
    return rows


def run_checks(folder, shard_id, dictionary=None, special_ids=(), allow_no_header_sha=False, **kw):
    """check_shard.run_checks, with its p1536 rows replaced by the dictionary's on a dictionary shard (module docstring).

    dictionary: dictionary_from(<folder>), or None for the frozen entry the manifest names. Other keywords as
    check_shard.run_checks. On a held-out shard heldout_rows() takes the place of check_shard.run_checks."""
    kw.update(special_ids=special_ids, allow_no_header_sha=allow_no_header_sha)
    m = json.loads((Path(folder) / f"{shard_id}.json").read_text())
    if "dictionary_sha256" not in m:  # a tokenizer shard: check_shard.py's rows, unchanged
        rows = cs.run_checks(folder, shard_id, **kw)
        if dictionary is not None:
            rows.append({"check": PIN_GIVEN, "status": FAIL, "expected": f"{dictionary['name']} {dictionary['sha256']}",
                         "observed": "none: a tokenizer shard"})
        return rows
    heldout = is_heldout(m)
    try:
        base = heldout_rows(folder, shard_id, m, **kw) if heldout else cs.run_checks(folder, shard_id, **kw)
    except Exception as e:  # noqa: BLE001  (reported as a FAIL row; the dictionary rows below still run)
        base = [row(HELDOUT_STOPPED_ROW if heldout else STOPPED_ROW, False, "no error", f"{type(e).__name__}: {e}")]
    mine, _ = dictionary_rows(folder, m, dictionary, special_ids, allow_no_header_sha)
    anchors = {EOS_ROW: "manifest", HEADER_ROW: "header", VOCAB_ROW: "ids"}
    rows, placed = [], set()
    for r in base:
        where = anchors.get(r["check"])
        if where:
            rows += mine[where]
            placed.add(where)
        elif r["check"] not in P1536_ROWS and not (r["check"].startswith("none of the ") and r["check"].endswith(
                f"special ids below {SPECIAL_LO} inside a document")):
            rows.append(r)
    for where in ("manifest", "header", "ids"):  # check_shard.py stopped before its row, or had none (no .bin)
        if where not in placed:
            rows += mine[where]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("shard_id", nargs="?", help="one shard; leave out to check every shard in the folder and the map")
    ap.add_argument("--dictionary", type=Path, metavar="FOLDER",
                    help="the dictionary folder (MANIFEST.json, tokenizer_p1536.json); default: the frozen entry the shard names")
    ap.add_argument("--json", type=Path, help="also write the results here")
    ap.add_argument("--expect-tokenizer", choices=["p1536", "C3"],
                    help="the frozen tokenizer the shard must name (default: either)")
    ap.add_argument("--expect-dataset-version", help="the dataset_version every manifest must name, e.g. corpus-v1")
    ap.add_argument("--specials-from", type=Path, metavar="TOKENIZER_JSON",
                    help="a tokenizer.json to read the special ids from (p1536 or C3: the same special ids)")
    ap.add_argument("--summary", type=Path, help=f"run_shards.py's summary (default: <folder>/{cs.SUMMARY}, if there)")
    ap.add_argument("--subset", action="store_true", help="the folder holds only some of the run's shards")
    ap.add_argument("--verbose", action="store_true", help="print every check, not only the ones that did not pass")
    ap.add_argument("--allow-no-header-sha", action="store_true",
                    help="tokenizer shards written before R5 (no tokenizer sha256 in header slots 3-10): NOT CHECKED there, "
                         "not FAIL; never a dictionary shard")
    ap.add_argument("--require-lineage", action="store_true",
                    help="the release profile, as in check_shard.py: every .docs.parquet carries each document's lineage")
    a = ap.parse_args(argv)
    try:
        dictionary = dictionary_from(a.dictionary) if a.dictionary else None
    except ValueError as e:
        ap.exit(2, f"check_dictionary_shard: --dictionary {a.dictionary.name}: {e}\n")
    expect = {v: k for k, v in cs.FROZEN_TOKENIZERS.items()}.get(a.expect_tokenizer)
    specials = cs.special_ids_from(a.specials_from) if a.specials_from else ()
    kw = dict(dictionary=dictionary, expect_tokenizer=expect, special_ids=specials,
              expect_dataset_version=a.expect_dataset_version, allow_no_header_sha=a.allow_no_header_sha,
              require_lineage=a.require_lineage)

    def heldout(sid):
        return is_heldout(json.loads((a.folder / f"{sid}.json").read_text(encoding="utf-8")))

    if a.shard_id:  # one shard: every check printed
        rows = run_checks(a.folder, a.shard_id, **kw)
        cs.print_rows(rows, True)
        counts = cs.tally(rows)
        print(counts)
        if heldout(a.shard_id):
            print(HELDOUT_NOTE)
        if a.json:
            a.json.write_text(json.dumps({"shard_id": a.shard_id, "checks": rows, "counts": counts}, indent=2) + "\n")
        return 1 if counts[FAIL] else 0

    ids = cs.shard_ids_in(a.folder)
    if not ids:
        print(f"no shard manifest in {a.folder}")
        return 1
    result, total = {"shards": {}, "map": None}, {PASS: 0, FAIL: 0, NOT_CHECKED: 0}
    held = [sid for sid in ids if heldout(sid)]
    for sid in ids:
        rows = run_checks(a.folder, sid, require_files=True, **kw)
        counts = cs.tally(rows)
        result["shards"][sid] = {"checks": rows, "counts": counts}
        print(f"{sid}: {counts[PASS]} PASS, {counts[FAIL]} FAIL, {counts[NOT_CHECKED]} NOT CHECKED"
              + (f" ({HELDOUT_NOTE})" if sid in held else ""))
        cs.print_rows(rows, a.verbose)
        for k in total:
            total[k] += counts[k]
    if held:
        rows = heldout_set_rows(a.folder, held, subset=a.subset)
        counts = cs.tally(rows)
        result["heldout_set"] = {"checks": rows, "counts": counts}
        print(f"held-out set: {counts[PASS]} PASS, {counts[FAIL]} FAIL, {counts[NOT_CHECKED]} NOT CHECKED")
        cs.print_rows(rows, a.verbose)
        for k in total:
            total[k] += counts[k]
    summary_path = a.summary or a.folder / cs.SUMMARY
    if summary_path.exists():
        rows = cs.run_map_checks(a.folder, json.loads(summary_path.read_text(encoding="utf-8")), subset=a.subset)
        counts = cs.tally(rows)
        result["map"] = {"summary": str(summary_path), "checks": rows, "counts": counts}
        print(f"map ({summary_path.name}): {counts[PASS]} PASS, {counts[FAIL]} FAIL, {counts[NOT_CHECKED]} NOT CHECKED")
        cs.print_rows(rows, a.verbose)
        for k in total:
            total[k] += counts[k]
    elif len(held) < len(ids):  # held-out shards come from no run, so they have no map
        print(f"map: NOT CHECKED, no {cs.SUMMARY} (give --summary)")
        total[NOT_CHECKED] += 1
    print(f"{len(ids)} shard(s): {total}")
    if a.json:
        result["counts"] = total
        a.json.write_text(json.dumps(result, indent=2) + "\n")
    return 1 if total[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
