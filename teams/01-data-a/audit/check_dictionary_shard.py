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
post_role = cs.post_role  # the role-aware checks, loaded by check_shard.py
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


ROLE_PIN = "dictionary_sha256 is the dictionary given or a frozen one (--role)"
GIVEN_TOKENIZER_ROW = "the tokenizer.json given is the dictionary's tokenizer_p1536.json (--role)"


def role_rows(folder, shard_id, m, dictionary, special_ids, tokenizer_json, require_files):
    """--role: a post-training shard's checks (post_training_role.py) with this dictionary's vocab, EOS and header pin. A
    manifest with no dictionary_sha256 is a tokenizer shard: the p1536 path of check_shard.py, unchanged."""
    if tokenizer_json is None:
        raise ValueError("role: give tokenizer_json (the dictionary's tokenizer_p1536.json, or --specials-from)")
    if "dictionary_sha256" not in m:
        rows = cs.run_checks(folder, shard_id, role=True, tokenizer_json=tokenizer_json, require_files=require_files)
        if dictionary is not None:
            rows.append({"check": PIN_GIVEN, "status": FAIL, "expected": f"{dictionary['name']} {dictionary['sha256']}",
                         "observed": "none: a tokenizer shard"})
        return rows
    pin = m["dictionary_sha256"]
    known = dictionary if dictionary is not None else (frozen(pin, special_ids) if isinstance(pin, str) else None)
    if known is None:
        return [{"check": ROLE_PIN, "status": FAIL, "expected": "the dictionary given or a frozen one", "observed": str(pin)[:16]}]
    rows = [{"check": ROLE_PIN, "status": PASS if pin == known["sha256"] else FAIL, "expected": known["sha256"][:16] if pin == known["sha256"]
             else known["sha256"], "observed": str(pin)[:16] if pin == known["sha256"] else str(pin)}]
    # The dictionary pins its own tokenizer (known["tokenizer_sha256"]): the manifest and the file the allow-list is derived from must both be
    # that one, else another tokenizer with other chat-marker ids would give an allow-list the dictionary does not have.
    want_tok = known["tokenizer_sha256"]
    got_man, got_file = m.get("tokenizer_sha256"), post_role.sha(tokenizer_json)
    rows += [{"check": TOKENIZER_ROW, "status": PASS if got_man == want_tok else FAIL, "expected": shown(want_tok, got_man)[0],
              "observed": shown(want_tok, got_man)[1]},
             {"check": GIVEN_TOKENIZER_ROW, "status": PASS if got_file == want_tok else FAIL, "expected": shown(want_tok, got_file)[0],
              "observed": shown(want_tok, got_file)[1]}]
    return rows + post_role.run_checks(folder, shard_id, tokenizer_json, eos_id=known["eos_id"], vocab_size=known["vocab_size"],
                                       header_sha256=known["sha256"], require_files=require_files)


def run_checks(folder, shard_id, dictionary=None, special_ids=(), allow_no_header_sha=False, role=False, tokenizer_json=None, **kw):
    """check_shard.run_checks, with its p1536 rows replaced by the dictionary's on a dictionary shard (module docstring).

    dictionary: dictionary_from(<folder>), or None for the frozen entry the manifest names. Other keywords as
    check_shard.run_checks.
    role: a post-training shard (post_training_role.py): the dictionary's vocab, EOS and pin, the allow-list derived from
    tokenizer_json. Off, a manifest that has a role is refused with one row, as in check_shard.py."""
    kw.update(special_ids=special_ids, allow_no_header_sha=allow_no_header_sha)
    m = json.loads((Path(folder) / f"{shard_id}.json").read_text())
    if role:
        return role_rows(folder, shard_id, m, dictionary, special_ids, tokenizer_json, kw.get("require_files", False)) \
            if post_role.is_post_training(m) else post_role.no_role_rows()
    if post_role.is_post_training(m):
        return post_role.refusal_rows(m)
    if "dictionary_sha256" not in m:  # a tokenizer shard: check_shard.py's rows, unchanged
        rows = cs.run_checks(folder, shard_id, **kw)
        if dictionary is not None:
            rows.append({"check": PIN_GIVEN, "status": FAIL, "expected": f"{dictionary['name']} {dictionary['sha256']}",
                         "observed": "none: a tokenizer shard"})
        return rows
    try:
        base = cs.run_checks(folder, shard_id, **kw)
    except Exception as e:  # noqa: BLE001  (reported as a FAIL row; the dictionary rows below still run)
        base = [{"check": STOPPED_ROW, "status": FAIL, "expected": "no error", "observed": f"{type(e).__name__}: {e}"}]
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
    ap.add_argument("--role", action="store_true",
                    help="post-training shards (SFT, RL prompt pool, DPO): the role-aware checks of post_training_role.py, with the "
                         "allow-list derived from the dictionary's tokenizer_p1536.json (--dictionary) or --specials-from. Without "
                         "it a manifest that has a role is refused")
    ap.add_argument("--require-lineage", action="store_true",
                    help="the release profile, as in check_shard.py: every .docs.parquet carries each document's lineage")
    a = ap.parse_args(argv)
    if a.role and a.require_lineage:
        ap.error("--role cannot be combined with --require-lineage: the lineage profile is a rule of pretraining shards (source_file, source_row, source_family) and a post-training shard carries none, so it would be skipped without a word; check the folder with --role alone, or a pretraining folder with --require-lineage alone")
    if a.role and a.dictionary is None and a.specials_from is None:
        ap.error("--role needs --dictionary <folder> or --specials-from <tokenizer.json> (the allow-list is derived from the tokenizer)")
    try:
        dictionary = dictionary_from(a.dictionary) if a.dictionary else None
    except ValueError as e:
        ap.exit(2, f"check_dictionary_shard: --dictionary {a.dictionary.name}: {e}\n")
    expect = {v: k for k, v in cs.FROZEN_TOKENIZERS.items()}.get(a.expect_tokenizer)
    specials = cs.special_ids_from(a.specials_from) if a.specials_from else ()
    kw = dict(dictionary=dictionary, expect_tokenizer=expect, special_ids=specials,
              expect_dataset_version=a.expect_dataset_version, allow_no_header_sha=a.allow_no_header_sha, role=a.role,
              tokenizer_json=a.specials_from or (a.dictionary / DICTIONARY_FILES[1] if a.dictionary else None),
              require_lineage=a.require_lineage)

    if a.shard_id:  # one shard: every check printed
        rows = run_checks(a.folder, a.shard_id, **kw)
        cs.print_rows(rows, True)
        counts = cs.tally(rows)
        print(counts)
        if a.json:
            a.json.write_text(json.dumps({"shard_id": a.shard_id, "checks": rows, "counts": counts}, indent=2) + "\n")
        return 1 if counts[FAIL] else 0

    ids = cs.shard_ids_in(a.folder)
    if not ids:
        print(f"no shard manifest in {a.folder}")
        return 1
    result, total = {"shards": {}, "map": None}, {PASS: 0, FAIL: 0, NOT_CHECKED: 0}
    for sid in ids:
        rows = run_checks(a.folder, sid, require_files=True, **kw)
        counts = cs.tally(rows)
        result["shards"][sid] = {"checks": rows, "counts": counts}
        print(f"{sid}: {counts[PASS]} PASS, {counts[FAIL]} FAIL, {counts[NOT_CHECKED]} NOT CHECKED")
        cs.print_rows(rows, a.verbose)
        for k in total:
            total[k] += counts[k]
    summary_path = a.summary or a.folder / cs.SUMMARY
    if a.role:  # a run summary (run_shards.py) belongs to a pretraining run: a post-training folder has none to read
        print("map: not applicable with --role (no run summary is read)")
    elif summary_path.exists():
        rows = cs.run_map_checks(a.folder, json.loads(summary_path.read_text(encoding="utf-8")), subset=a.subset)
        counts = cs.tally(rows)
        result["map"] = {"summary": str(summary_path), "checks": rows, "counts": counts}
        print(f"map ({summary_path.name}): {counts[PASS]} PASS, {counts[FAIL]} FAIL, {counts[NOT_CHECKED]} NOT CHECKED")
        cs.print_rows(rows, a.verbose)
        for k in total:
            total[k] += counts[k]
    else:
        print(f"map: NOT CHECKED, no {cs.SUMMARY} (give --summary)")
        total[NOT_CHECKED] += 1
    print(f"{len(ids)} shard(s): {total}")
    if a.json:
        result["counts"] = total
        a.json.write_text(json.dumps(result, indent=2) + "\n")
    return 1 if total[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
