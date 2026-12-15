"""Unigram counts of a shard set, in Team 3's counts format, for the output head's log-prior (#1989).

Counts every token id in the shard-v1 shards of one split and writes the counts file that Team 5's
``week2/unigram.py`` ``load_counts`` reads (Team 3's format, ``teams/03-tokenizer/counts/README.md``):

* ``total``: one raw count per id, for all ``--vocab-size`` ids. No weights, no smoothing. EOS is counted as the
  shards hold it (one after each document), so the trainer's ``add_eos_per_document`` must stay false.
* ``summary``: ``docs``, ``tokens``, ``ids_seen``, ``ids_zero``, ``special_ids_seen``.
* ``sources``: one receipt per shard: the sha256 and size of its .bin, its docs and tokens, and its pack, lane and
  language.
* ``special_ids``: the added tokens marked special in ``--tokenizer``. ``eos_id`` must be one of them.
* ``tokenizer_sha256``: the dictionary's sha256 (Team 3 on #1989), so the file is refused for any other dictionary.
* ``shards``: the pins of the shard set: split, dictionary, base tokenizer, encoder, shard list and catalog sha256.

Every pin is an argument with no default (TSAI, 6 Dec: no stage values in code). Which shards are counted is TSAI's
call (#1989, question 1). ``--shard-list-sha256`` names the set, and any other set is refused.

The shards are found and checked by Team 6's ``dataio.mixture.shards.read_shards``, the mixture loader's own reader:
the dictionary in each manifest and .bin header, one encoder for the set, the index, and EOS at the end of every
document. Each .bin is then read once, in chunks: its sha256 must equal the manifest's ``payload_sha256`` (the
check of the loader's ``verify: full``), and its ids are counted. An id at or above ``--vocab-size`` is refused.

The total follows the shard sizes, not the lane weights of a stage config. The trainer uses the raw total
(``source_weighting: raw_total``), so a weighted prior would need another file.

Duplicate rows (optional, Team 12 on #2012): a dictionary can hold rows that repeat an earlier row's bytes. The final
dictionary has 85,488, listed in its ``duplicate_rows.tsv`` with the first id that has the same bytes. Its encoder
writes the listed id for a unit that has a row, and the first id (a p1536 id for most of them) only through its
fallback (Team 1's audit, #1519), so both ids can have counts. With ``--duplicate-rows`` and
``--duplicate-rows-sha256``, ``summary`` adds ``duplicate_ids``, ``duplicate_ids_seen`` and ``duplicate_tokens`` for
the listed ids, and ``duplicate_first_ids``, ``duplicate_first_ids_seen`` and ``duplicate_first_tokens`` for their
distinct first ids. It only reports: ``total`` stays per id, because whether a duplicate counts as its first id waits
on TSAI's decision on #2055.

    python unigram_counts.py --roots <shard folder> [<shard folder> ...] --split train \\
        --dictionary-sha256 <sha256> --tokenizer <tokenizer.json> --tokenizer-sha256 <sha256> \\
        --eos-id <id> --vocab-size <rows> --shard-list-sha256 <sha256> --out <counts.json> \\
        [--duplicate-rows <duplicate_rows.tsv> --duplicate-rows-sha256 <sha256>]

The last line printed is the ``model.kas_prior`` entry for the run config: the file's path, its sha256 and the
dictionary's sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

TEAMS = Path(__file__).resolve().parents[2]
PERFORMANCE = TEAMS / "06-performance"
if str(PERFORMANCE) not in sys.path:
    sys.path.insert(0, str(PERFORMANCE))

from dataio.loader import HEADER_BYTES  # noqa: E402
from dataio.mixture.shards import catalog_sha256, check_sha256, manifest_sha256, read_shards  # noqa: E402

CHUNK_IDS = 1 << 24  # ids per read: 64 MiB of uint32


def lf_sha256(path: Path) -> str:
    """sha256 of a text file with CRLF read as LF, so a checkout with CRLF line ends gives the same value."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def special_ids(tokenizer: Path, expected_sha256: str) -> list[int]:
    """The ids of the added tokens marked special in a tokenizer.json whose sha256 is ``expected_sha256``."""
    raw = Path(tokenizer).read_bytes()
    found = hashlib.sha256(raw).hexdigest()
    if found != expected_sha256:
        raise ValueError(f"{tokenizer}: sha256 {found}, expected {expected_sha256}")
    return sorted(a["id"] for a in json.loads(raw)["added_tokens"] if a["special"])


def duplicate_ids(path: Path, expected_sha256: str, vocab_size: int) -> dict[int, int]:
    """{later id: first id with the same bytes} from a duplicate_rows.tsv whose sha256 is ``expected_sha256``
    (#1510's format: a header line ``id<TAB>first_id_with_same_bytes``, then two ids per line)."""
    raw = Path(path).read_bytes()
    found = hashlib.sha256(raw).hexdigest()
    if found != expected_sha256:
        raise ValueError(f"{path}: sha256 {found}, expected {expected_sha256}")
    lines = raw.decode("utf-8").splitlines()
    if not lines or lines[0].split("\t") != ["id", "first_id_with_same_bytes"]:
        raise ValueError(f"{path}: not a duplicate_rows.tsv (header id, first_id_with_same_bytes)")
    pairs = {}
    for n, line in enumerate(lines[1:], start=2):
        if not line:
            continue
        later, first = (int(x) for x in line.split("\t"))
        if not 0 <= first < later < vocab_size or later in pairs:
            raise ValueError(f"{path} line {n}: {later} {first} is not a new id after its first id, below {vocab_size}")
        pairs[later] = first
    return pairs


def count_shard(shard, vocab_size: int) -> np.ndarray:
    """The count of each id in one shard's .bin, read once: the whole file is hashed and must equal the manifest's
    payload_sha256; the ids after the header are counted. Raises ValueError naming the shard."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    digest = hashlib.sha256()
    seen = 0
    with Path(shard.bin_path).open("rb") as f:
        header = f.read(HEADER_BYTES)
        digest.update(header)
        while block := f.read(4 * CHUNK_IDS):
            digest.update(block)
            if len(block) % 4:
                raise ValueError(f"shard {shard.shard_id}: .bin payload is not whole uint32 ids")
            ids = np.frombuffer(block, dtype="<u4")
            top = int(ids.max())
            if top >= vocab_size:
                raise ValueError(f"shard {shard.shard_id}: id {top} is not below the vocab size {vocab_size}")
            counts += np.bincount(ids, minlength=vocab_size)
            seen += len(ids)
    if digest.hexdigest() != shard.payload_sha256:
        raise ValueError(f"shard {shard.shard_id}: .bin sha256 {digest.hexdigest()} differs from payload_sha256")
    if seen != shard.token_count:
        raise ValueError(f"shard {shard.shard_id}: {seen} ids in the .bin, manifest token_count {shard.token_count}")
    return counts


def build(
    roots,
    *,
    split: str,
    dictionary_sha256: str,
    tokenizer: Path,
    tokenizer_sha256: str,
    eos_id: int,
    vocab_size: int,
    shard_list_sha256: str,
    duplicate_rows: Path | None = None,
    duplicate_rows_sha256: str | None = None,
) -> dict:
    """The counts file as a dict (see the module docstring). Every argument is required, except the pair
    ``duplicate_rows`` and ``duplicate_rows_sha256``, which are given together or not at all."""
    for value, what in (
        (dictionary_sha256, "--dictionary-sha256"),
        (tokenizer_sha256, "--tokenizer-sha256"),
        (shard_list_sha256, "--shard-list-sha256"),
    ):
        check_sha256(value, what)
    if vocab_size <= 0:
        raise ValueError(f"--vocab-size must be positive, got {vocab_size}")
    specials = special_ids(tokenizer, tokenizer_sha256)
    if eos_id not in specials:
        raise ValueError(f"--eos-id {eos_id} is not a special token of {tokenizer}")
    if specials[-1] >= vocab_size:
        raise ValueError(f"special id {specials[-1]} is not below the vocab size {vocab_size}")
    if (duplicate_rows is None) != (duplicate_rows_sha256 is None):
        raise ValueError("--duplicate-rows and --duplicate-rows-sha256 are given together or not at all")
    duplicates = {}
    if duplicate_rows is not None:
        duplicates = duplicate_ids(
            duplicate_rows, check_sha256(duplicate_rows_sha256, "--duplicate-rows-sha256"), vocab_size
        )

    shards = read_shards(roots, tokenizer_sha256, eos_id, split, verify="size", dictionary_sha256=dictionary_sha256)
    found = manifest_sha256(shards)
    if found != shard_list_sha256:
        raise ValueError(
            f"the {len(shards)} {split} shards under the roots have shard list sha256 {found}, "
            f"not --shard-list-sha256 {shard_list_sha256}: this is another shard set"
        )

    total = np.zeros(vocab_size, dtype=np.int64)
    sources = {}
    for shard in shards:
        counts = count_shard(shard, vocab_size)
        total += counts
        sources[shard.shard_id] = {
            "sha256": shard.payload_sha256,
            "bytes": Path(shard.bin_path).stat().st_size,
            "docs": shard.doc_count,
            "tokens": shard.token_count,
            "distinct_ids": int(np.count_nonzero(counts)),
            "pack": shard.pack_id,
            "lane": shard.lane,
            "language": shard.language,
        }

    seen = total > 0
    summary = {
        "tokens": int(total.sum()),
        "ids_seen": int(seen.sum()),
        "ids_zero": int(vocab_size - seen.sum()),
        "special_ids_seen": int(seen[specials].sum()),
        "docs": sum(s.doc_count for s in shards),
    }
    if duplicate_rows is not None:  # reported only; total stays per id until TSAI decides #2055
        later = np.array(sorted(duplicates), dtype=np.int64)
        first = np.array(sorted(set(duplicates.values())), dtype=np.int64)
        summary.update(
            duplicate_ids=len(later),
            duplicate_ids_seen=int(seen[later].sum()),
            duplicate_tokens=int(total[later].sum()),
            duplicate_first_ids=len(first),
            duplicate_first_ids_seen=int(seen[first].sum()),
            duplicate_first_tokens=int(total[first].sum()),
        )
    out = {
        "_comment": (
            "Token counts of a shard set, for the output head's unigram log-prior (#1989). Made by "
            "teams/04-ke2/src/unigram_counts.py in Team 3's counts format (teams/03-tokenizer/counts/README.md). "
            "`total[i]` is the raw count of id i over every shard in `sources`: no weights (it follows the shard "
            "sizes, not the lane weights of a stage config), no smoothing. EOS is counted as the shards hold it, "
            "one after each document, so add_eos_per_document must stay false."
        ),
        "tokenizer_sha256": dictionary_sha256,
        "vocab_size": vocab_size,
        "special_ids": specials,
        "eos_id": eos_id,
        "summary": summary,
        "duplicate_rows": (
            {"sha256": duplicate_rows_sha256, "ids": len(duplicates)} if duplicate_rows is not None else None
        ),
        "shards": {
            "split": split,
            "count": len(shards),
            "dictionary_sha256": dictionary_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "encoder_sha256": shards[0].encoder_sha256,
            "shard_list_sha256": found,
            "catalog_sha256": catalog_sha256(shards),
            "reader": "dataio.mixture.shards.read_shards, then each .bin hashed and counted",
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "unigram_counts.py_sha256_lf": lf_sha256(Path(__file__)),
            "shards.py_sha256_lf": lf_sha256(PERFORMANCE / "dataio" / "mixture" / "shards.py"),
        },
        "sources": sources,
        "total": [int(n) for n in total],
    }
    if duplicate_rows is None:
        del out["duplicate_rows"]  # not checked: the file says nothing about duplicate rows
    return out


def write(out: dict, path: Path) -> str:
    """Write the file as Team 3's: one line of compact JSON and a newline, LF only. Returns its sha256."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; choose a new --out")
    data = (json.dumps(out, separators=(",", ":")) + "\n").encode("utf-8")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--roots", type=Path, nargs="+", required=True, help="shard folders or synced stores")
    ap.add_argument("--split", required=True, help="the split to count, as in the shard manifests (train)")
    ap.add_argument("--dictionary-sha256", required=True, help="the dictionary the shards were made with")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the base tokenizer.json (its special tokens)")
    ap.add_argument("--tokenizer-sha256", required=True, help="its sha256, as the shard manifests name it")
    ap.add_argument("--eos-id", type=int, required=True, help="the EOS id the shard manifests name")
    ap.add_argument("--vocab-size", type=int, required=True, help="the dictionary's row count")
    ap.add_argument("--shard-list-sha256", required=True, help="sha256 of the shard list of the set to count")
    ap.add_argument("--out", type=Path, required=True, help="the counts file to write (must not exist)")
    ap.add_argument("--duplicate-rows", type=Path, help="optional: the dictionary's duplicate_rows.tsv")
    ap.add_argument("--duplicate-rows-sha256", help="its sha256 (required with --duplicate-rows)")
    return ap.parse_args(argv)


def main(argv=None) -> str:
    a = parse_args(argv)
    t0 = time.time()
    out = build(
        a.roots,
        split=a.split,
        dictionary_sha256=a.dictionary_sha256,
        tokenizer=a.tokenizer,
        tokenizer_sha256=a.tokenizer_sha256,
        eos_id=a.eos_id,
        vocab_size=a.vocab_size,
        shard_list_sha256=a.shard_list_sha256,
        duplicate_rows=a.duplicate_rows,
        duplicate_rows_sha256=a.duplicate_rows_sha256,
    )
    sha = write(out, a.out)
    print(json.dumps(out["summary"]), f"{out['shards']['count']} shards, {time.time() - t0:.0f} s")
    print(json.dumps({"model.kas_prior": {"path": str(a.out), "sha256": sha, "tokenizer_sha256": a.dictionary_sha256}}))
    return sha


if __name__ == "__main__":
    main()
