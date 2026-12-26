"""The production encoder for Team 9's benchmark scorers (#2433): benchmark text gets the ids encoder v2 writes.

Above p1536's 131,072 ids, the tokenizer.json does not give the production encoder's ids (#1945), so lm_eval_lab.py and
minibench_lab.py stop on such a vocabulary unless they are given the run's dictionary and encoder:

    --dictionary <package> --dictionary-sha256 <sha256> --encoder-sha256 <sha256> [--encoder <supertok_enc>]

The main run's are the final dictionary indic3 (dictionary_sha256 12940dda...9584) and encoder v2 (f88045b1...1b44), Team
3's TOKENIZER_CARD.md section 0. The three flags have no default and go together. Before anything is exported:
- the encoder binary's sha256 must be --encoder-sha256 (default binary: $SUPERTOK_ENC, then supertok_enc on PATH);
- the package must be --dictionary-sha256: KE2's Dictionary checks the MANIFEST digest and hashes every file;
- the dictionary's rows must be, byte for byte, the rows of the --byte-table the model was built from, and its size and
  EOS those of the byte table and tokenizer, so an encoder id names the row the model was trained on;
- KE2's UnitTokenizer (teams/01-data-a/pipeline/tokenize_stage.py, the client the shard writer uses) starts without
  EOS and with its round-trip check on, and runs the package's golden-id conformance test.
Team 12's #2271 (eval_mini/dictionary_lm.py) opens the encoder the same way for GGUF files.

An id whose bytes repeat a lower id's is written as that first id (first_ids, to_first_ids) when Team 5's
week2.repeated_ids exists (#2285): the KAS head gives a repeated id no logit.

Standard library only at import: rollout_scorer.py loads this file to pass the flags on. tokenize_stage and numpy are
imported when an encoder is opened.
"""
from __future__ import annotations

import atexit
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parents[1] / "01-data-a" / "pipeline"   # KE2's tokenize_stage.py and supertok_serve.py (Team 1)
DEFAULT_THREADS = 4                                     # as Team 12's --encoder-threads; the ids do not depend on it
HEX64 = re.compile(r"[0-9a-f]{64}")
# (flag, attribute) of the pins; all three are required together
PINS = (("--dictionary", "dictionary"), ("--dictionary-sha256", "dictionary_sha256"),
        ("--encoder-sha256", "encoder_sha256"))


def add_encoder_args(parser) -> None:
    """The production encoder's flags (no defaults for the package and its pins)."""
    g = parser.add_argument_group("final dictionary: encode benchmark text with the production encoder (#2433)")
    g.add_argument("--dictionary", type=Path,
                   help="the dictionary package (MANIFEST.json, tokenizer_p1536.json, tables/); with the two sha256 flags")
    g.add_argument("--dictionary-sha256", help="its pinned dictionary_sha256 (indic3: 12940dda...9584); no default")
    g.add_argument("--encoder-sha256", help="the encoder binary's pinned sha256 (encoder v2: f88045b1...1b44); no default")
    g.add_argument("--encoder", help="the supertok_enc binary (default: $SUPERTOK_ENC, then supertok_enc on PATH)")
    g.add_argument("--encoder-threads", type=int, default=DEFAULT_THREADS,
                   help=f"encoder threads (default {DEFAULT_THREADS}; the ids do not depend on it)")


def encoder_argv(args) -> list[str]:
    """The same flags for a scorer started as its own process (rollout_scorer.py), only those given."""
    argv = []
    for flag, name in (*PINS, ("--encoder", "encoder")):
        value = getattr(args, name, None)
        if value is not None:
            argv += [flag, str(value)]
    threads = getattr(args, "encoder_threads", None)
    if argv and threads is not None:
        argv += ["--encoder-threads", str(threads)]
    return argv


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def find_binary(name: str | None, where: str) -> str:
    """The encoder program: --encoder, else $SUPERTOK_ENC, else supertok_enc on PATH (UnitTokenizer's own order)."""
    name = name or os.environ.get("SUPERTOK_ENC") or "supertok_enc"
    path = name if Path(name).is_file() else shutil.which(name)
    if not path:
        raise SystemExit(f"{where}: encoder {name!r} not found (give --encoder, or set SUPERTOK_ENC). Not scored.")
    return str(Path(path).resolve())


def tokenize_stage():
    """KE2's client (teams/01-data-a/pipeline/tokenize_stage.py), imported from Team 1's folder."""
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    import tokenize_stage as ts

    return ts


class ProductionEncoder:
    """encode_batch(texts) -> KE2's Docs (ids without EOS, rt_ok); identity: what a result records."""

    def __init__(self, tokenizer, identity: dict):
        self._tokenizer, self.identity = tokenizer, identity
        self.calls = 0          # encoder batches sent (one per scorer call; the tests count them)

    def encode_batch(self, texts):
        self.calls += 1
        try:
            return self._tokenizer.encode_batch(list(texts))
        except RuntimeError as e:   # KE2's EncoderError: the process died, or wrote an id outside the dictionary
            raise SystemExit(f"the production encoder failed: {e}. Not scored.") from None

    def close(self) -> None:
        self._tokenizer.close()


def _close_quietly(encoder) -> None:
    try:
        encoder.close()
    except Exception:   # already closed, or the process is gone: nothing left to stop at exit
        pass


def check_rows(dictionary, artifacts, where: str) -> None:
    """The dictionary's rows must be the byte table's, byte for byte: one comparison of lengths and joined bytes."""
    import numpy as np

    rows = dictionary.rows
    lengths = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    table_lengths = np.asarray(artifacts.lengths, dtype=np.int64)
    if not np.array_equal(lengths, table_lengths):
        row = int(np.flatnonzero(lengths != table_lengths)[0])
        raise SystemExit(f"{where}: the dictionary's row {row} has {lengths[row]} bytes, the byte table's "
                         f"{table_lengths[row]}: not the dictionary of this byte table. Not scored.")
    table = np.asarray(artifacts.bytes)
    joined = table[np.arange(table.shape[1])[None, :] < table_lengths[:, None]]
    words = np.frombuffer(b"".join(rows), dtype=np.uint8)
    if not np.array_equal(words, joined):
        row = int(np.searchsorted(np.cumsum(lengths), int(np.flatnonzero(words != joined)[0]), side="right"))
        raise SystemExit(f"{where}: the dictionary's row {row} differs from the byte table's: not the dictionary of "
                         "this byte table. Not scored.")


def open_encoder(args, artifacts, where: str) -> ProductionEncoder | None:
    """The production encoder for these artifacts, or None when no encoder flag is given (the scorers then keep their
    stop above p1536). Every check in the module docstring passes first, or the scorer stops."""
    values = {flag: getattr(args, name, None) for flag, name in PINS}
    binary = getattr(args, "encoder", None)
    if not any(v is not None for v in values.values()) and binary is None:
        return None
    missing = [flag for flag, value in values.items() if value is None]
    if missing:
        raise SystemExit(f"{where}: missing {', '.join(missing)}: the production encoder needs --dictionary, "
                         "--dictionary-sha256 and --encoder-sha256 together (no defaults)")
    for flag in ("--dictionary-sha256", "--encoder-sha256"):
        if not HEX64.fullmatch(str(values[flag])):
            raise SystemExit(f"{where}: {flag} {values[flag]!r} is not 64 lowercase hex digits")
    path = find_binary(binary, where)
    got = sha256_file(path)
    if got != values["--encoder-sha256"]:
        raise SystemExit(f"{where}: the encoder {Path(path).name} has sha256 {got}, --encoder-sha256 is "
                         f"{values['--encoder-sha256']}: not the pinned encoder. Not scored.")
    ts = tokenize_stage()
    try:
        d = ts.Dictionary(values["--dictionary"], expect_sha=values["--dictionary-sha256"])
    except (ts.DictionaryError, OSError, KeyError, ValueError) as e:
        raise SystemExit(f"{where}: dictionary refused: {e}. Not scored.") from None
    vocab = len(artifacts.lengths)
    if d.vocab_size != vocab:
        raise SystemExit(f"{where}: the dictionary has {d.vocab_size:,} rows, the byte table {vocab:,}. Not scored.")
    eos = getattr(artifacts, "eos_id", None)
    if d.eos_id != eos:
        raise SystemExit(f"{where}: the dictionary's EOS is {d.eos_id}, the tokenizer's <|endoftext|> is {eos}. Not scored.")
    check_rows(d, artifacts, where)
    threads = getattr(args, "encoder_threads", None) or DEFAULT_THREADS
    try:
        tokenizer = ts.UnitTokenizer(d, threads=threads, binary=path, eos=False, rt_check=True)
    except (ts.DictionaryError, RuntimeError, OSError) as e:   # golden ids differ, or the process did not start
        raise SystemExit(f"{where}: the production encoder did not start: {e}. Not scored.") from None
    atexit.register(_close_quietly, tokenizer)
    identity = {"dictionary_sha256": d.sha, "dictionary_version": d.version, "vocab_size": d.vocab_size,
                "encoder_sha256": got}
    print(f"{where}: production encoder: dictionary {d.version} ({d.sha[:12]}, {d.vocab_size:,} rows), encoder "
          f"{got[:12]}; rows equal the byte table's, golden ids checked", flush=True)
    return ProductionEncoder(tokenizer, identity)


def first_ids(artifacts):
    """[V] first id of every id (Team 5's Artifacts.first_ids, #2285), or None: no repeated rows, artifacts without the
    field (stand-ins, Team 5 before #2285), or no week2.repeated_ids to map with."""
    first = getattr(artifacts, "first_ids", None)
    if first is None:
        return None
    try:
        import week2.repeated_ids  # noqa: F401
    except ImportError:
        return None
    return first


def to_first_ids(ids_list, first):
    """Each array of ids with every repeated id written as its first id, in one call over all of them."""
    if first is None or not ids_list:
        return ids_list
    import numpy as np
    from week2.repeated_ids import to_first_ids as map_ids

    sizes = np.fromiter(map(len, ids_list), dtype=np.int64, count=len(ids_list))
    flat = map_ids(np.concatenate(ids_list).astype(np.int64), first)
    return np.split(flat, np.cumsum(sizes)[:-1])


def recorded_dictionary(run) -> str | None:
    """The dictionary_sha256 a Team 5 run's manifest.json records for its training shards
    (batch_source.byte_table.dictionary_sha256, train_week2.py), or None. batch_source is the string "train_data" for
    a JSONL run, and byte_table may be None."""
    source = run.get("batch_source") if isinstance(run, dict) else None
    table = source.get("byte_table") if isinstance(source, dict) else None
    sha = table.get("dictionary_sha256") if isinstance(table, dict) else None
    return sha if isinstance(sha, str) else None
