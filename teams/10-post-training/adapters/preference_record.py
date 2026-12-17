"""One preference pair as one atomic record (PT-008; contract PREF-01, PREF-02, PREF-05, PREF-06).

A branch is the exact sequence of ids the policy emits after the shared prompt, through the stop id (`<|im_end|>`). A transcript sliced after
the prompt also holds the document tail (newline, `<|endoftext|>`): it is kept as `*_suffix`, as context after the stop, with mask 0, so it is
never scored. The prompt ids are stored once and are never scored. Masks are explicit (one entry per id of prompt + actions + suffix).

Record fields: schema, pair_id, prompt, chosen_actions, chosen_suffix, chosen_mask, rejected_actions, rejected_suffix, rejected_mask,
stop_id, provenance (source, revision, config, split, language, transformation). Persistence is one JSON line per record, written to a
temporary file and renamed, with the sha256 of the file returned so a reader can pin it.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

SCHEMA = "preference-pair-v1"
PROVENANCE_KEYS = ("source", "revision", "config", "split", "language", "transformation")


class PreferenceRecordError(ValueError):
    pass


def _split_branch(ids: Sequence[int], stop_id: int, which: str) -> tuple[list[int], list[int]]:
    ids = [int(x) for x in ids]
    if stop_id not in ids:
        raise PreferenceRecordError(f"{which} branch has no stop id {stop_id}: it is not a complete policy action sequence")
    cut = ids.index(stop_id) + 1
    actions, suffix = ids[:cut], ids[cut:]
    if len(actions) < 2:
        raise PreferenceRecordError(f"{which} branch has no action before the stop id")
    if stop_id in suffix:
        raise PreferenceRecordError(f"{which} branch holds a second stop id after the first: unexpected post-stop material")
    return actions, suffix


def build_pair(pair_id: str, prompt_ids: Sequence[int], chosen_branch: Sequence[int], rejected_branch: Sequence[int], *,
               stop_id: int, provenance: dict) -> dict:
    """chosen_branch / rejected_branch: the ids after the prompt as sliced from a finished transcript (answer, stop id, then any tail)."""
    missing = [k for k in PROVENANCE_KEYS if not provenance.get(k)]
    if missing:
        raise PreferenceRecordError(f"provenance is missing {missing}")
    if not prompt_ids:
        raise PreferenceRecordError("empty prompt")
    ca, cs = _split_branch(chosen_branch, stop_id, "chosen")
    ra, rs = _split_branch(rejected_branch, stop_id, "rejected")
    if ca == ra:
        raise PreferenceRecordError("chosen and rejected actions are identical: not a pair")
    return {"schema": SCHEMA, "pair_id": str(pair_id), "prompt": [int(x) for x in prompt_ids], "stop_id": int(stop_id),
            "chosen_actions": ca, "chosen_suffix": cs, "chosen_mask": [1] * len(ca) + [0] * len(cs),
            "rejected_actions": ra, "rejected_suffix": rs, "rejected_mask": [1] * len(ra) + [0] * len(rs),
            "provenance": {k: provenance[k] for k in PROVENANCE_KEYS}}


def branch_ids_and_mask(record: dict, which: str) -> tuple[list[int], list[int]]:
    """prompt + actions + suffix and the 0/1 score mask over it (0 on the prompt and on the suffix)."""
    ids = record["prompt"] + record[f"{which}_actions"] + record[f"{which}_suffix"]
    mask = [0] * len(record["prompt"]) + record[f"{which}_mask"]
    return ids, mask


def scored_ids(record: dict, which: str) -> list[int]:
    ids, mask = branch_ids_and_mask(record, which)
    return [i for i, m in zip(ids, mask) if m]


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _int_list(x, what: str, allow_empty: bool = True) -> None:
    if not isinstance(x, list) or not all(_is_int(v) for v in x) or (not allow_empty and not x):
        raise PreferenceRecordError(f"{what} must be a list of integers" + ("" if allow_empty else " (not empty)"))


_REQUIRED = ("schema", "pair_id", "prompt", "stop_id", "chosen_actions", "chosen_suffix", "chosen_mask", "rejected_actions",
             "rejected_suffix", "rejected_mask", "provenance")


def validate(record: dict) -> None:
    """Raises PreferenceRecordError for anything wrong: not an object, a missing key, a field of the wrong type, inconsistent masks."""
    if not isinstance(record, dict):
        raise PreferenceRecordError("a record must be a JSON object")
    missing = [k for k in _REQUIRED if k not in record]
    if missing:
        raise PreferenceRecordError(f"record is missing {missing}")
    if record["schema"] != SCHEMA:
        raise PreferenceRecordError(f"schema {record['schema']!r} is not {SCHEMA}")
    if not isinstance(record["pair_id"], str) or not record["pair_id"]:
        raise PreferenceRecordError("pair_id must be a non-empty string")
    _int_list(record["prompt"], "prompt", allow_empty=False)
    if not _is_int(record["stop_id"]):
        raise PreferenceRecordError("stop_id must be an integer")
    stop = record["stop_id"]
    for which in ("chosen", "rejected"):
        a, s, m = record[f"{which}_actions"], record[f"{which}_suffix"], record[f"{which}_mask"]
        _int_list(a, f"{which}_actions", allow_empty=False)
        _int_list(s, f"{which}_suffix")
        _int_list(m, f"{which}_mask")
        if m != [1] * len(a) + [0] * len(s):
            raise PreferenceRecordError(f"{which}: mask must be 1 on every action and 0 on every suffix id")
        if a[-1] != stop or a.count(stop) != 1:
            raise PreferenceRecordError(f"{which}: actions must end at the one stop id")
        if stop in s:
            raise PreferenceRecordError(f"{which}: a stop id after the stop")
    if record["chosen_actions"] == record["rejected_actions"]:
        raise PreferenceRecordError("chosen and rejected actions are identical")
    prov = record["provenance"]
    if not isinstance(prov, dict) or any(not prov.get(k) for k in PROVENANCE_KEYS):
        raise PreferenceRecordError("provenance must be an object with " + ", ".join(PROVENANCE_KEYS))


class PairsCollapse(PreferenceRecordError):
    """After the mapping to first ids the chosen and rejected actions are the same: the pair is gone, not the run."""


def to_first_ids(record: dict, first) -> dict:
    """The record with every repeated id written as its first id (#2055, TSAI's ruling of 17 Dec: each of the final dictionary's 85,488 repeated ids
    counts as its first id; Team 5's head gives a repeated id no logit, so a repeated id in a chosen or rejected action gives log-probability -inf and
    an infinite pair loss). `first` is Team 5's `[V]` array (`week2.repeated_ids.read_first_ids(duplicate_rows.tsv, V)`, or `Artifacts.first_ids`), or
    None when no row repeats another. The prompt, the actions and the suffix are all mapped: they are all inputs, and the actions are the targets. The
    masks, `stop_id`, `pair_id` and provenance stay as they are (one id for one id). A new record is returned; the argument is not changed.

    Refused: a stop id that is itself a repeated id (it would train another marker than the one the renderer writes; the dictionary must not do that),
    an id outside the table, and (as `PairsCollapse`) a pair whose actions are the same after the mapping."""
    pair = record.get("pair_id") if isinstance(record, dict) else None
    validate(record)
    table = None if first is None else np.asarray(first, dtype=np.int64)
    if table is not None:
        stop = record["stop_id"]
        if not 0 <= stop < len(table):
            raise PreferenceRecordError(f"pair {pair!r}: stop id {stop} is outside the table of {len(table)} ids")
        if table[stop] != stop:
            raise PreferenceRecordError(f"pair {pair!r}: stop id {stop} repeats the bytes of id {int(table[stop])}: mapping it would train another marker "
                                        "than the one the renderer writes; the dictionary must not repeat the stop row")

    def mapped(ids, what):
        if table is None or not ids:
            return list(ids)
        arr = np.asarray(ids, dtype=np.int64)
        if arr.min() < 0 or arr.max() >= len(table):
            raise PreferenceRecordError(f"pair {pair!r}: {what} holds id {int(arr[(arr < 0) | (arr >= len(table))][0])}, outside the table of {len(table)} ids")
        return table[arr].tolist()

    out = dict(record)
    for key in ("prompt", "chosen_actions", "chosen_suffix", "rejected_actions", "rejected_suffix"):
        out[key] = mapped(record[key], key)
    out["chosen_mask"], out["rejected_mask"] = list(record["chosen_mask"]), list(record["rejected_mask"])
    out["provenance"] = dict(record["provenance"])
    if out["chosen_actions"] == out["rejected_actions"]:
        raise PairsCollapse(f"pair {pair!r}: chosen and rejected actions are the same once repeated ids are written as their first ids")
    try:
        validate(out)
    except PreferenceRecordError as exc:                    # e.g. an id that repeats the stop id's bytes now IS the stop id: a second one
        raise PreferenceRecordError(f"pair {pair!r}: once repeated ids are written as their first ids, {exc}") from exc
    return out


def to_first_ids_many(records: Sequence[dict], first) -> tuple[list[dict], list[dict]]:
    """`to_first_ids` on every record, in order. A pair that collapses is left out and listed as `{"pair_id", "reason"}`; any other refusal stops the
    run, since it is the table's or the record's fault and not one pair's. Every record in is a record out or an entry left out."""
    kept, left_out = [], []
    for r in records:
        try:
            kept.append(to_first_ids(r, first))
        except PairsCollapse as exc:
            left_out.append({"pair_id": r["pair_id"], "reason": str(exc)})
    return kept, left_out


def _fsync_dir(path) -> None:
    dfd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(dfd)                              # the rename itself must survive a crash
    finally:
        os.close(dfd)


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o600)           # private to the owner: records hold training data
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _line(record: dict) -> bytes:
    return (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def write_records(path, records: Iterable[dict]) -> str:
    """Atomically write one JSON line per record, streaming (nothing is held but one line); returns the sha256 of the file. Zero records write an
    empty file, which reads back as []. Duplicate pair ids are found through a temporary sqlite file, not a Python set. For a corpus use ShardedOutput."""
    path = Path(path)
    h = hashlib.sha256()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    idx_dir = tempfile.mkdtemp(dir=path.parent, prefix=path.name + ".ids.")
    db = sqlite3.connect(os.path.join(idx_dir, "ids.sqlite"))
    try:
        db.execute("CREATE TABLE ids (pair_id TEXT PRIMARY KEY)")
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o600)
            for r in records:
                validate(r)
                try:
                    db.execute("INSERT INTO ids VALUES (?)", (r["pair_id"],))
                except sqlite3.IntegrityError:
                    raise PreferenceRecordError(f"duplicate pair_id {r['pair_id']!r}") from None
                data = _line(r)
                h.update(data)
                f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    finally:
        db.close()
        for n in os.listdir(idx_dir):
            os.unlink(os.path.join(idx_dir, n))
        os.rmdir(idx_dir)
    return h.hexdigest()


def iter_records(path, expect_sha256: str | None = None, ids: "IdIndex | None" = None) -> Iterator[dict]:
    """Yield one validated record per line, holding one line at a time. An empty file is zero records; a blank line is refused. The file hash is
    checked first in a streaming pass (nothing is yielded from a file whose hash differs). `ids`, if given, finds duplicate pair ids externally."""
    if expect_sha256 is not None and file_sha256(path) != expect_sha256:
        raise PreferenceRecordError("file sha256 differs from the pinned value")
    with open(path, "rb") as f:
        for n, raw in enumerate(f, 1):
            try:
                r = json.loads(raw.rstrip(b"\n").decode("utf-8"))
            except ValueError as exc:
                raise PreferenceRecordError(f"line {n} is not JSON") from exc
            validate(r)
            if ids is not None and not ids.add(r["pair_id"]):
                raise PreferenceRecordError(f"duplicate pair_id {r['pair_id']!r} (line {n})")
            yield r


def read_records(path, expect_sha256: str | None = None) -> list[dict]:
    """The whole file as a list: for small files and tests. Corpus readers use iter_records or iter_shard_records."""
    with IdIndex() as ids:
        return list(iter_records(path, expect_sha256, ids))


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class IdIndex:
    """A set of strings kept in a sqlite file (a temporary one unless a path is given), so memory does not grow with the number of ids."""

    def __init__(self, path=None):
        self._tmp = None
        if path is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="prefids-")
            path = os.path.join(self._tmp.name, "ids.sqlite")
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS ids (k TEXT PRIMARY KEY)")

    def add(self, key: str) -> bool:
        """True if the key is new."""
        return self.db.execute("INSERT OR IGNORE INTO ids VALUES (?)", (key,)).rowcount == 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()
        if self._tmp:
            self._tmp.cleanup()


# ---------------------------------------------------------------------------------------------------- sharded output
SHARD_SCHEMA = "preference-pair-shards-v1"
RECEIPT_SCHEMA = "preference-shard-receipt-v1"


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class ShardedOutput:
    """A folder of bounded, immutable pair shards with a commit protocol, so a run can stop at any point and restart without losing or repeating a pair.

    Files in the folder:
      run.json              the run identity (source revision, files, config, codec shas, shard limits) and its sha256, the run id. A different run id in
                            an existing folder is refused.
      ids.sqlite            external state: every pair_id (unique, refused twice) and every problem family (counted), each tagged with its shard.
      shard-NNNNN.jsonl     one shard. Written as a .tmp, fsynced, renamed. Rolls on `max_pairs` pairs or `max_bytes` bytes.
      shard-NNNNN.receipt.json   the shard's commit: sha256, bytes, pairs, next_source_row (the source cursor) and the running totals. Written after the
                            shard is renamed and the ids are committed. A shard without a receipt is uncommitted and is deleted on restart.
      manifest.json         written LAST, atomically: the exact shard names, hashes and counts, plus what the caller adds. Its existence is completion.
    Restart: the committed prefix (receipts 0..n-1, each with a shard whose size and sha256 still match) is kept; everything after it, tmp files
    included, is removed; the ids of the removed shards leave ids.sqlite; the source is read again from the last receipt's next_source_row."""

    def __init__(self, out_dir, identity: dict, max_pairs: int, max_bytes: int):
        if max_pairs < 1 or max_bytes < 1:
            raise PreferenceRecordError("shard limits must be positive")
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_pairs, self.max_bytes = max_pairs, max_bytes
        self.identity = {**identity, "shard_max_pairs": max_pairs, "shard_max_bytes": max_bytes}
        self.run_id = hashlib.sha256(_canon(self.identity)).hexdigest()
        self.receipts: list[dict] = []
        self.complete = False
        self._f = None
        self._tmp = None
        self._h = None
        self._bytes = self._pairs = 0
        self._recover()
        self.db = sqlite3.connect(self.dir / "ids.sqlite", isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS pairs (pair_id TEXT PRIMARY KEY, shard INTEGER NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS families (family TEXT PRIMARY KEY, shard INTEGER NOT NULL)")
        self.db.execute("DELETE FROM pairs WHERE shard >= ?", (len(self.receipts),))
        self.db.execute("DELETE FROM families WHERE shard >= ?", (len(self.receipts),))
        self.db.execute("BEGIN")

    # -- names
    def shard_name(self, i: int) -> str:
        return f"shard-{i:05d}.jsonl"

    def receipt_name(self, i: int) -> str:
        return f"shard-{i:05d}.receipt.json"

    # -- recovery
    def _recover(self) -> None:
        run = self.dir / "run.json"
        if run.exists():
            have = json.loads(run.read_text(encoding="utf-8"))
            if have.get("run_id") != self.run_id:
                raise PreferenceRecordError(f"{self.dir} holds a different run ({str(have.get('run_id'))[:12]}), not {self.run_id[:12]}; use an empty folder")
        else:
            _atomic_write(run, _canon({"schema": SHARD_SCHEMA, "run_id": self.run_id, "identity": self.identity}) + b"\n")
        if (self.dir / "manifest.json").exists():
            self.complete = True
        i = 0
        while True:
            rp, sp = self.dir / self.receipt_name(i), self.dir / self.shard_name(i)
            if not rp.exists():
                break
            rec = json.loads(rp.read_text(encoding="utf-8"))
            if rec.get("run_id") != self.run_id or rec.get("shard") != i:
                raise PreferenceRecordError(f"receipt {rp.name} belongs to another run")
            if not sp.exists() or sp.stat().st_size != rec["bytes"] or file_sha256(sp) != rec["sha256"]:
                raise PreferenceRecordError(f"committed shard {sp.name} does not match its receipt: refusing to continue over it")
            self.receipts.append(rec)
            i += 1
        keep = {self.shard_name(j) for j in range(i)} | {self.receipt_name(j) for j in range(i)}
        for p in self.dir.iterdir():
            if (p.name.startswith("shard-") and p.name not in keep) or (p.name.startswith("shard-") and p.name.endswith(".tmp")):
                if self.complete:
                    raise PreferenceRecordError(f"{p.name} is not listed in a completed run")
                p.unlink()

    # -- state for the caller
    @property
    def next_source_row(self) -> int | None:
        return self.receipts[-1]["next_source_row"] if self.receipts else None

    @property
    def totals(self) -> dict | None:
        return self.receipts[-1]["totals"] if self.receipts else None

    @property
    def committed_pairs(self) -> int:
        return sum(r["pairs"] for r in self.receipts)

    # -- writing
    def add(self, record: dict) -> None:
        validate(record)
        shard = len(self.receipts)
        try:
            self.db.execute("INSERT INTO pairs VALUES (?, ?)", (record["pair_id"], shard))
        except sqlite3.IntegrityError:
            raise PreferenceRecordError(f"duplicate pair_id {record['pair_id']!r}") from None
        fam = record.get("problem_family")
        if fam:
            self.db.execute("INSERT OR IGNORE INTO families VALUES (?, ?)", (fam, shard))
        if self._f is None:
            self._tmp = self.dir / (self.shard_name(shard) + ".tmp")
            self._f = open(self._tmp, "wb")
            os.fchmod(self._f.fileno(), 0o600)
            self._h = hashlib.sha256()
            self._bytes = self._pairs = 0
        data = _line(record)
        self._f.write(data)
        self._h.update(data)
        self._bytes += len(data)
        self._pairs += 1

    def should_roll(self) -> bool:
        return self._f is not None and (self._pairs >= self.max_pairs or self._bytes >= self.max_bytes)

    def close_shard(self, next_source_row: int, totals: dict) -> dict | None:
        """Commit the open shard: fsync, rename, commit ids, then the receipt (the commit point)."""
        if self._f is None:
            return None
        i = len(self.receipts)
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        self._f = None
        final = self.dir / self.shard_name(i)
        os.replace(self._tmp, final)
        _fsync_dir(self.dir)
        self.db.execute("COMMIT")
        self.db.execute("BEGIN")
        rec = {"schema": RECEIPT_SCHEMA, "run_id": self.run_id, "shard": i, "name": final.name, "sha256": self._h.hexdigest(), "bytes": self._bytes,
               "pairs": self._pairs, "next_source_row": next_source_row, "totals": totals}
        self._write_receipt(i, rec)
        self.receipts.append(rec)
        return rec

    def _write_receipt(self, i: int, rec: dict) -> None:
        _atomic_write(self.dir / self.receipt_name(i), _canon(rec) + b"\n")

    def unique_families(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM families WHERE shard < ?", (len(self.receipts),)).fetchone()[0]

    def finalize(self, extra: dict) -> dict:
        """Write manifest.json (atomic, last). The open shard must have been closed."""
        if self._f is not None:
            raise PreferenceRecordError("a shard is still open")
        self.db.execute("COMMIT")
        manifest = {"schema": SHARD_SCHEMA, "run_id": self.run_id, "shards": [{k: r[k] for k in ("name", "sha256", "bytes", "pairs")} for r in self.receipts],
                    "pairs": self.committed_pairs, "unique_families": self.unique_families(), "identity": self.identity, **extra}
        self._write_manifest(manifest)
        self.complete = True
        self.db.close()
        return manifest

    def _write_manifest(self, manifest: dict) -> None:
        _atomic_write(self.dir / "manifest.json", json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n")

    def abort(self) -> None:
        """Release files without committing the open shard (it stays an uncommitted .tmp, removed on restart)."""
        if self._f is not None:
            self._f.close()
            self._f = None
        try:
            self.db.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        self.db.close()


def read_manifest(out_dir) -> dict:
    p = Path(out_dir) / "manifest.json"
    if not p.exists():
        raise PreferenceRecordError(f"{out_dir} has no manifest.json: the run is not complete")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("schema") != SHARD_SCHEMA:
        raise PreferenceRecordError("manifest has the wrong schema")
    return m


def iter_shard_records(out_dir, verify: bool = True) -> Iterator[dict]:
    """Every record of a completed run, shard by shard, one line in memory at a time. Only shards the manifest lists are read; each is checked against
    the manifest's size and sha256 before its first record, and its pair count after its last; pair ids are checked unique across shards externally."""
    m = read_manifest(out_dir)
    d = Path(out_dir)
    with IdIndex() as ids:
        total = 0
        for s in m["shards"]:
            p = d / s["name"]
            if not p.exists() or p.stat().st_size != s["bytes"]:
                raise PreferenceRecordError(f"shard {s['name']} is missing or has another size than the manifest")
            n = 0
            for r in iter_records(p, s["sha256"] if verify else None, ids):
                n += 1
                yield r
            if n != s["pairs"]:
                raise PreferenceRecordError(f"shard {s['name']} has {n} pairs, the manifest says {s['pairs']}")
            total += n
        if total != m["pairs"]:
            raise PreferenceRecordError("pair count differs from the manifest")
