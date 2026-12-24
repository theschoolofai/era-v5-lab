#!/usr/bin/env python3
"""Cut `sft-record-v1` records into post-training shards (G10; spec: docs/post_training_shard_spec_v1.md, section 6).

    python post_shard_cut.py --records set_a.jsonl --records set_b.jsonl.gz --out shards/ \\
        --dictionary-sha256 HEX --encoder-sha256 HEX (--tokenizer-sha256 HEX | --dictionary DIR) [--max-tokens N] [--name post]
        [--pack-id T --dataset-version T --language T --script T --domain T --capability-lane T --split train|validation
         --programming-language T --translation-provenance native|translated]   (Team 1's manifest fields; none given means null)

The records are what `sft/convert.py` writes on the native route. Every record is checked with `native_codec.validate_record` against the two
pins you give (the dictionary and the encoder digests); the records' own provenance is never trusted for them. A record from another
dictionary or encoder stops the run. A record that fails the check, or that `post_shard.write_shard` leaves out (a repeated id, a document
with no target, a special id that is not a chat marker, ...), is listed with its reason in `release.manifest`, never dropped silently. That holds
also when every document of a buffer is refused: they are listed and the run goes on.

The chat markers are the eight of `sft/sft_mix_proposal.md` plus the end-of-text id, by name, and their ids are read from the records' codec
provenance (every record must carry the same vocabulary size and markers; the nine ids must be different and inside the vocabulary). With
`--dictionary DIR` each id is also compared with the one in the dictionary's `tokenizer_p1536.json`, and a difference stops the run. `tokenizer_sha256` is Team 1's: the sha256 of the
`tokenizer_p1536.json` file inside the dictionary folder (`--dictionary DIR` computes it), or the hex digest given with `--tokenizer-sha256`.
It has no default: the records do not carry it.

The shards are named `<name>-000000`, `<name>-000001`, ... and hold at most `--max-tokens` tokens each (default 16,777,216; the rows of one
shard are held in memory). A document that does not fit goes to the next shard. Ids are unique across the whole release. Every shard is re-read against its source rows by `write_shard` before it counts.

The cut is staged in `<out>.tmp` and renamed to `<out>` only when every shard and `release.manifest` are written, so a run that stops leaves no
partial release at `<out>` (and the shard route of `sft_g5.py`, which finds shards with `list_shards` alone, never sees one). `<out>` must not
exist, or be an empty folder. A `<out>.tmp` left by an earlier stopped run is removed when it holds only this command's own files, else the
command stops and leaves it alone.

`release.manifest` (JSON, not named `*.json` so that `post_shard.list_shards` does not read it as a shard) holds the pins, each shard's manifest
sha256, the counts, the left-out documents by reason with their ids, and the sha256 of each input file. It holds ids and hashes only, no text.

Only the `sft` role is cut here: the RL-prompt and DPO records are other record formats, and the spec's section 3 says what they need.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import post_shard as ps  # noqa: E402

CHAT_MARKERS = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>")
EOS_NAME = "<|endoftext|>"
DEFAULT_MAX_TOKENS = 1 << 24
RELEASE_FILE = "release.manifest"
NO_DOCUMENT = "no document to write"          # post_shard.write_shard's refusal when every document of a buffer is left out
SPLIT_LABELS = {"train": "train", "validation": "validation", "eval": "validation"}   # a native record has no split of its own; one it carries must agree
DOC_KEYS = ("id", "set", "effort", "content_sha256", "input_ids", "loss_mask")
HEX64 = set("0123456789abcdef")


class CutError(SystemExit):
    """A refusal that stops the run before or between shards (the message is the whole explanation)."""


def is_usable_id(rid) -> bool:
    """The writer's rule for a record id (`post_shard.write_shard`): non-empty text. Anything else is left out as `bad_record` with a null id, by the fresh cut and by the reuse scan alike."""
    return isinstance(rid, str) and bool(rid)


def _hex(value, what: str) -> str:
    if not (isinstance(value, str) and len(value) == 64 and set(value) <= HEX64):
        raise CutError(f"{what} must be a lower-case hex sha256")
    return value


def _lines(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, line


def _codec_info(rec: dict, where: str) -> dict:
    codec = (rec.get("provenance") or {}).get("codec") if isinstance(rec.get("provenance"), dict) else None
    if not isinstance(codec, dict):
        raise CutError(f"{where}: the record has no codec provenance")
    markers, vocab = codec.get("markers"), codec.get("vocab_size")
    missing = [m for m in (*CHAT_MARKERS, EOS_NAME) if not isinstance(markers, dict) or not isinstance(markers.get(m), int) or isinstance(markers.get(m), bool)]
    if missing:
        raise CutError(f"{where}: the codec provenance has no id for {missing}")
    names = (*CHAT_MARKERS, EOS_NAME)
    ids = [markers[m] for m in names]
    if len(set(ids)) != len(ids):
        raise CutError(f"{where}: the codec provenance gives one id to more than one of the nine markers {ids}")
    if isinstance(vocab, int) and not isinstance(vocab, bool) and not all(0 <= i < vocab for i in ids):
        raise CutError(f"{where}: a marker id is outside the vocabulary of {vocab}")
    return {"vocab_size": vocab, "markers": dict(markers), "dictionary_sha256": codec.get("dictionary_sha256"), "encoder_sha256": codec.get("encoder_sha256")}


def _dictionary_marker_ids(dictionary_dir, *, tokenizer_sha256: str | None = None, dictionary_sha256: str | None = None, require_verified: bool = False) -> dict[str, int]:
    """The nine marker ids as the dictionary's own `tokenizer_p1536.json` gives them (its added tokens), or a CutError.
    The folder is bound to the pins before its mapping is trusted (Data A's re-review of #2333 at caa5af9d): with `tokenizer_sha256` the sha256 of the file itself must be it (the plan's
    definition of its `tokenizer_sha256`), so a substituted tokenizer with swapped marker ids cannot give the ids; with `dictionary_sha256`, a folder that has its `MANIFEST.json` must verify
    as that dictionary (`native_codec.verify_dictionary`: the manifest digest and the size and sha256 of every payload file). A marker id must be a whole number (a boolean, a float or a
    non-finite number is a refusal, never an OverflowError). `require_verified` (a production reconcile, Data A's re-review of #2333 at 185f7ed0) refuses a folder that has no `MANIFEST.json`
    or is not given `dictionary_sha256`: the whole pinned dictionary must verify, not only its tokenizer file; a folder of the tokenizer alone is a fixture of a rehearsal or a test."""
    tok = Path(dictionary_dir) / "tokenizer_p1536.json"
    if not tok.is_file():
        raise CutError(f"{tok}: no such file")
    try:
        raw = tok.read_bytes()
    except OSError:
        raise CutError(f"{tok}: cannot be read") from None
    if tokenizer_sha256 is not None and hashlib.sha256(raw).hexdigest() != tokenizer_sha256:
        raise CutError(f"{tok}: its sha256 is not the pinned tokenizer_sha256: this is not the dictionary the cut is pinned to")
    if require_verified and (dictionary_sha256 is None or not (Path(dictionary_dir) / "MANIFEST.json").is_file()):
        raise CutError(f"{dictionary_dir}: a production check verifies the whole pinned dictionary (`native_codec.verify_dictionary`), which needs the folder's MANIFEST.json and the plan's "
                       "dictionary_sha256; a folder holding the tokenizer alone cannot be verified")
    if dictionary_sha256 is not None and (Path(dictionary_dir) / "MANIFEST.json").is_file():
        try:
            import native_codec  # noqa: PLC0415
            native_codec.verify_dictionary(dictionary_dir, expect_sha=dictionary_sha256)
        except Exception as exc:  # noqa: BLE001  (a folder that cannot be verified as the pinned dictionary is refused, whatever the reason)
            raise CutError(f"{dictionary_dir}: the folder does not verify as the pinned dictionary ({type(exc).__name__}: {str(exc)[:120]})") from None
    try:
        added = json.loads(raw.decode("utf-8")).get("added_tokens", [])
        have = {t["content"]: t["id"] for t in added}
        if any(not isinstance(k, str) or not isinstance(v, int) or isinstance(v, bool) or v < 0 for k, v in have.items()):
            raise ValueError("a marker id is not a non-negative whole number")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise CutError(f"{tok}: cannot read its added tokens") from None
    missing = [m for m in (*CHAT_MARKERS, EOS_NAME) if m not in have]
    if missing:
        raise CutError(f"{tok}: the dictionary's tokenizer has no id for {missing}, so the records' marker ids cannot be checked")
    return {m: have[m] for m in (*CHAT_MARKERS, EOS_NAME)}


def _staging_folder(out_dir: Path, name: str) -> Path:
    """`<out>.tmp`, empty and ready. An earlier stopped run's own files are cleared; anything else stops the command and is left alone."""
    stage = out_dir.with_name(out_dir.name + ".tmp")
    if stage.exists() or stage.is_symlink():
        ours = stage.is_dir() and not stage.is_symlink() and all(
            f.is_file() and not f.is_symlink() and (f.name.startswith(f"{name}-") or f.name in (RELEASE_FILE, RELEASE_FILE + ".tmp")) for f in stage.iterdir())
        if not ours:
            raise CutError(f"{stage} exists and holds more than a stopped cut of this command; move it away (nothing was deleted)")
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    return stage


def set_description_table(described: dict, set_descriptions: dict | None) -> dict[str, dict]:
    """{set: the nine descriptive fields of that set's shards}: `described` (the cut's own) with the set's stated fields laid over it. Refuses a malformed table
    or value with CutError. Shared with post_pipeline.py, which compares a resumed cut with what it would cut now."""
    table: dict[str, dict] = {}
    for set_id, fields in (set_descriptions or {}).items():
        if not isinstance(set_id, str) or not set_id.strip() or not isinstance(fields, dict):
            raise CutError(f"set_descriptions: {set_id!r} must map a set id to an object of descriptive fields")
        if "split" in fields and fields["split"] is None and described.get("split") is not None:
            # an explicit null would clear the split the cut was asked for, and a record labelled validation could then be written into a cut asked to be train
            raise CutError(f"set_descriptions[{set_id!r}]: split is null but the cut is described as split {described['split']!r}; leave `split` out of the set to inherit it")
        try:
            table[set_id] = ps.shard_description({**{k: v for k, v in described.items() if v is not None}, **fields})
        except ps.ShardError as exc:
            raise CutError(f"set_descriptions[{set_id!r}]: {exc}") from None
    return table


def stated_split_of(described: dict, table: dict, one_set_per_shard: bool):
    """The split a record of source set `s` is cut under: the set's own row of the table when each shard has one set, else the cut's description."""
    return lambda rec_set: (table.get(rec_set, described) if one_set_per_shard else described)["split"]


def effective_split_of(described: dict, table: dict, one_set_per_shard: bool):
    """The split a document is cut under: its record's own label when it has one, else the described split of its set (`stated_split_of`). `cut_records` groups on exactly this."""
    stated = stated_split_of(described, table, one_set_per_shard)
    return lambda rec_set, label: label if label is not None else stated(rec_set)


def read_selected(paths, *, pins: dict, file_sets: dict | None, expected_markers: dict | None, stated_split, state: dict):
    """The ONE reading of the input rows, shared by a fresh cut (`cut_records`) and by the reuse of an existing cut (`row_index`, so `post_pipeline.attribution_problems` and the shard
    stage of `post_validate`), so the two cannot judge the same inputs differently (Data A's re-reviews of #2330 and #2333). Yields ("left_out", entry) for a record that does not
    validate (`invalid_record`) or has no usable set (`bad_set`), and ("keep", record, set, split label) for every other. Raises CutError for what a cut refuses outright: a line that is not
    JSON or not an object, no codec provenance, another dictionary or encoder than `pins`, markers that differ from the dictionary's tokenizer (`expected_markers`) or vocabulary size or
    markers that differ from the first record's, a split label that is not train/validation/eval or that differs from the split `stated_split(set)` the cut is described as, and a record
    whose set is not the set of its file (`file_sets`). `state["info"]` is the codec of the first record once one was read."""
    import native_codec as nc  # noqa: PLC0415  validate_record: the one rule for what a valid record is
    for path in paths:
        file_set = None if file_sets is None else file_sets.get(Path(path).name)
        if file_sets is not None and file_set is None:
            raise CutError(f"{Path(path).name}: the file is not one of the parts of a planned set (file_sets names no set for it)")
        for number, line in _lines(Path(path)):
            where = f"{Path(path).name} line {number}"
            try:
                rec = json.loads(line)
            except ValueError:
                raise CutError(f"{where}: not JSON") from None
            if not isinstance(rec, dict):
                raise CutError(f"{where}: a record must be a JSON object")
            this = _codec_info(rec, where)
            if (this["dictionary_sha256"], this["encoder_sha256"]) != (pins["dictionary_sha256"], pins["encoder_sha256"]):
                raise CutError(f"{where}: the record was made with another dictionary or encoder than the pins given")
            if state.get("info") is None:
                differ = sorted(m for m in (expected_markers or {}) if this["markers"].get(m) != expected_markers[m])
                if differ:
                    raise CutError(f"{where}: the records' ids for {differ} differ from the dictionary's tokenizer_p1536.json")
                state["info"] = this
            elif (this["vocab_size"], this["markers"]) != (state["info"]["vocab_size"], state["info"]["markers"]):
                raise CutError(f"{where}: the vocabulary size or the markers differ from the first record's")
            rid = rec.get("id")
            try:
                nc.validate_record(rec, expect_codec={"dictionary_sha256": pins["dictionary_sha256"], "encoder_sha256": pins["encoder_sha256"]})
            except ValueError as exc:
                yield "left_out", {"id": rid if isinstance(rid, str) else None, "reason": "invalid_record", "detail": str(exc)[:160]}
                continue
            rec_set, label = rec.get("set"), rec.get("split")
            if not isinstance(rec_set, str) or not rec_set.strip():
                yield "left_out", {"id": rid if isinstance(rid, str) else None, "reason": "bad_set", "detail": f"set is {rec_set!r}"}
                continue
            if label is not None:
                if label not in SPLIT_LABELS:
                    raise CutError(f"{where}: the record's split is {label!r}, not one of {sorted(SPLIT_LABELS)}")
                label = SPLIT_LABELS[label]                     # sft_g5's file route calls the evaluation split `eval`, Data A calls it `validation`
            stated = stated_split(rec_set)
            if label is not None and stated is not None and label != stated:
                raise CutError(f"{where}: the record is labelled split {label!r} but the cut is described as split {stated!r}: "
                               "a cut is one split; cut each split on its own")
            if file_set is not None and rec_set != file_set:
                raise CutError(f"{where}: the record's set is {rec_set!r} but this file is a part of set {file_set!r}: a record says which set it is of, "
                               "and that must be the set whose conversion record lists this file")
            yield "keep", rec, rec_set, label


def document_digest(input_ids, loss_mask, eos_id: int) -> str:
    """sha256 of a document as the shard stores it: the ids with the one EOS the writer adds, the mask bits with bit 0 on the first token and on that EOS (`post_shard.check_shard`)."""
    import hashlib
    ids = list(input_ids) + ([] if input_ids[-1] == eos_id else [eos_id])
    mask = list(loss_mask) + ([] if input_ids[-1] == eos_id else [0])
    mask[0] = 0
    return hashlib.sha256(json.dumps([ids, mask], separators=(",", ":")).encode("ascii")).hexdigest()


def cut_records(records, out_dir, *, tokenizer_sha256: str, dictionary_sha256: str, encoder_sha256: str, name: str = "post",
                max_tokens: int = DEFAULT_MAX_TOKENS, role: str = "sft", dictionary_dir=None, description: dict | None = None,
                one_set_per_shard: bool = True, set_descriptions: dict | None = None, require_set_descriptions: bool = False,
                file_sets: dict | None = None) -> dict:
    """Write the shards and `release.manifest`; returns the release dict. `records` are paths (.jsonl or .jsonl.gz).
    One source set and one split per shard (Data A's review of #2101 and #2330, option A): a shard ends when the next record is of another set or
    another split, the shard's `pack_id` is its source set, and the release lists each shard's set, split and pack_id. A record's own `split`
    label (`train` or `validation`) must agree with the described split. `one_set_per_shard=False` (--mixed-sets) keeps the old mixing of sets
    inside a shard, for a run that does not publish the cut: a split is still one per shard.
    `set_descriptions` maps a source set to the descriptive fields of that set's shards ({"<set>": {"language": ..., "domain": ...}}, any of the
    nine keys): they are laid over `description`, a set's own value winning, and are recorded in the release so a resumed cut can be checked against
    them. A set named there that no record has is refused; with `require_set_descriptions` (--require-set-descriptions) so is a set of the records
    that is not named there, which a production cut sets: a field that is not known is `None`, never invented, but not stating a set at all is a mistake.
    `file_sets` (set by `post_pipeline`, which knows which set each part file belongs to) maps an input file name to its set: a record whose own `set` is another is
    refused, and each entry of the release's `inputs` says the set of its file, so a cut made from relabelled rows is never written and never reused (Data A's re-review of #2330).
    The cut is staged in `<out_dir>.tmp` and renamed to `out_dir` at the end. `dictionary_dir`, when given, is where the marker ids are checked.
    `description` states the descriptive fields of Team 1's manifest (`post_shard.shard_description`) for every shard of the cut and for the release;
    a field not stated is `None`, and a malformed one stops the run before any file is made."""
    try:
        described = ps.shard_description(description)
    except ps.ShardError as exc:
        raise CutError(str(exc)) from None
    table = set_description_table(described, set_descriptions)
    if table and not one_set_per_shard:
        raise CutError("set_descriptions needs one set per shard: with --mixed-sets a shard has no single set to describe")
    if one_set_per_shard and described["pack_id"] is not None:
        raise CutError(f"pack_id {described['pack_id']!r} is stated, but with one set per shard the pack_id of each shard is its source set: leave it out "
                       "(or cut with --mixed-sets)")
    if role != "sft":
        raise CutError(f"role {role!r}: only the `sft` role is cut from sft-record-v1 records")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise CutError("--max-tokens must be a positive integer")
    if not name or any(c in name for c in "/\\ ") or name.startswith("."):
        raise CutError(f"--name {name!r} is not a plain file name prefix")
    tokenizer_sha256, dictionary_sha256, encoder_sha256 = (_hex(tokenizer_sha256, "tokenizer_sha256"), _hex(dictionary_sha256, "dictionary_sha256"),
                                                          _hex(encoder_sha256, "encoder_sha256"))
    paths = [Path(p) for p in records]
    if not paths:
        raise CutError("no --records file given")
    for p in paths:
        if not p.is_file():
            raise CutError(f"{p}: no such file")
    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        if not out_dir.is_dir() or out_dir.is_symlink() or any(out_dir.iterdir()):
            raise CutError(f"{out_dir} already exists and is not an empty folder: nothing is overwritten")
    expected_markers = (_dictionary_marker_ids(dictionary_dir, tokenizer_sha256=tokenizer_sha256, dictionary_sha256=dictionary_sha256) if dictionary_dir is not None else None)
    pins = {"dictionary_sha256": dictionary_sha256, "encoder_sha256": encoder_sha256}

    stage = _staging_folder(out_dir, name)
    try:
        info: dict | None = None
        seen: set[str] = set()
        buffer: list[dict] = []
        group: tuple[str | None, str | None] | None = None      # (source set or None when mixed, split) of the documents in `buffer`
        tokens = 0
        shards: list[dict] = []
        left_out: list[dict] = []
        set_ids_read: set[str] = set()
        records_in = 0

        def flush() -> None:
            nonlocal buffer, tokens
            n = len(shards)
            shard_set, shard_split = group
            shard_description = {**table.get(shard_set, described), "split": (table.get(shard_set, described))["split"] if shard_split is None else shard_split}
            if shard_set is not None:
                shard_description["pack_id"] = shard_set
            try:
                manifest = ps.write_shard(stage, f"{name}-{n:06d}", buffer, role=role, tokenizer_sha256=tokenizer_sha256, vocab_size=info["vocab_size"],
                                          eos_id=info["markers"][EOS_NAME], allowed_special_ids=[info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)],
                                          special_ids=sorted(set(info["markers"].values())), dictionary_sha256=dictionary_sha256, encoder_sha256=encoder_sha256,
                                          max_tokens=max_tokens, description=shard_description)
            except ps.ShardError as exc:
                if str(exc) != NO_DOCUMENT:
                    raise CutError(f"{name}-{n:06d}: {exc}") from None
                # every document of this buffer is refused: list each with the writer's own reason and go on (never dropped silently)
                # (no shard is written for them, so none is named: the next shard that is written takes this number)
                for doc in buffer:
                    why = writer_reason(doc, info, max_tokens, role)
                    if why is None:
                        raise CutError(f"{name}-{n:06d}: the writer refused every document of a buffer, but one of them ({doc.get('id')!r}) has no reason to be left out")
                    left_out.append({"id": doc["id"] if isinstance(doc["id"], str) else None, "reason": why})
                buffer, tokens = [], 0
                return
            carry = []
            for entry in manifest["left_out"]:
                if entry["reason"] == "does_not_fit":
                    carry.append(buffer[entry["index"]])
                else:
                    left_out.append({"id": entry["id"], "reason": entry["reason"], "shard": manifest["shard_id"]})
            shards.append({"shard_id": manifest["shard_id"], "manifest_sha256": ps.sha256_file(stage / f"{manifest['shard_id']}.json"),
                           "documents": manifest["documents"], "token_count": manifest["token_count"], "trained_tokens": manifest["trained_tokens"],
                           "set": shard_set, "split": manifest["split"], "pack_id": manifest["pack_id"],
                           "description": {k: manifest[k] for k in ps.DESCRIPTION_KEYS}})
            buffer, tokens = carry, sum(len(d["input_ids"]) + 1 for d in carry)

        inputs = []
        for path in paths:
            file_set = None if file_sets is None else file_sets.get(path.name)
            if file_sets is not None and file_set is None:
                raise CutError(f"{path.name}: the file is not one of the parts of a planned set (file_sets names no set for it)")
            inputs.append({"file": path.name, "sha256": ps.sha256_file(path)} | ({} if file_sets is None else {"set": file_set}))
        state: dict = {}
        stated_split = stated_split_of(described, table, one_set_per_shard)
        for kind, *got in read_selected(paths, pins=pins, file_sets=file_sets, expected_markers=expected_markers, stated_split=stated_split, state=state):
            records_in += 1
            info = state.get("info")
            if kind == "left_out":
                left_out.append(got[0])
                continue
            rec, rec_set, label = got
            rid = rec.get("id")
            set_ids_read.add(rec_set)
            key = (rec_set if one_set_per_shard else None, label)
            if group is not None and key != group:
                while buffer:                  # the next record is of another set or split: the shard so far ends here
                    flush()
            if not buffer:
                group = key
            if is_usable_id(rid):                 # an id the writer refuses (not text, or empty) goes on to the writer, which leaves it out as bad_record with a null id; it is never a key
                if rid in seen:
                    left_out.append({"id": rid, "reason": "duplicate_id"})
                    continue
                seen.add(rid)
            buffer.append({k: rec.get(k) for k in DOC_KEYS})
            tokens += len(rec["input_ids"]) + 1
            while tokens >= max_tokens:
                flush()
        while buffer:
            flush()
        seen_sets = {sh["set"] for sh in shards if sh["set"] is not None} | {entry_set for entry_set in set_ids_read}
        unknown = sorted(set(table) - seen_sets)
        if unknown:
            raise CutError(f"set_descriptions names {unknown}, but no record is of that set")
        if require_set_descriptions:
            unstated = sorted(seen_sets - set(table))
            if unstated:
                raise CutError(f"--require-set-descriptions: the records hold sets {unstated} that set_descriptions does not state")
        if not shards:
            raise CutError("no record could be written: " + (f"{len(left_out)} were left out" if left_out else "the files held no records"))

        reasons: dict[str, int] = {}
        for entry in left_out:
            reasons[entry["reason"]] = reasons.get(entry["reason"], 0) + 1
        documents = sum(s["documents"] for s in shards)
        if documents + len(left_out) != records_in:
            raise CutError(f"counts do not reconcile: {records_in} records in, {documents} written, {len(left_out)} left out")
        release = {"release_version": 1, "role": role, "record_schema": "sft-record-v1",
                   "pins": {**pins, "tokenizer_sha256": tokenizer_sha256}, "vocab_size": info["vocab_size"], "eos_id": info["markers"][EOS_NAME],
                   "allowed_special_ids": sorted(info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)), "markers": {m: info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)},
                   "max_tokens": max_tokens, "description": described,
                   "one_set_per_shard": one_set_per_shard, "set_descriptions": table, "sets": sorted({sh["set"] for sh in shards if sh["set"] is not None}),
                   "inputs": inputs, "records_in": records_in, "documents": documents, "tokens": sum(s["token_count"] for s in shards),
                   "trained_tokens": sum(s["trained_tokens"] for s in shards), "left_out_by_reason": dict(sorted(reasons.items())),
                   "left_out": left_out, "shards": shards}
        tmp = stage / (RELEASE_FILE + ".tmp")
        tmp.write_text(json.dumps(release, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, stage / RELEASE_FILE)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if out_dir.is_dir():
        out_dir.rmdir()                  # an empty folder that was asked for: the rename needs the name free
    os.replace(stage, out_dir)
    return release


def writer_reason(doc: dict, info: dict, max_tokens: int, role: str = "sft") -> str | None:
    """THE writer's reason to leave a document out, or None when it writes it: an id that is not usable text is `bad_record`, then `post_shard.check_document`, then a document longer than
    one shard (`too_long_for_a_shard`). Shared by the planning of a cut (`cut_population`) and by a buffer of which the writer refuses every document (`cut_records`), so the two give the
    same reason for the same row (Data A's re-review of #2330 at 7f58abde: an all-refused buffer reported `too_long_for_a_shard` for a malformed id)."""
    if not is_usable_id(doc.get("id")):
        return "bad_record"
    eos = info["markers"][EOS_NAME]
    allowed = {info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)}
    reason = ps.check_document(doc, role, info["vocab_size"], allowed, set(info["markers"].values()) | allowed | {eos}, eos)
    if reason is None and len(doc["input_ids"]) + (0 if doc["input_ids"][-1] == eos else 1) > max_tokens:
        reason = "too_long_for_a_shard"
    return reason


def cut_population(paths, pins: dict, file_sets: dict, *, expected_markers: dict | None = None, stated_split=None, resolve_split=None,
                   max_tokens: int = DEFAULT_MAX_TOKENS, role: str = "sft") -> dict:
    """WHAT A FRESH CUT OF THESE ROWS WOULD CONTAIN, without writing it: `read_selected` (the cutter's own reading, same refusals) and then, row by row, the writer's own decision
    (`post_shard.check_document`, the too-long rule, the first row of an id wins). Returns {"info": the codec of the first record, "records_in", "rows": {record id: {"set", "split",
    "content_sha256", "reason", "digest"}} for the first row of every id (`reason` is the writer's reason to leave it out, else None, and `digest` is `document_digest` of the row), "left_out":
    [(id, reason)] for every row that is not written: a row that does not validate, has no set, repeats an id, or that the writer refuses}. `resolve_split(set, label)` is the split a document
    is cut under (`effective_split_of`). The reuse of a cut (`post_pipeline.attribution_problems`) and the release's shard stage (`post_validate`) both compare the cut with this."""
    state: dict = {}
    rows: dict = {}
    left_out: list = []
    records_in = 0
    for kind, *got in read_selected([Path(p) for p in paths], pins=pins, file_sets=file_sets, expected_markers=expected_markers,
                                    stated_split=stated_split or (lambda _set: None), state=state):
        records_in += 1
        if kind == "left_out":
            left_out.append((got[0]["id"], got[0]["reason"]))
            continue
        rec, rec_set, label = got
        rid = rec.get("id")
        if not is_usable_id(rid):             # the writer's reason and the id it records (null for a number, a list or an object, the empty text itself for empty text)
            left_out.append((rid if isinstance(rid, str) else None, "bad_record"))
            continue
        if rid in rows:
            left_out.append((rid, "duplicate_id"))
            continue
        info = state["info"]
        eos = info["markers"][EOS_NAME]
        doc = {k: rec.get(k) for k in DOC_KEYS}
        reason = writer_reason(doc, info, max_tokens, role)
        rows[rid] = {"set": rec_set, "effort": rec.get("effort"), "split": (resolve_split or (lambda _s, lab: lab))(rec_set, label), "content_sha256": rec.get("content_sha256"), "reason": reason,
                     "digest": None if reason else document_digest(rec["input_ids"], rec["loss_mask"], eos)}
        if reason is not None:
            left_out.append((rid, reason))
    return {"info": state.get("info"), "records_in": records_in, "rows": rows, "left_out": left_out}


def row_index(paths, pins: dict, file_sets: dict, *, expected_markers: dict | None = None, stated_split=None, state: dict | None = None) -> dict:
    """{record id: {"set", "content_sha256", "digest"}} of the rows a fresh cut WRITES (`cut_population`: the rows the writer refuses are not in it)."""
    pop = cut_population(paths, pins, file_sets, expected_markers=expected_markers, stated_split=stated_split)
    if state is not None:
        state["info"] = pop["info"]
    return {k: v for k, v in pop["rows"].items() if v["reason"] is None}


def row_sets(paths, pins: dict, file_sets: dict, **kw) -> dict:
    """{record id: source set} of `row_index`."""
    return {k: v["set"] for k, v in row_index(paths, pins, file_sets, **kw).items()}


def shard_documents_problem(folder, shard_ids, index: dict, *, entries: dict | None = None, complete: bool = False, role: str | None = None,
                            pins: dict | None = None) -> str | None:
    """Whether every document of the listed shards IS the input row `index` (`row_index`, or the `rows` of `cut_population` with `entries` and `complete`) keeps for its id, or the first
    difference: the `record_id`, `set_id` and `content_sha256` columns of its `.docs.parquet` are text, the set and `content_sha256` are the row's, and the ids and mask bits stored in the
    shard are the row's (`document_digest`). Metadata that agrees with itself is not enough: a hash rewritten in a sidecar, or a shard kept after its source row changed, is refused.
    `entries` ({shard id: its release entry}) adds the split: the entry's and the manifest's split are the split of every document in it. `complete` adds the other direction: every row the
    writer writes is in exactly one shard (an id may not be in two, and a row that is not in any is a missing document), so a cut that was made from other rows is not reused (Data A's
    re-reviews of #2330 at e65923ac and #2333 at d6dad457). With `entries`, each shard is also counted from its own documents and compared with its manifest and its release entry (`documents`,
    `token_count`, `trained_tokens`, the manifest's own `records_in` and left-out list, and the entry's `manifest_sha256` against the manifest file); the sidecar's `role`, `n_trained` and
    `n_tokens` columns are those of the documents (and `role` is the release's); and `pins` ({tokenizer_sha256, dictionary_sha256, encoder_sha256}) are the pins of the manifest and the
    files (Data A's re-review of #2330 at 1fccb9c8)."""
    import pyarrow.parquet as pq
    folder = Path(folder)
    seen: set = set()
    for sid in shard_ids:
        try:
            table = pq.read_table(folder / f"{sid}.docs.parquet", columns=["record_id", "set_id", "content_sha256", "role", "n_trained", "n_tokens", "doc_id", "effort", "pair_id"])
            ids, sets, hashes, roles, n_trained, n_tokens, doc_ids, efforts, pair_ids = (table.column(c).to_pylist() for c in ("record_id", "set_id", "content_sha256", "role", "n_trained", "n_tokens",
                                                                                                                              "doc_id", "effort", "pair_id"))
        except Exception as exc:  # noqa: BLE001  (an unreadable table is a reason to refuse)
            return f"{sid}: its .docs.parquet cannot be read ({type(exc).__name__})"
        try:
            shard = ps.open_shard(folder, sid, **{f"expect_{k}": v for k, v in (pins or {}).items()})
            if len(shard) != len(ids):
                return f"{sid}: {len(ids)} rows in .docs.parquet but {len(shard)} documents in the shard"
        except (ps.ShardError, OSError, ValueError, KeyError) as exc:
            return f"{sid}: the shard cannot be opened for the input check: {exc}"
        manifest = None
        if entries is not None:
            try:
                manifest = json.loads((folder / f"{sid}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return f"{sid}: its manifest cannot be read"
            if not isinstance(manifest, dict) or not isinstance(entries[sid], dict):
                return f"{sid}: its manifest or its release entry is not an object"
        tokens = trained = 0
        for n, (rid, sset, chash) in enumerate(zip(ids, sets, hashes)):
            if not isinstance(rid, str) or not isinstance(sset, str) or not isinstance(chash, str):
                return f"{sid}: the record_id, set_id and content_sha256 columns hold a value that is not text ({rid!r}, {sset!r}, {chash!r})"
            row = index.get(rid)
            if row is None or row.get("reason") is not None:
                return f"{sid}: document {rid!r} is not a row the inputs give" + (f" (the writer leaves it out: {row['reason']})" if row else "")
            if rid in seen:
                return f"{sid}: document {rid!r} is in the cut more than once"
            seen.add(rid)
            if row["set"] != sset:
                return f"{sid}: document {rid!r} is of set {sset!r} in the shard but the input rows say {row['set']!r}"
            if row["content_sha256"] != chash:
                return f"{sid}: document {rid!r} has a content_sha256 that is not its input row's"
            if doc_ids[n] != rid:
                return f"{sid}: document {rid!r} has the doc_id {doc_ids[n]!r} in .docs.parquet: it must be its record_id"
            if efforts[n] != row["effort"] or type(efforts[n]) is not type(row["effort"]):
                return f"{sid}: document {rid!r} has the effort {efforts[n]!r} in .docs.parquet, its input row's is {row['effort']!r}"
            if pair_ids[n] is not None:
                return f"{sid}: document {rid!r} has a pair_id in .docs.parquet, but the cutter writes none"
            ids_, bits = shard.doc(n)
            if _stored_digest(ids_, bits) != row["digest"]:
                return f"{sid}: document {rid!r} holds ids or mask bits that are not its input row's"
            tokens += len(ids_)
            trained += int(bits.sum())
            if not ps.is_count(n_trained[n]) or n_trained[n] != int(bits.sum()) or not ps.is_count(n_tokens[n]) or n_tokens[n] != len(ids_):
                return f"{sid}: document {rid!r} has n_trained or n_tokens in .docs.parquet that are not its own ({n_trained[n]!r}, {n_tokens[n]!r})"
            if roles[n] != (role if role is not None else roles[0]):
                return f"{sid}: document {rid!r} has role {roles[n]!r} in .docs.parquet, the release's is {role!r}"
            if manifest is not None:
                on_disk = manifest.get("split", KeyError)
                if entries[sid].get("split") != row["split"] or on_disk != row["split"]:
                    return f"{sid}: document {rid!r} is cut under split {row['split']!r} by the input rows, but the shard says {on_disk!r} (release entry {entries[sid].get('split')!r})"
        if manifest is not None:
            entry, left = entries[sid], manifest.get("left_out")
            counted = {"documents": len(ids), "token_count": tokens, "trained_tokens": trained}
            for key, value in counted.items():
                if manifest.get(key) != value or not ps.is_count(manifest.get(key)):
                    return f"{sid}: its manifest says {key} {manifest.get(key)!r}, the shard holds {value}"
                if entry.get(key) != value or not ps.is_count(entry.get(key)):
                    return f"{sid}: its release entry says {key} {entry.get(key)!r}, the shard holds {value}"
            if not isinstance(left, list) or not ps.is_count(manifest.get("records_in")) or manifest["records_in"] != len(ids) + len(left):
                return f"{sid}: its manifest's records_in is not its documents plus its left-out list"
            if role is not None and manifest.get("role") != role:
                return f"{sid}: its manifest's role is {manifest.get('role')!r}, the release's is {role!r}"
            if entry.get("manifest_sha256") != ps.sha256_file(folder / f"{sid}.json"):
                return f"{sid}: the release entry's manifest_sha256 is not the manifest file's"
    if complete:
        missing = sorted(k for k, v in index.items() if v.get("reason") is None and k not in seen)
        if missing:
            return f"{len(missing)} rows the inputs give are in no shard of the cut (for example {missing[0]!r}): the cut was made from other rows"
    return None


def release_binding_problem(rel: dict, folder, paths, pins: dict, file_sets: dict, *, expected_markers: dict | None = None) -> str | None:
    """THE comparison of an existing cut with the cut its input rows give (`cut_population`), shared by the resumption of a cut (`post_pipeline`) and the `shard` stage of the release
    (`post_validate`), so neither can accept what the other refuses (Data A's re-reviews of #2330 and #2333). The cut is the same cut when, besides what the callers check of its
    description and inputs:
    1. the vocabulary size, the EOS id, the allowed ids and the NAMED marker ids of the release, and of every shard manifest, are the first record's (the nine names to ids, not
       only the sorted ids: a swap of two ids is a different dictionary), and the marker ids are the dictionary's own when `expected_markers` is given;
    2. every row that the writer leaves out is in `left_out` of the release with the writer's reason, and nothing else is, and `records_in` and `documents` are the rows read and written;
    3. every row that the writer writes is in exactly one shard, as the same document (its set, content hash, ids and mask bits), under the split the rows give it: the label of the record,
       else the described split of its set."""
    desc, table, one = rel.get("description"), rel.get("set_descriptions"), rel.get("one_set_per_shard")
    if not isinstance(desc, dict) or not isinstance(table, dict) or not isinstance(one, bool):
        return "the release's description, set_descriptions or one_set_per_shard is missing: the split of its records cannot be checked"
    max_tokens = rel.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        return "the release's max_tokens is not a positive whole number"
    try:
        pop = cut_population(paths, pins, file_sets, expected_markers=expected_markers, stated_split=stated_split_of(desc, table, one),
                             resolve_split=effective_split_of(desc, table, one), max_tokens=max_tokens)
    except CutError as exc:
        return f"the input rows do not read as the cutter reads them: {exc}"
    except (OSError, EOFError, UnicodeDecodeError, KeyError, TypeError, AttributeError) as exc:
        return f"an input cannot be read to check the cut against it ({type(exc).__name__})"
    info = pop["info"]
    if info is None:
        return "the inputs hold no record, so the cut has nothing it could be made from"
    names = (*CHAT_MARKERS, EOS_NAME)
    markers = {m: info["markers"][m] for m in names}
    ids = sorted(markers.values())
    if rel.get("vocab_size") != info["vocab_size"] or rel.get("eos_id") != markers[EOS_NAME] or rel.get("allowed_special_ids") != ids:
        return "the vocabulary size or the marker ids of the input records are not the release's"
    if rel.get("markers") != markers:
        return ("the release does not name the marker ids the input records give (the name of every one of the nine to its id)" if isinstance(rel.get("markers"), dict)
                else "the release names no marker ids (`markers`): it was cut before the names were recorded; cut it again")
    rel_pins = rel.get("pins")
    if not isinstance(rel_pins, dict) or any(rel_pins.get(k) != pins[k] for k in ("dictionary_sha256", "encoder_sha256")) or not isinstance(rel_pins.get("tokenizer_sha256"), str) \
            or ("tokenizer_sha256" in pins and rel_pins["tokenizer_sha256"] != pins["tokenizer_sha256"]):
        return "the release's pins are not the pins given (dictionary, encoder and tokenizer sha256)"
    if rel.get("role") != "sft":
        return f"the release's role is {rel.get('role')!r}, not 'sft'"
    shards = rel.get("shards") if isinstance(rel.get("shards"), list) else []
    if any(not isinstance(e, dict) for e in shards):
        return "the release lists a shard entry that is not an object"
    entries = {}
    manifest_left: dict = {}
    for entry in shards:
        sid = entry.get("shard_id") if isinstance(entry, dict) else None
        if not isinstance(sid, str) or sid in entries:
            return "the release lists a shard without an id, or one shard twice"
        entries[sid] = entry
        try:
            manifest = json.loads((Path(folder) / f"{sid}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return f"{sid}: its manifest cannot be read for the codec"
        if not isinstance(manifest, dict):
            return f"{sid}: its manifest is not a JSON object"
        if (manifest.get("vocab_size"), manifest.get("eos_id"), manifest.get("allowed_special_ids")) != (info["vocab_size"], markers[EOS_NAME], ids):
            return f"{sid}: its manifest's vocabulary size, EOS id or allowed ids are not the input records'"
        listed = manifest.get("left_out")
        if not isinstance(listed, list) or any(not isinstance(x, dict) or not isinstance(x.get("reason"), str) or "id" not in x or not (x["id"] is None or isinstance(x["id"], str))
                                               or not ps.is_count(x.get("index")) for x in listed):
            return f"{sid}: its manifest's left_out is not a list of entries that each have a text reason, an `id` key that is text or null and an index"
        manifest_left[sid] = sorted((json.dumps(x["id"]), x["reason"]) for x in listed if x["reason"] != "does_not_fit")
    try:
        on_disk = set(ps.list_shards(folder))
    except (ps.ShardError, OSError, ValueError) as exc:
        return f"the folder's shards cannot be listed: {exc}"
    if on_disk != set(entries):
        return (f"the folder holds a shard the release does not list ({sorted(on_disk - set(entries))[0]!r}): a reader of the folder would read documents the release does not count" if on_disk - set(entries)
                else f"the release lists a shard that is not in the folder ({sorted(set(entries) - on_disk)[0]!r})")
    written = [k for k, v in pop["rows"].items() if v["reason"] is None]
    left = rel.get("left_out")
    if not isinstance(left, list) or any(not isinstance(e, dict) or not isinstance(e.get("reason"), str) or "id" not in e or not (e["id"] is None or isinstance(e["id"], str))
                                         or ("shard" in e and not isinstance(e["shard"], str)) for e in left):
        return "the release's left_out is not a list of entries that each have a text reason and an `id` that is text or null (an entry without the key is not an explicit null)"
    unknown = sorted({e["shard"] for e in left if "shard" in e} - set(entries))
    if unknown:
        return f"the release's left_out names the shard {unknown[0]!r}, which the release does not list"
    for sid, mine in manifest_left.items():
        theirs = sorted((json.dumps(e["id"]), e["reason"]) for e in left if e.get("shard") == sid)
        if theirs != mine:
            return (f"{sid}: its manifest leaves out {len(mine)} documents for a reason of its own, the release's left_out names {len(theirs)} under that shard: "
                    "the manifest and the release must say the same")
    have = sorted((json.dumps(e["id"]), e["reason"]) for e in left)
    want = sorted((json.dumps(i), r) for i, r in pop["left_out"])
    if have != want:
        return f"the rows the inputs give that the writer leaves out are not the release's left_out ({len(want)} rows by the inputs, {len(have)} in the release)"
    if not (ps.is_count(rel.get("records_in")) and rel["records_in"] == pop["records_in"] and ps.is_count(rel.get("documents")) and rel["documents"] == len(written)):
        return f"the release counts {rel.get('records_in')} rows in and {rel.get('documents')} documents; the inputs give {pop['records_in']} and {len(written)}"
    problem = shard_documents_problem(folder, list(entries), pop["rows"], entries=entries, complete=True, role=rel["role"],
                                      pins={"tokenizer_sha256": rel_pins["tokenizer_sha256"], "dictionary_sha256": rel_pins["dictionary_sha256"], "encoder_sha256": rel_pins["encoder_sha256"],
                                            "vocab_size": info["vocab_size"]})
    if problem:
        return problem
    reasons: dict = {}
    for e in left:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    totals = {"tokens": sum(e["token_count"] for e in entries.values()), "trained_tokens": sum(e["trained_tokens"] for e in entries.values())}
    for key, value in totals.items():
        if rel.get(key) != value or not ps.is_count(rel.get(key)):
            return f"the release says {key} {rel.get(key)!r}, its shards hold {value}"
    by_reason = rel.get("left_out_by_reason")
    if not isinstance(by_reason, dict) or any(not ps.is_count(v) for v in by_reason.values()) or by_reason != dict(sorted(reasons.items())):
        return "the release's left_out_by_reason is not the count of its left_out entries by reason (each a whole number: `True` and `1.0` are not counts)"
    return None


def _stored_digest(ids, bits) -> str:
    """`document_digest` of a document as it is stored: the EOS and the first-token bit are already in it."""
    import hashlib
    return hashlib.sha256(json.dumps([ids.tolist(), bits.tolist()], separators=(",", ":")).encode("ascii")).hexdigest()


def load_set_descriptions(path) -> dict | None:
    """The JSON file of --set-descriptions: an object of set id to object. None when no file is given."""
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CutError(f"{path}: not a JSON file ({exc})") from None
    if not isinstance(data, dict):
        raise CutError(f"{path}: must be a JSON object of set id to descriptive fields")
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", action="append", required=True, metavar="FILE", help="a .jsonl or .jsonl.gz of sft-record-v1 records (repeat for several)")
    ap.add_argument("--out", required=True, help="the shard folder: must not exist, or be empty (staged in <out>.tmp and renamed when complete)")
    ap.add_argument("--dictionary-sha256", required=True, help="the dictionary digest the records must carry")
    ap.add_argument("--encoder-sha256", required=True, help="the encoder digest the records must carry")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--tokenizer-sha256", help="Team 1's tokenizer_sha256: the sha256 of tokenizer_p1536.json inside the dictionary")
    group.add_argument("--dictionary", help="the dictionary folder: the sha256 of its tokenizer_p1536.json is used")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="tokens per shard (default %(default)s)")
    ap.add_argument("--name", default="post", help="shard name prefix (default %(default)s)")
    ap.add_argument("--mixed-sets", action="store_true", help="let one shard hold records of several source sets (default: one set per shard, the shard's "
                    "pack_id is its set, as Data A requires for a production cut). A split is one per shard either way.")
    ap.add_argument("--set-descriptions", type=Path, metavar="JSON", help='a JSON object {"<set>": {"language": ..., "domain": ...}} of the descriptive fields '
                    "of each source set's shards (any of the nine); laid over the flags below, a set's own value winning. Needs one set per shard.")
    ap.add_argument("--require-set-descriptions", action="store_true", help="refuse a cut whose records hold a set that --set-descriptions does not state "
                    "(a production cut: a field that is not known stays null, but a set that is not stated at all is a mistake)")
    for key in ps.DESCRIPTION_KEYS:        # Team 1's descriptive manifest fields; none given means null, never a guess (see sft/README.md)
        ap.add_argument("--" + key.replace("_", "-"), dest="desc_" + key, default=None, metavar="TEXT",
                        help=f"manifest field {key} for every shard of the cut (default: null)")
    args = ap.parse_args(argv)
    description = {key: getattr(args, "desc_" + key) for key in ps.DESCRIPTION_KEYS if getattr(args, "desc_" + key) is not None}
    if args.dictionary:
        tok = Path(args.dictionary) / "tokenizer_p1536.json"
        if not tok.is_file():
            raise CutError(f"{tok}: no such file")
        args.tokenizer_sha256 = ps.sha256_file(tok)
    release = cut_records(args.records, args.out, tokenizer_sha256=args.tokenizer_sha256, dictionary_sha256=args.dictionary_sha256,
                          encoder_sha256=args.encoder_sha256, name=args.name, max_tokens=args.max_tokens, dictionary_dir=args.dictionary,
                          description=description, one_set_per_shard=not args.mixed_sets, set_descriptions=load_set_descriptions(args.set_descriptions),
                          require_set_descriptions=args.require_set_descriptions)
    print(json.dumps({k: release[k] for k in ("records_in", "documents", "tokens", "trained_tokens", "left_out_by_reason")} | {"shards": len(release["shards"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
