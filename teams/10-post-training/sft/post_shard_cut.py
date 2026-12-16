#!/usr/bin/env python3
"""Cut `sft-record-v1` records into post-training shards (G10; spec: docs/post_training_shard_spec_v1.md, section 6).

    python post_shard_cut.py --records set_a.jsonl --records set_b.jsonl.gz --out shards/ \\
        --dictionary-sha256 HEX --encoder-sha256 HEX (--tokenizer-sha256 HEX | --dictionary DIR) [--max-tokens N] [--name post]

The records are what `sft/convert.py` writes on the native route. Every record is checked with `native_codec.validate_record` against the two
pins you give (the dictionary and the encoder digests); the records' own provenance is never trusted for them. A record from another
dictionary or encoder stops the run. A record that fails the check, or that `post_shard.write_shard` leaves out (a repeated id, a document
with no target, a special id that is not a chat marker, ...), is listed with its reason in `release.manifest`, never dropped silently.

The chat markers are the eight of `sft/sft_mix_proposal.md` plus the end-of-text id, by name, and their ids are read from the records' codec
provenance (every record must carry the same vocabulary size and markers). `tokenizer_sha256` is Team 1's: the sha256 of the
`tokenizer_p1536.json` file inside the dictionary folder (`--dictionary DIR` computes it), or the hex digest given with `--tokenizer-sha256`.
It has no default: the records do not carry it.

The shards are named `<name>-000000`, `<name>-000001`, ... and hold at most `--max-tokens` tokens each (default 16,777,216; the rows of one
shard are held in memory). A document that does not fit goes to the next shard. Ids are unique across the whole release. The command stops if
`<out>` already holds a shard of that name. Every shard is re-read against its source rows by `write_shard` before it counts.

`release.manifest` (JSON, not named `*.json` so that `post_shard.list_shards` does not read it as a shard) holds the pins, each shard's manifest
sha256, the counts, the left-out documents by reason with their ids, and the sha256 of each input file. It holds ids and hashes only, no text.

Only the `sft` role is cut here: the RL-prompt and DPO records are other record formats, and the spec's section 3 says what they need.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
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
DOC_KEYS = ("id", "set", "effort", "content_sha256", "input_ids", "loss_mask")
HEX64 = set("0123456789abcdef")


class CutError(SystemExit):
    """A refusal that stops the run before or between shards (the message is the whole explanation)."""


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
    return {"vocab_size": vocab, "markers": dict(markers), "dictionary_sha256": codec.get("dictionary_sha256"), "encoder_sha256": codec.get("encoder_sha256")}


def cut_records(records, out_dir, *, tokenizer_sha256: str, dictionary_sha256: str, encoder_sha256: str, name: str = "post",
                max_tokens: int = DEFAULT_MAX_TOKENS, role: str = "sft") -> dict:
    """Write the shards and `release.manifest`; returns the release dict. `records` are paths (.jsonl or .jsonl.gz)."""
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
    if out_dir.is_dir() and (any(out_dir.glob(f"{name}-*.json")) or (out_dir / RELEASE_FILE).exists()):
        raise CutError(f"{out_dir} already holds shards named {name}-* or a {RELEASE_FILE}: nothing is overwritten")
    import native_codec as nc  # noqa: PLC0415  validate_record: the one rule for what a valid record is
    pins = {"dictionary_sha256": dictionary_sha256, "encoder_sha256": encoder_sha256}

    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict | None = None
    seen: set[str] = set()
    buffer: list[dict] = []
    tokens = 0
    shards: list[dict] = []
    left_out: list[dict] = []
    records_in = 0

    def flush() -> None:
        nonlocal buffer, tokens
        n = len(shards)
        try:
            manifest = ps.write_shard(out_dir, f"{name}-{n:06d}", buffer, role=role, tokenizer_sha256=tokenizer_sha256, vocab_size=info["vocab_size"],
                                      eos_id=info["markers"][EOS_NAME], allowed_special_ids=[info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)],
                                      special_ids=sorted(set(info["markers"].values())), dictionary_sha256=dictionary_sha256, encoder_sha256=encoder_sha256,
                                      max_tokens=max_tokens)
        except ps.ShardError as exc:
            raise CutError(f"{name}-{n:06d}: {exc}") from None
        carry = []
        for entry in manifest["left_out"]:
            if entry["reason"] == "does_not_fit":
                carry.append(buffer[entry["index"]])
            else:
                left_out.append({"id": entry["id"], "reason": entry["reason"], "shard": manifest["shard_id"]})
        shards.append({"shard_id": manifest["shard_id"], "manifest_sha256": ps.sha256_file(out_dir / f"{manifest['shard_id']}.json"),
                       "documents": manifest["documents"], "token_count": manifest["token_count"], "trained_tokens": manifest["trained_tokens"]})
        buffer, tokens = carry, sum(len(d["input_ids"]) + 1 for d in carry)

    inputs = []
    for path in paths:
        inputs.append({"file": path.name, "sha256": ps.sha256_file(path)})
        for number, line in _lines(path):
            where = f"{path.name} line {number}"
            try:
                rec = json.loads(line)
            except ValueError:
                raise CutError(f"{where}: not JSON") from None
            if not isinstance(rec, dict):
                raise CutError(f"{where}: a record must be a JSON object")
            records_in += 1
            this = _codec_info(rec, where)
            if (this["dictionary_sha256"], this["encoder_sha256"]) != (dictionary_sha256, encoder_sha256):
                raise CutError(f"{where}: the record was made with another dictionary or encoder than the pins given")
            if info is None:
                info = this
            elif (this["vocab_size"], this["markers"]) != (info["vocab_size"], info["markers"]):
                raise CutError(f"{where}: the vocabulary size or the markers differ from the first record's")
            rid = rec.get("id")
            try:
                nc.validate_record(rec, expect_codec=pins)
            except ValueError as exc:
                left_out.append({"id": rid if isinstance(rid, str) else None, "reason": "invalid_record", "detail": str(exc)[:160]})
                continue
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
               "allowed_special_ids": sorted(info["markers"][m] for m in (*CHAT_MARKERS, EOS_NAME)), "max_tokens": max_tokens,
               "inputs": inputs, "records_in": records_in, "documents": documents, "tokens": sum(s["token_count"] for s in shards),
               "trained_tokens": sum(s["trained_tokens"] for s in shards), "left_out_by_reason": dict(sorted(reasons.items())),
               "left_out": left_out, "shards": shards}
    tmp = out_dir / (RELEASE_FILE + ".tmp")
    tmp.write_text(json.dumps(release, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir / RELEASE_FILE)
    return release


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", action="append", required=True, metavar="FILE", help="a .jsonl or .jsonl.gz of sft-record-v1 records (repeat for several)")
    ap.add_argument("--out", required=True, help="the shard folder (created; nothing in it is overwritten)")
    ap.add_argument("--dictionary-sha256", required=True, help="the dictionary digest the records must carry")
    ap.add_argument("--encoder-sha256", required=True, help="the encoder digest the records must carry")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--tokenizer-sha256", help="Team 1's tokenizer_sha256: the sha256 of tokenizer_p1536.json inside the dictionary")
    group.add_argument("--dictionary", help="the dictionary folder: the sha256 of its tokenizer_p1536.json is used")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="tokens per shard (default %(default)s)")
    ap.add_argument("--name", default="post", help="shard name prefix (default %(default)s)")
    args = ap.parse_args(argv)
    if args.dictionary:
        tok = Path(args.dictionary) / "tokenizer_p1536.json"
        if not tok.is_file():
            raise CutError(f"{tok}: no such file")
        args.tokenizer_sha256 = ps.sha256_file(tok)
    release = cut_records(args.records, args.out, tokenizer_sha256=args.tokenizer_sha256, dictionary_sha256=args.dictionary_sha256,
                          encoder_sha256=args.encoder_sha256, name=args.name, max_tokens=args.max_tokens)
    print(json.dumps({k: release[k] for k in ("records_in", "documents", "tokens", "trained_tokens", "left_out_by_reason")} | {"shards": len(release["shards"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
