#!/usr/bin/env python3
"""Write and read post-training shards with a per-token loss mask (G10; spec: docs/post_training_shard_spec_v1.md).

A shard is Team 1's shard (`<id>.bin`, `<id>.idx.npy`, `<id>.docs.parquet`) plus `<id>.mask` and a manifest `<id>.json`.
This module is the writer, the reader and the parity check of the spec's sections 2, 4 and 6. It changes no other team's file.

    write_shard(out_dir, shard_id, docs, **pins)   one shard from documents (the rows of `sft-record-v1` records)
    open_shard(out_dir, shard_id)                  a checked reader: tokens, mask bits, boundaries, labels with -100
    check_shard(out_dir, shard_id, docs)           re-read the shard and compare every document with its source row

A document is a dict with `id`, `input_ids`, `loss_mask`, and optionally `set`, `effort`, `content_sha256`, `pair_id`. The role
(`sft`, `rl_prompt`, `dpo_chosen`, `dpo_rejected`) is a property of the shard. Every file is written to `<name>.tmp` and renamed,
and the manifest is renamed last: a shard without a manifest is not a shard (the spec's failure model).

`.bin`: Team 1's header (shard_format_v1.md): slots 3 to 10 hold the manifest's `dictionary_sha256` when the shard has one (Team 1's dictionary shard contract,
check_dictionary_shard.py), else its `tokenizer_sha256`. `header_pin` is that rule; the writer stamps it and `open_shard` refuses a shard whose header holds anything else,
the tokenizer digest of a dictionary shard included.

`.mask`: 1,024-byte header (256 little-endian int32: magic 20261026, version 1, token count, sha256 of the `.bin` payload in
slots 3 to 10, zeros), then ceil(tokens / 8) bytes. Token i is bit i % 8 (least significant first) of byte i // 8.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

BIN_MAGIC, BIN_VERSION = 20261025, 2          # Team 1's shard header (shard_format_v1.md)
MASK_MAGIC, MASK_VERSION = 20261026, 1
HEADER_BYTES = 1024
IGNORE = -100
ROLES = ("sft", "rl_prompt", "dpo_chosen", "dpo_rejected")
MANIFEST_VERSION = 1

# Team 1's manifest (`shards/shard_format_v1.md`), which TSAI's `adapters/run_checks.py` (SHARD-01, SHARD-03, DATA-06) and the shard readers look for.
# The manifest carries it next to the fields of this module, so a reader of either layout finds what it needs.
BASE_SCHEMA = "shard-v1"
BASE_FORMAT, BASE_TOKEN_DTYPE = "brahmic_u32_v2+doc_index", "uint32"      # the `.bin` of Team 1's check_shard.py: the same header and uint32 payload
SPLITS = ("train", "validation")                                           # test and benchmark data are never sharded (Team 1's eval firewall)
PROVENANCE = ("native", "translated")                                      # `translation_provenance`
DESCRIPTION_KEYS = ("pack_id", "dataset_version", "language", "script", "domain", "capability_lane", "split", "programming_language",
                    "translation_provenance")


class ShardError(ValueError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---- the mask bits

def pack_bits(mask) -> bytes:
    """One bit per entry, token i at bit i % 8 (least significant first) of byte i // 8; bits past the end are zero."""
    return np.packbits(np.asarray(mask, dtype=np.uint8), bitorder="little").tobytes()


def unpack_bits(data: bytes, start: int, end: int) -> np.ndarray:
    """Bits [start, end) as uint8 0/1."""
    if not 0 <= start <= end <= len(data) * 8:
        raise ShardError(f"bits {start}..{end} are outside the {len(data) * 8} stored")
    first, last = start // 8, (end + 7) // 8
    bits = np.unpackbits(np.frombuffer(data[first:last], dtype=np.uint8), bitorder="little")
    return bits[start - first * 8:end - first * 8].copy()


def _header(magic: int, version: int, count: int, sha_hex: str | None) -> bytes:
    h = np.zeros(256, dtype="<i4")
    h[0], h[1], h[2] = magic, version, count
    if sha_hex:
        raw = bytes.fromhex(sha_hex)
        if len(raw) != 32:
            raise ShardError("a sha256 is 32 bytes")
        h[3:11] = np.frombuffer(raw, dtype="<i4")
    return h.tobytes()


def _header_sha(header: np.ndarray) -> str:
    return header[3:11].astype("<i4").tobytes().hex()


def header_pin(dictionary_sha256: str | None, tokenizer_sha256: str) -> str:
    """The sha256 that slots 3-10 of a `.bin` header hold. Team 1's dictionary shard contract (check_dictionary_shard.py, shard_format_v1.md): a shard whose manifest has
    `dictionary_sha256` carries that digest in its header, not the tokenizer's; a tokenizer shard (no dictionary) carries `tokenizer_sha256`."""
    return dictionary_sha256 or tokenizer_sha256


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


# ---- the writer

def is_count(value) -> bool:
    """A count in a manifest or a release: a whole number that is not a boolean and not negative (`3.0` and `True` equal `3` and `1` but are not counts)."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def check_document(doc: dict, role: str, vocab_size: int, allowed_special: set[int], special_ids: set[int], eos_id: int) -> str | None:
    """None when the document can be written, else the reason it is left out."""
    ids, mask = doc.get("input_ids"), doc.get("loss_mask")
    if not isinstance(ids, (list, tuple)) or not isinstance(mask, (list, tuple)) or len(ids) != len(mask) or len(ids) == 0:
        return "bad_record"
    if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < vocab_size for x in ids):
        return "id_out_of_range"
    if any(m not in (0, 1) or isinstance(m, bool) for m in mask):
        return "bad_record"
    body = ids[:-1] if ids[-1] == eos_id else ids
    if any(x in special_ids and x not in allowed_special for x in body):
        return "disallowed_special_id"
    if any(x == eos_id for x in body):
        return "eos_inside"
    targets = sum(mask[1:])                         # the writer clears bit 0 (nothing precedes the first token), so a target at token 0 is not one
    if role == "sft" and targets == 0:
        return "zero_targets"                       # the SFT readers refuse such a record
    if role in ("dpo_chosen", "dpo_rejected") and targets == 0:
        return "zero_targets"
    if role == "rl_prompt" and sum(mask) != 0:
        return "prompt_has_targets"                 # nothing of a prompt is trained
    return None


def _base_fields(out_dir: Path, shard_id: str, m: dict) -> dict:
    """The fields of Team 1's manifest that follow from the files themselves: the `.bin` is the payload (its hash is the whole file's, header
    included, as `check_shard.py` and run_checks SHARD-01 read it), the `.idx.npy` is the index, and the counts and the EOS are this shard's own."""
    return {"schema_version": BASE_SCHEMA, "format": BASE_FORMAT, "token_dtype": BASE_TOKEN_DTYPE,
            "payload_uri": f"{shard_id}.bin", "payload_sha256": m["bin_sha256"], "payload_bytes": (out_dir / f"{shard_id}.bin").stat().st_size,
            "index_uri": f"{shard_id}.idx.npy", "index_sha256": m["idx_sha256"],
            "doc_count": m["documents"], "eos_token_id": m["eos_id"]}


def _check_base_fields(shard_id: str, m: dict, out_dir: Path) -> None:
    """A manifest that carries Team 1's fields (`schema_version`) must agree with its own fields and with the files: the same hashes, the byte
    size of the `.bin` (1,024 + 4 per token), the document and token counts and the EOS. One that does not carry them (a shard written before
    this check) is read as before."""
    if "schema_version" not in m:
        return
    if m["schema_version"] != BASE_SCHEMA:
        raise ShardError(f"{shard_id}: schema_version is {m['schema_version']!r}, not {BASE_SCHEMA!r}")
    want = {"format": BASE_FORMAT, "token_dtype": BASE_TOKEN_DTYPE, "payload_uri": f"{shard_id}.bin", "index_uri": f"{shard_id}.idx.npy",
            "payload_sha256": m.get("bin_sha256"), "index_sha256": m.get("idx_sha256"), "doc_count": m.get("documents"),
            "eos_token_id": m.get("eos_id"), "payload_bytes": HEADER_BYTES + 4 * m.get("token_count", -1)}
    for key, value in want.items():
        if m.get(key) != value:
            raise ShardError(f"{shard_id}: manifest {key} is {m.get(key)!r}, the shard's own fields say {value!r}")
    size = (out_dir / f"{shard_id}.bin").stat().st_size
    if size != m["payload_bytes"]:
        raise ShardError(f"{shard_id}.bin is {size} bytes, the manifest says payload_bytes {m['payload_bytes']}")
    missing = [k for k in DESCRIPTION_KEYS if k not in m]
    if missing:
        raise ShardError(f"{shard_id}: manifest lacks the descriptive fields {missing} (a field that is not known is None, not absent)")
    try:
        shard_description({k: m[k] for k in DESCRIPTION_KEYS})     # the stored values are held to what the writer accepts (Data A review of #2328)
    except ShardError as e:
        raise ShardError(f"{shard_id}: manifest descriptive fields are not valid: {e}") from e


def shard_description(description: dict | None) -> dict:
    """The nine descriptive fields of Team 1's manifest, from what the caller states: every key of `DESCRIPTION_KEYS` is present, `None` when the
    caller gave nothing (a value this module cannot know is never invented). A key that is not one of the nine, a value that is not a non-empty
    string, a `split` outside `train` and `validation`, or a `translation_provenance` outside `native` and `translated` raises ShardError."""
    description = {} if description is None else dict(description)
    unknown = sorted(set(description) - set(DESCRIPTION_KEYS))
    if unknown:
        raise ShardError(f"unknown description keys {unknown}; the keys are {list(DESCRIPTION_KEYS)}")
    out = {}
    for key in DESCRIPTION_KEYS:
        value = description.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ShardError(f"description {key} must be a non-empty string or None, not {value!r}")
        out[key] = value
    if out["split"] is not None and out["split"] not in SPLITS:
        raise ShardError(f"description split {out['split']!r} is not one of {SPLITS}")
    if out["translation_provenance"] is not None and out["translation_provenance"] not in PROVENANCE:
        raise ShardError(f"description translation_provenance {out['translation_provenance']!r} is not one of {PROVENANCE}")
    return out


def write_shard(out_dir, shard_id: str, docs: Sequence[dict], *, role: str, tokenizer_sha256: str, vocab_size: int, eos_id: int,
                allowed_special_ids: Sequence[int], special_ids: Sequence[int], dictionary_sha256: str | None = None,
                encoder_sha256: str | None = None, record_schema: str = "sft-record-v1", max_tokens: int = 1 << 26,
                description: dict | None = None) -> dict:
    """Write one shard. Returns the manifest. Documents that cannot be written are listed with a reason (`left_out`), never dropped silently:
    `records_in == documents + len(left_out)` is checked before anything is renamed into place, and the finished shard is re-read and compared with the source rows (`check_shard`) before this returns; a shard that fails is removed. Each `left_out` entry carries the source row's `index`. `special_ids` is every special id of the dictionary; the ones not in `allowed_special_ids` may not occur in a document. A document gets one terminal EOS (the
    record's own when its last id is the EOS, else appended with mask 0); the first token of every document has mask bit 0.
    `description` states the descriptive fields of Team 1's manifest (`shard_description`); a field it does not state is `None`."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    if role not in ROLES:
        raise ShardError(f"role {role!r} is not one of {ROLES}")
    described = shard_description(description)             # refused before any file is written
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed, specials = set(allowed_special_ids), set(special_ids) | set(allowed_special_ids) | {eos_id}
    seen: set[str] = set()
    kept: list[dict] = []
    left_out: list[dict] = []
    total = 0
    for index, doc in enumerate(docs):
        doc_id = doc.get("id")
        reason = None
        if not isinstance(doc_id, str) or not doc_id:
            reason = "bad_record"
        elif doc_id in seen:
            reason = "duplicate_id"
        else:
            reason = check_document(doc, role, vocab_size, allowed, specials, eos_id)
        if reason is None:
            n = len(doc["input_ids"]) + (0 if doc["input_ids"][-1] == eos_id else 1)
            if n > max_tokens:
                reason = "too_long_for_a_shard"
            elif total + n > max_tokens:
                reason = "does_not_fit"            # the caller starts the next shard with it
        if reason is not None:
            left_out.append({"id": doc_id if isinstance(doc_id, str) else None, "index": index, "reason": reason})
            continue
        seen.add(doc_id)
        ids = list(doc["input_ids"])
        mask = list(doc["loss_mask"])
        if ids[-1] != eos_id:
            ids.append(eos_id)
            mask.append(0)
        mask[0] = 0
        kept.append({"doc": doc, "ids": ids, "mask": mask})
        total += len(ids)
    if len(kept) + len(left_out) != len(docs):
        raise ShardError("records in do not equal documents written plus left out")
    if not kept:
        raise ShardError("no document to write")
    tokens = np.fromiter((x for k in kept for x in k["ids"]), dtype="<u4", count=total)
    mask_all = np.fromiter((m for k in kept for m in k["mask"]), dtype=np.uint8, count=total)
    starts = np.zeros(len(kept) + 1, dtype=np.int64)
    np.cumsum([len(k["ids"]) for k in kept], out=starts[1:])
    payload = tokens.tobytes()
    bin_bytes = _header(BIN_MAGIC, BIN_VERSION, total, header_pin(dictionary_sha256, tokenizer_sha256)) + payload
    bin_sha = sha256_bytes(payload)
    mask_bytes = _header(MASK_MAGIC, MASK_VERSION, total, bin_sha) + pack_bits(mask_all)
    idx_tmp = out_dir / f"{shard_id}.idx.npy.tmp"
    with open(idx_tmp, "wb") as handle:
        np.save(handle, starts)
    cols = {
        "doc_id": [k["doc"]["id"] for k in kept],
        "n_tokens": [len(k["ids"]) for k in kept],
        "record_id": [k["doc"]["id"] for k in kept],
        "set_id": [k["doc"].get("set") for k in kept],
        "content_sha256": [k["doc"].get("content_sha256") for k in kept],
        "effort": [k["doc"].get("effort") for k in kept],
        "n_trained": [int(sum(k["mask"])) for k in kept],
        "role": [role] * len(kept),
        "pair_id": [k["doc"].get("pair_id") for k in kept],
    }
    docs_tmp = out_dir / f"{shard_id}.docs.parquet.tmp"
    pq.write_table(pa.table(cols), docs_tmp)
    _write_atomic(out_dir / f"{shard_id}.bin", bin_bytes)
    _write_atomic(out_dir / f"{shard_id}.mask", mask_bytes)
    os.replace(idx_tmp, out_dir / f"{shard_id}.idx.npy")
    os.replace(docs_tmp, out_dir / f"{shard_id}.docs.parquet")
    manifest = {
        "manifest_version": MANIFEST_VERSION, "shard_id": shard_id, "role": role, "record_schema": record_schema,
        "documents": len(kept), "token_count": total, "trained_tokens": int(mask_all.sum()),
        "records_in": len(docs), "left_out": left_out,
        "tokenizer_sha256": tokenizer_sha256, "dictionary_sha256": dictionary_sha256, "encoder_sha256": encoder_sha256,
        "vocab_size": vocab_size, "eos_id": eos_id, "allowed_special_ids": sorted(allowed),
        "bin_payload_sha256": bin_sha, "bin_sha256": sha256_file(out_dir / f"{shard_id}.bin"),
        "mask_sha256": sha256_file(out_dir / f"{shard_id}.mask"),
        "idx_sha256": sha256_file(out_dir / f"{shard_id}.idx.npy"),
        "docs_sha256": sha256_file(out_dir / f"{shard_id}.docs.parquet"),
    }
    manifest.update(_base_fields(out_dir, shard_id, manifest), **described)
    _write_atomic(out_dir / f"{shard_id}.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    try:                                            # spec section 6.5: the parity re-read is always on; a shard that fails it is not left behind
        check_shard(out_dir, shard_id, docs, expect_tokenizer_sha256=tokenizer_sha256, expect_dictionary_sha256=dictionary_sha256,
                    expect_encoder_sha256=encoder_sha256, expect_vocab_size=vocab_size)
    except Exception:
        for suffix in (".json", ".bin", ".mask", ".idx.npy", ".docs.parquet"):
            (out_dir / f"{shard_id}{suffix}").unlink(missing_ok=True)
        raise
    return manifest


# ---- the reader

class Shard:
    """A checked shard. `doc(i)` gives the ids and mask bits of document i; `labels(i)` the targets with -100 where the bit is 0."""

    def __init__(self, tokens: np.ndarray, mask_data: bytes, starts: np.ndarray, manifest: dict):
        self.tokens, self._mask, self.starts, self.manifest = tokens, mask_data, starts, manifest

    def __len__(self) -> int:
        return len(self.starts) - 1

    def doc(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.starts[i]), int(self.starts[i + 1])
        return np.asarray(self.tokens[a:b]), unpack_bits(self._mask, a, b)

    def labels(self, i: int) -> np.ndarray:
        """Per position, the label of that token (the token itself where the bit is 1, else -100). A trainer that predicts token t from
        t - 1 shifts these as it shifts the ids."""
        ids, bits = self.doc(i)
        return np.where(bits == 1, ids.astype(np.int64), IGNORE)


def open_shard(out_dir, shard_id: str, *, expect_tokenizer_sha256: str | None = None, expect_dictionary_sha256: str | None = None,
               expect_encoder_sha256: str | None = None, expect_vocab_size: int | None = None) -> Shard:
    """Open a shard and refuse it unless every check of the spec's section 4 holds: the manifest exists (written last), both headers,
    equal token counts, the mask is bound to this `.bin` by its sha256, the file hashes equal the manifest's, the index ends at the token
    count, ids are inside the vocabulary, and the pins of the consuming run (when given) equal the manifest's."""
    out_dir = Path(out_dir)
    mpath = out_dir / f"{shard_id}.json"
    if not mpath.is_file():
        raise ShardError(f"{shard_id}: no manifest (a shard without one is not a shard)")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ShardError(f"{shard_id}: the manifest is a {type(manifest).__name__}, not an object")
    for key in ("documents", "token_count", "trained_tokens"):         # the counts the reader, the trainer's shard identity and the plan's stage add up
        if not isinstance(manifest.get(key), int) or isinstance(manifest.get(key), bool) or manifest[key] < 0:
            raise ShardError(f"{shard_id}: manifest {key} is {manifest.get(key, 'missing')!r}, not a count")
    if not isinstance(manifest.get("left_out"), list):
        raise ShardError(f"{shard_id}: manifest left_out is {manifest.get('left_out', 'missing')!r}, not a list")
    for key, want in (("tokenizer_sha256", expect_tokenizer_sha256), ("dictionary_sha256", expect_dictionary_sha256),
                      ("encoder_sha256", expect_encoder_sha256), ("vocab_size", expect_vocab_size)):
        if want is not None and manifest.get(key) != want:
            raise ShardError(f"{shard_id}: manifest {key} is {manifest.get(key)!r}, this run expects {want!r}")
    for name, key in (("bin", "bin_sha256"), ("mask", "mask_sha256"), ("idx.npy", "idx_sha256"), ("docs.parquet", "docs_sha256")):
        path = out_dir / f"{shard_id}.{name}"
        if not path.is_file() or sha256_file(path) != manifest[key]:
            raise ShardError(f"{shard_id}.{name} is missing or does not match the manifest")
    _check_base_fields(shard_id, manifest, out_dir)
    bin_head = np.fromfile(out_dir / f"{shard_id}.bin", dtype="<i4", count=256)
    mask_raw = (out_dir / f"{shard_id}.mask").read_bytes()
    mask_head = np.frombuffer(mask_raw[:HEADER_BYTES], dtype="<i4")
    if bin_head[0] != BIN_MAGIC or bin_head[1] != BIN_VERSION:
        raise ShardError(f"{shard_id}.bin is not a version-{BIN_VERSION} shard")
    if mask_head.size != 256 or mask_head[0] != MASK_MAGIC or mask_head[1] != MASK_VERSION:
        raise ShardError(f"{shard_id}.mask is not a version-{MASK_VERSION} mask")
    count = int(bin_head[2])
    if int(mask_head[2]) != count or count != manifest["token_count"]:
        raise ShardError(f"{shard_id}: token counts differ (bin {count}, mask {int(mask_head[2])}, manifest {manifest['token_count']})")
    pin = header_pin(manifest.get("dictionary_sha256"), manifest["tokenizer_sha256"])
    if _header_sha(bin_head) != pin:
        which = "dictionary_sha256" if manifest.get("dictionary_sha256") else "tokenizer_sha256"
        old = " (it holds the tokenizer_sha256, which is how a dictionary shard was stamped before Team 1's dictionary shard contract)" \
            if manifest.get("dictionary_sha256") and _header_sha(bin_head) == manifest["tokenizer_sha256"] else ""
        raise ShardError(f"{shard_id}.bin header slots 3-10 do not hold the manifest's {which}{old}")
    if _header_sha(mask_head) != manifest["bin_payload_sha256"]:
        raise ShardError(f"{shard_id}.mask is bound to another .bin")
    if len(mask_raw) != HEADER_BYTES + (count + 7) // 8:
        raise ShardError(f"{shard_id}.mask has the wrong size")
    if (out_dir / f"{shard_id}.bin").stat().st_size != HEADER_BYTES + 4 * count:
        raise ShardError(f"{shard_id}.bin has the wrong size")
    tokens = np.memmap(out_dir / f"{shard_id}.bin", dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(count,))
    if sha256_bytes(np.asarray(tokens).tobytes()) != manifest["bin_payload_sha256"]:
        raise ShardError(f"{shard_id}.bin payload does not match the manifest")
    try:                                                    # a hash-consistent index that is empty, a scalar, two-dimensional or a pickle is a refusal, not an exception (Data A's re-review of #2381)
        starts = np.load(out_dir / f"{shard_id}.idx.npy", allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:
        raise ShardError(f"{shard_id}.idx.npy cannot be read as an index: {exc}") from None
    if starts.ndim != 1 or starts.size < 1 or starts.dtype != np.int64 or starts[0] != 0 or starts[-1] != count or (np.diff(starts) <= 0).any() or len(starts) != manifest["documents"] + 1:
        raise ShardError(f"{shard_id}.idx.npy does not describe {manifest['documents']} documents ending at {count}")
    if count and int(tokens.max()) >= manifest["vocab_size"]:
        raise ShardError(f"{shard_id}: an id is outside the vocabulary of {manifest['vocab_size']}")
    mask_data = mask_raw[HEADER_BYTES:]
    return Shard(tokens, mask_data, starts, manifest)


def list_shards(out_dir) -> list[str]:
    """The shard ids in a folder, sorted: one per manifest `<id>.json` that names a mask file. A `.json` that is not a post-training
    manifest raises, so a folder of Team 1's pretraining shards is refused here and not read as if it had masks."""
    ids = []
    for path in sorted(Path(out_dir).glob("*.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ShardError(f"{path.name} is not a JSON manifest") from exc
        if not isinstance(manifest, dict) or "mask_sha256" not in manifest:
            raise ShardError(f"{path.name} is not a post-training shard manifest (no mask_sha256)")
        ids.append(path.stem)
    return ids


def read_rows(out_dir, shard_ids: Sequence[str] | None = None, *, roles: Sequence[str] | None = None, **pins) -> Iterator[dict]:
    """The documents of the shards, in shard order and document order, as the rows the bench trainer collates:
    `{"id", "input_ids", "loss_mask"}` (the mask bits as 0/1 ints) plus `set`, `role`, `pair_id`, `n_trained`, `shard`, `content_sha256` and `effort`, read from `.docs.parquet`.
    Every shard is opened with `open_shard`, so each check of the spec's section 4 runs before the first row of that shard is given. `roles`
    keeps only the documents of those roles; the filter is applied before the `n_trained` check, so documents of other roles in the same shard are not
    checked against their mask bits. A document ends with its one EOS (mask 0); the first token's bit is 0. Needs pyarrow."""
    import pyarrow.parquet as pq
    out_dir = Path(out_dir)
    for shard_id in (list_shards(out_dir) if shard_ids is None else list(shard_ids)):
        shard = open_shard(out_dir, shard_id, **pins)
        table = pq.read_table(out_dir / f"{shard_id}.docs.parquet").to_pydict()
        if len(table["record_id"]) != len(shard):
            raise ShardError(f"{shard_id}: {len(table['record_id'])} rows in .docs.parquet but {len(shard)} documents in the index")
        for i in range(len(shard)):
            if roles is not None and table["role"][i] not in roles:
                continue
            ids, bits = shard.doc(i)
            if int(bits.sum()) != table["n_trained"][i]:
                raise ShardError(f"{shard_id}: document {table['record_id'][i]} has {int(bits.sum())} mask bits set, .docs.parquet says {table['n_trained'][i]}")
            yield {"id": table["record_id"][i], "input_ids": ids.tolist(), "loss_mask": bits.tolist(), "set": table["set_id"][i],
                   "role": table["role"][i], "pair_id": table["pair_id"][i], "n_trained": table["n_trained"][i], "shard": shard_id,
                   "content_sha256": table["content_sha256"][i], "effort": table["effort"][i]}


def check_shard(out_dir, shard_id: str, docs: Sequence[dict], **pins) -> dict:
    """The parity check of the spec (section 6.5): every document of the shard equals its source row (ids, with the one EOS the writer
    adds; mask bits, with bit 0 on the first token and on an appended EOS), in order, and no source row is missing except those the
    manifest lists as left out. Raises ShardError on the first difference. Returns counts."""
    shard = open_shard(out_dir, shard_id, **pins)
    m = shard.manifest
    if any(not isinstance(x.get("index"), int) for x in m["left_out"]):
        raise ShardError("a left-out entry has no source row index")
    out_rows = {x["index"] for x in m["left_out"]}          # by position: a duplicate id leaves out the later copy only, never the kept first one
    if len(out_rows) != len(m["left_out"]) or any(not 0 <= i < len(docs) for i in out_rows):
        raise ShardError("the left-out source row indices are repeated or outside the source rows")
    expected = [d for i, d in enumerate(docs) if i not in out_rows]
    if len(expected) != len(shard):
        raise ShardError(f"{len(expected)} source rows are not left out but the shard holds {len(shard)} documents")
    eos = m["eos_id"]
    import pyarrow.parquet as pq
    table = pq.read_table(Path(out_dir) / f"{shard_id}.docs.parquet")
    if table.column("record_id").to_pylist() != [d["id"] for d in expected]:
        raise ShardError("the documents are not the source rows in the same order")
    for i, d in enumerate(expected):
        ids, bits = shard.doc(i)
        want_ids = list(d["input_ids"]) + ([] if d["input_ids"][-1] == eos else [eos])
        want_mask = list(d["loss_mask"]) + ([] if d["input_ids"][-1] == eos else [0])
        want_mask[0] = 0
        if ids.tolist() != want_ids:
            raise ShardError(f"document {d['id']}: ids differ from the source row")
        if bits.tolist() != want_mask:
            raise ShardError(f"document {d['id']}: mask bits differ from the source row")
    if m["records_in"] != len(docs) or m["documents"] + len(m["left_out"]) != len(docs):
        raise ShardError("counts do not reconcile: records in != documents + left out")
    return {"documents": len(shard), "tokens": m["token_count"], "trained_tokens": m["trained_tokens"], "left_out": len(m["left_out"])}
