"""Team 3's two-stage unit lists (#924): p1536 first, then a character BPE over p1536 ids.

The stage-2 tokenizer.json is not a byte-level tokenizer. Its alphabet is the p1536 ids written as
``chr(0x10000 + id)``, so id i < 131,072 keeps its p1536 meaning and every new unit is a string of p1536 ids.
Encoding follows ``Two.encode`` in Team 3's ``harness/task00_units.py`` (#924) exactly:

1. apply p1536's normalizer;
2. split with the stage-2 rule (``STAGE2`` below, the "marks" rule of #887, behaviour "isolated");
3. encode each piece with p1536 (no special tokens added);
4. write the ids as characters and encode each piece with the stage-2 BPE.

``Stage2Artifacts`` gives Team 5's trainer what it reads from ``week2.artifacts.Artifacts`` (encode, bytes, lengths,
pos_dim, bos_id, pad_id, tokenizer, normalize_input, identity), with the same checks: tokenizer hashes, a format-v2
raw table whose content hash and every row match the two tokenizers, and an exact byte check on every encode.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parents[3] / "05-architecture" / "harness"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))
from week2.raw_vocab import raw_token_bytes  # noqa: E402

BASE_CP = 0x10000
# Team 3 #924, harness/task00_units.py: STAGE2 ("marks" rule from #887).
STAGE2 = r"\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]{2,}[\r\n/]*| +(?!\S)"


def is_stage2(spec):
    vocab = spec.get("model", {}).get("vocab", {})
    return spec.get("pre_tokenizer") is None and vocab.get(chr(BASE_CP)) == 0


def stage2_rows(spec, base_spec, pos_dim=32):
    """Raw bytes and base-id spelling of every id of a stage-2 list."""
    vocab = spec["model"]["vocab"]
    base_ids = [t["id"] for t in base_spec.get("added_tokens", [])] + list(base_spec["model"]["vocab"].values())
    base_size = max(base_ids) + 1
    base_rows = raw_token_bytes(base_spec, base_size, max_bytes=pos_dim)
    size = len(vocab)
    if sorted(vocab.values()) != list(range(size)):
        raise ValueError("Stage-2 vocabulary ids are not 0..N-1")
    rows, spelling = [None] * size, {}
    for piece, tid in vocab.items():
        ids = [ord(c) - BASE_CP for c in piece]
        if any(not 0 <= i < base_size for i in ids):
            raise ValueError(f"Stage-2 id {tid} uses a character outside the base ids")
        if tid < base_size:
            if ids != [tid]:
                raise ValueError(f"Stage-2 list changes base id {tid}")
        else:
            if len(ids) < 2:
                raise ValueError(f"New unit {tid} is a single base id")
            spelling[tid] = tuple(ids)
        raw = b"".join(base_rows[i] for i in ids)
        if len(raw) > pos_dim:
            raise ValueError(f"Unit {tid} has {len(raw)} bytes, over the {pos_dim}-byte cap")
        rows[tid] = raw
    return tuple(rows), spelling, base_size


class Stage2Encoder:
    def __init__(self, base_path, stage2_path):
        from tokenizers import Regex, Tokenizer, pre_tokenizers

        self.base = Tokenizer.from_file(str(base_path))
        self.base.no_padding()
        self.base.no_truncation()
        self.stage2 = Tokenizer.from_file(str(stage2_path))
        self.split = pre_tokenizers.Split(Regex(STAGE2), behavior="isolated")

    def normalize(self, text):
        return self.base.normalizer.normalize_str(text) if self.base.normalizer else text

    def encode(self, text):
        pieces = [p for p, _ in self.split.pre_tokenize_str(self.normalize(text))]
        if not pieces:
            return []
        first = self.base.encode_batch(pieces, add_special_tokens=False)
        mapped = ["".join(chr(BASE_CP + i) for i in e.ids) for e in first]
        out = []
        for e in self.stage2.encode_batch(mapped, add_special_tokens=False):
            out.extend(e.ids)
        return out


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Stage2Artifacts:
    """Drop-in for Team 5's Artifacts on a stage-2 list (the trainer reads only the attributes set here)."""

    def __init__(self, stage2_path, base_path, table_path, expected_sha=None, rare_spelling=None):
        self.tokenizer_sha = _sha(stage2_path)
        if expected_sha is not None and self.tokenizer_sha != expected_sha:
            raise ValueError("Tokenizer identity mismatch: the file is not the selected unit list")
        self.base_sha = _sha(base_path)
        spec = json.loads(Path(stage2_path).read_text(encoding="utf8"))
        base_spec = json.loads(Path(base_path).read_text(encoding="utf8"))
        if not is_stage2(spec):
            raise ValueError("Not a stage-2 unit list (pre_tokenizer set, or id 0 is not chr(0x10000))")
        expected_rows, self.spelling, self.base_size = stage2_rows(spec, base_spec)
        with np.load(table_path, allow_pickle=False) as z:
            if int(z["format_version"]) != 2 or str(z["kind"]) != "raw":
                raise ValueError("Expected Team 4 format-v2 RAW table")
            if str(z["tokenizer_sha256"]) != self.tokenizer_sha:
                raise ValueError("Table belongs to a different unit list")
            if int(z["n_truncated"]) != 0:
                raise ValueError("Truncated table cannot give exact heldout bytes")
            self.bytes, self.lengths = z["bytes"].copy(), z["lengths"].copy()
            self.pos_dim, recorded = int(z["pos_dim"]), str(z["table_sha256"])
        if self.bytes.dtype != np.uint8 or self.lengths.dtype != np.int16:
            raise ValueError("Invalid table dtype")
        if self.lengths.shape != (len(expected_rows),) or self.bytes.shape != (len(expected_rows), self.pos_dim):
            raise ValueError("Invalid table shape")
        h = hashlib.sha256(f"ke2-table-v2|raw|{self.pos_dim}|".encode())
        h.update(np.ascontiguousarray(self.bytes).tobytes())
        h.update(np.ascontiguousarray(self.lengths).tobytes())
        if h.hexdigest() != recorded:
            raise ValueError("Table content hash mismatch")
        for i, raw in enumerate(expected_rows):
            if self.bytes[i, : int(self.lengths[i])].tobytes() != raw:
                raise ValueError(f"Raw table/unit list row mismatch at ID {i}")
        self.table_content_sha, self.table_file_sha = recorded, _sha(table_path)
        self.encoder = Stage2Encoder(base_path, stage2_path)
        self.tokenizer = self.encoder.base
        self.normalize_input = self.tokenizer.normalizer is not None
        self.bos_id = self.tokenizer.token_to_id("<|begin_of_text|>")
        self.pad_id = self.tokenizer.token_to_id("<|pad|>")
        if self.bos_id is None or self.pad_id is None:
            raise ValueError("Missing actual BOS/PAD IDs")
        self.rare_spelling = rare_spelling or {}

    def encode(self, text):
        if not isinstance(text, str):
            raise ValueError("Expected a text string")
        ids = self.encoder.encode(text)
        if self.rare_spelling:
            ids = [j for i in ids for j in self.rare_spelling.get(i, (i,))]
        raw = b"".join(self.bytes[i, : int(self.lengths[i])].tobytes() for i in ids)
        if raw != self.encoder.normalize(text).encode("utf8"):
            raise ValueError("Unit list/table does not reconstruct the expected UTF-8 input")
        return ids

    def identity(self):
        return dict(
            tokenizer_sha256=self.tokenizer_sha,
            base_tokenizer_sha256=self.base_sha,
            encoder="two-stage (Team 3 #924): p1536, STAGE2 split, character BPE over p1536 ids",
            table_file_sha256=self.table_file_sha,
            table_content_sha256=self.table_content_sha,
            vocab_size=len(self.lengths),
            pos_dim=self.pos_dim,
            bos_id=self.bos_id,
            pad_id=self.pad_id,
        )
