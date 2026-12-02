"""A merged-unit list (SuperBPE stage 2) built on top of a frozen base tokenizer.

Team 3's #924 appends new units to p1536: ids below the base vocabulary keep their p1536 meaning, and every new
unit is a merge of earlier pieces, so it has a fixed spelling in base ids. This module reads such a tokenizer.json,
checks that the base ids are unchanged, gives each unit its raw bytes and its base-id spelling, and writes the
Team 4 format-v2 raw byte table that Team 5's harness (``week2.artifacts.Artifacts``) checks.

Nothing here learns or decides anything: it reads two tokenizer files and writes one table.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HARNESS = Path(__file__).resolve().parents[3] / "05-architecture" / "harness"
SRC = Path(__file__).resolve().parents[1]
for _p in (HARNESS, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from week2.raw_vocab import raw_token_bytes  # noqa: E402

from units.stage2 import is_stage2, stage2_rows  # noqa: E402

POS_DIM = 32


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def table_content_sha256(rows, lengths, pos_dim=POS_DIM):
    """Same rule as Team 5's Artifacts and Team 4's ke2.tables (format v2, kind raw)."""
    h = hashlib.sha256(f"ke2-table-v2|raw|{pos_dim}|".encode())
    h.update(np.ascontiguousarray(rows).tobytes())
    h.update(np.ascontiguousarray(lengths).tobytes())
    return h.hexdigest()


def _vocab_size(spec):
    ids = [i for i in spec["model"]["vocab"].values()] + [t["id"] for t in spec.get("added_tokens", [])]
    return max(ids) + 1


def _merge_pairs(spec):
    out = []
    for merge in spec["model"].get("merges", []):
        a, b = merge.split(" ", 1) if isinstance(merge, str) else merge
        out.append((a, b))
    return out


def holdout_mask(vocab_size, base_size, frac, seed):
    """New units held out of training on purpose: a fixed random share, so the unseen share is known by design.

    Held-out units are written as their base spelling in the training text (never as themselves), so the model
    never sees them; held-out text keeps them. frac = 0 holds out nothing.
    """
    if not 0 <= frac < 1:
        raise ValueError("holdout frac must be in [0, 1)")
    mask = np.zeros(vocab_size, dtype=bool)
    if frac:
        draw = np.random.default_rng(seed).random(vocab_size - base_size)
        mask[base_size:] = draw < frac
    return mask


class UnitVocab:
    """Base-id spellings, raw bytes and new-unit mask for a unit list built on a base tokenizer."""

    def __init__(self, unit_path, base_path, pos_dim=POS_DIM):
        self.unit_path, self.base_path = Path(unit_path), Path(base_path)
        self.unit_sha, self.base_sha = sha256_file(unit_path), sha256_file(base_path)
        unit = json.loads(self.unit_path.read_text(encoding="utf8"))
        base = json.loads(self.base_path.read_text(encoding="utf8"))
        self.stage2 = is_stage2(unit)
        if self.stage2:
            # Team 3's two-stage list (#924): the stage-2 alphabet is the base ids themselves.
            self.rows, self.spelling, self.base_size = stage2_rows(unit, base, pos_dim)
            self.vocab_size = len(self.rows)
            self.special_ids = sorted(t["id"] for t in base.get("added_tokens", []) if t.get("special"))
            self.is_new = np.zeros(self.vocab_size, dtype=bool)
            self.is_new[self.base_size:] = True
            return
        self.vocab_size = _vocab_size(unit)
        self.base_size = _vocab_size(base)
        if self.vocab_size < self.base_size:
            raise ValueError("The unit list is smaller than its base tokenizer")
        # Base ids must keep their exact bytes: everything built on the base (KE2 tables, counts) stays valid.
        base_rows = raw_token_bytes(base, self.base_size, max_bytes=pos_dim)
        self.rows = raw_token_bytes(unit, self.vocab_size, max_bytes=pos_dim)
        for i, raw in enumerate(base_rows):
            if self.rows[i] != raw:
                raise ValueError(f"Unit list changes base id {i}; new units must be appended after the base")
        added = {t["id"] for t in unit.get("added_tokens", [])}
        self.special_ids = sorted(t["id"] for t in unit.get("added_tokens", []) if t.get("special"))
        pieces = {tid: piece for piece, tid in unit["model"]["vocab"].items()}
        # The merge that produced each piece (first merge wins, as in BPE rank order).
        made_by = {}
        for a, b in _merge_pairs(unit):
            made_by.setdefault(a + b, (a, b))
        ids_by_piece = {piece: tid for tid, piece in pieces.items()}
        self.spelling = {}
        for tid in range(self.base_size, self.vocab_size):
            if tid in added:
                raise ValueError(f"New id {tid} is an added token; only merged units are supported")
            self.spelling[tid] = tuple(self._spell(pieces[tid], made_by, ids_by_piece))
            if b"".join(self.rows[i] for i in self.spelling[tid]) != self.rows[tid]:
                raise ValueError(f"Spelling of unit {tid} does not give back its bytes")
        self.is_new = np.zeros(self.vocab_size, dtype=bool)
        self.is_new[self.base_size:] = True

    def _spell(self, piece, made_by, ids_by_piece):
        stack, out = [piece], []
        while stack:
            p = stack.pop()
            tid = ids_by_piece.get(p)
            if tid is not None and tid < self.base_size:
                out.append(tid)
                continue
            if p not in made_by:
                raise ValueError(f"Unit piece {p!r} has no merge and is not a base piece")
            a, b = made_by[p]
            stack.extend((b, a))
        return out

    def table(self, pos_dim=POS_DIM):
        rows = np.zeros((self.vocab_size, pos_dim), dtype=np.uint8)
        lengths = np.zeros(self.vocab_size, dtype=np.int16)
        for i, raw in enumerate(self.rows):
            rows[i, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            lengths[i] = len(raw)
        return rows, lengths

    def write_table(self, out_path, pos_dim=POS_DIM):
        rows, lengths = self.table(pos_dim)
        content = table_content_sha256(rows, lengths, pos_dim)
        np.savez_compressed(
            out_path,
            bytes=rows,
            lengths=lengths,
            pos_dim=pos_dim,
            kind="raw",
            format_version=2,
            tokenizer_sha256=self.unit_sha,
            table_sha256=content,
            n_truncated=0,
            n_empty_rows=0,
        )
        return content

    def identity(self):
        return {
            "unit_tokenizer_sha256": self.unit_sha,
            "base_tokenizer_sha256": self.base_sha,
            "vocab_size": self.vocab_size,
            "base_size": self.base_size,
            "new_units": int(self.is_new.sum()),
            "format": "two-stage (Team 3 #924)" if self.stage2 else "single byte-level tokenizer",
        }


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Check a unit list against its base tokenizer and write its raw table.")
    p.add_argument("--units", type=Path, required=True, help="unit list tokenizer.json (e.g. Team 3 #924, 262k)")
    p.add_argument("--base", type=Path, required=True, help="frozen base tokenizer.json (p1536)")
    p.add_argument("--out", type=Path, required=True, help="output raw table .npz")
    a = p.parse_args(argv)
    v = UnitVocab(a.units, a.base)
    content = v.write_table(a.out)
    print(json.dumps({**v.identity(), "table": str(a.out), "table_content_sha256": content}, indent=2))


if __name__ == "__main__":
    main()
