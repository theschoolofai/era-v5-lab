#!/usr/bin/env python3
"""Sequence packing for SFT rows without a dense attention mask (G10-C, part 2).

`sft/bench/train.py --pack` already packs rows (`pack_bins`, `collate_packed`). Two limits show up at the mix's scale:

  * `pack_bins` looks through every open bin for every row, so its time grows with rows x bins. Measured on random
    lengths of 50 to 2,000 tokens into 32,768-token bins: 20,000 rows 0.2 s, 50,000 rows 1.1 s, 100,000 rows 4.6 s (the README has the script).
    The SFT mix has about 14.5 million rows.
  * `collate_packed` builds the attention mask as a dense (B, 1, T, T) boolean tensor. At T = 32,768 that tensor alone is
    1,024 MiB (measured: the process peaks at 3.4 GB for one sequence, of which about 0.25 GB is Python and torch), 256 MiB at 16,384.

This module has the same packing without the first limit, and a layout that needs no mask matrix for the second (see the note below the list):

    plan_packs(lengths, capacity)   first-fit decreasing, same bins as `pack_bins`, found with a segment tree (O(n log bins))
    layout(rows, capacity)          one pack as arrays: input_ids, loss_mask, doc_ids, pos_ids, cu_seqlens
    shifted_labels(lay)             next-token labels of a layout: a document's last token never predicts the next document
    pack_stats / padded_positions   fill of the packs, and the positions the unpacked length-sorted batches of `bench` need

A layout carries no mask matrix, but the 1,024 MiB at T = 32,768 only goes away if the attention reads `cu_seqlens` (a variable-length
kernel). Team 6's `models.gpt.document_mask` builds a dense (B, 1, T, T) mask again from `doc_ids` (`_document_allow`), so through that
path the memory is the same as with `collate_packed`; that path only gets the faster packing. `doc_ids` (1, 2, ... per document, 0 on padding) and `pos_ids` (0 at each document start)
are the format of Team 6's `models.gpt.document_mask` (perfkit/packing.py); `cu_seqlens` and `max_seqlen` are what a
variable-length attention kernel reads. Which of the three a trainer uses is that trainer's choice: the G5 model in
`capstone/sft_g5.py` takes no mask at all today (right padding only), so SFT packing there needs the attention change that Team 5's
`docs/packing_plan.md` describes. Nothing here changes a trainer.

    python pack_layout.py stats --lengths rows.jsonl [--capacity 32768] [--micro-tokens 32768]

`--lengths` is a .jsonl file whose rows (or .jsonl.gz) carry `n_tokens`, `tokens` or `input_ids`, or a text file with one integer per line.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

IGNORE = -100


def _check_lengths(lengths: Sequence[int], capacity: int) -> np.ndarray:
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    arr = np.asarray(lengths, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError("lengths must be a flat list")
    bad = np.flatnonzero(arr <= 0)
    if len(bad):
        raise ValueError(f"row {int(bad[0])} has {int(arr[bad[0]])} tokens; every row needs at least one")
    over = np.flatnonzero(arr > capacity)
    if len(over):
        raise ValueError(f"row {int(over[0])} has {int(arr[over[0]])} tokens, more than the pack capacity {capacity}")
    return arr


class _FirstFit:
    """Lowest-numbered bin with at least `need` free tokens, in O(log bins): a segment tree of the largest free space."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.leaves = 1
        self.tree = [0, 0]          # tree[1] is the root; leaf i is tree[leaves + i]
        self.opened = 0

    def _grow(self) -> None:
        old = self.tree[self.leaves:2 * self.leaves]
        self.leaves *= 2
        self.tree = [0] * (2 * self.leaves)
        self.tree[self.leaves:self.leaves + len(old)] = old
        for i in range(self.leaves - 1, 0, -1):
            self.tree[i] = max(self.tree[2 * i], self.tree[2 * i + 1])

    def _set(self, leaf: int, free: int) -> None:
        i = self.leaves + leaf
        self.tree[i] = free
        i //= 2
        while i:
            self.tree[i] = max(self.tree[2 * i], self.tree[2 * i + 1])
            i //= 2

    def place(self, need: int) -> int:
        if self.tree[1] < need:                       # no open bin has room: open the next one
            if self.opened == self.leaves:
                self._grow()
            self._set(self.opened, self.capacity)
            self.opened += 1
        i = 1
        while i < self.leaves:
            i = 2 * i if self.tree[2 * i] >= need else 2 * i + 1
        leaf = i - self.leaves
        self._set(leaf, self.tree[i] - need)
        return leaf


def plan_packs(lengths: Sequence[int], capacity: int) -> list[list[int]]:
    """Row indices per pack. First-fit decreasing: rows by length, longest first (equal lengths in input order), each into the
    lowest-numbered pack with room. The packs and the order inside them are those of `bench/train.py` `pack_bins`."""
    arr = _check_lengths(lengths, capacity)
    order = np.argsort(-arr, kind="stable")
    fit = _FirstFit(capacity)
    packs: list[list[int]] = []
    for idx in order.tolist():
        b = fit.place(int(arr[idx]))
        if b == len(packs):
            packs.append([])
        packs[b].append(idx)
    return packs


def layout(rows: Sequence[dict], capacity: int, pad_id: int = 0) -> dict:
    """One pack as arrays of length `capacity`. Each row needs `input_ids` and `loss_mask` (1 = the token is trained).

    input_ids   the rows end to end, `pad_id` after them
    loss_mask   the rows' own masks; 0 on the first token of every document (nothing in the pack precedes it) and on padding
    doc_ids     1, 2, ... per document in order, 0 on padding
    pos_ids     0 at the start of every document, counting up inside it; 0 on padding
    cu_seqlens  int32, [0, end of document 1, ..., end of the last document]. It stops at `tokens`: the arrays have length
                `capacity`, so a variable-length kernel reads `input_ids[:tokens]` (and the other arrays cut the same way); the
                padding after `tokens` is not a segment.
    """
    ids = np.full(capacity, pad_id, dtype=np.int64)
    mask = np.zeros(capacity, dtype=np.uint8)
    doc = np.zeros(capacity, dtype=np.int32)
    pos = np.zeros(capacity, dtype=np.int32)
    cu = [0]
    at = 0
    for k, row in enumerate(rows, 1):
        n = len(row["input_ids"])
        if n == 0:
            raise ValueError(f"document {k} is empty")
        if len(row["loss_mask"]) != n:
            raise ValueError(f"document {k}: loss_mask has {len(row['loss_mask'])} entries for {n} tokens")
        if at + n > capacity:
            raise ValueError(f"document {k} does not fit: {at} + {n} tokens in a pack of {capacity}")
        lm = np.asarray(row["loss_mask"], dtype=np.int64)
        if not np.isin(lm, (0, 1)).all():
            raise ValueError(f"document {k}: loss_mask holds a value other than 0 and 1")
        ids[at:at + n] = row["input_ids"]
        mask[at:at + n] = lm
        mask[at] = 0
        doc[at:at + n] = k
        pos[at:at + n] = np.arange(n, dtype=np.int32)
        at += n
        cu.append(at)
    return {
        "input_ids": ids, "loss_mask": mask, "doc_ids": doc, "pos_ids": pos,
        "cu_seqlens": np.asarray(cu, dtype=np.int32),
        "max_seqlen": int(np.diff(cu).max()) if len(cu) > 1 else 0,
        "tokens": at,
    }


def shifted_labels(lay: dict) -> np.ndarray:
    """labels[t] = input_ids[t + 1] when token t + 1 is trained and token t is in the same document, else IGNORE (length T - 1).
    The last token of a document therefore never gets the next document's first token as its label."""
    ids, mask, doc = lay["input_ids"], lay["loss_mask"], lay["doc_ids"]
    same = (doc[1:] == doc[:-1]) & (doc[1:] != 0)
    return np.where((mask[1:] == 1) & same, ids[1:], IGNORE).astype(np.int64)


def padded_positions(lengths: Sequence[int], micro_tokens: int) -> int:
    """Positions the unpacked batches of `bench/train.py` `plan_microbatches` compute: rows sorted by length, grouped while
    rows x longest <= micro_tokens, every group padded to its longest row."""
    positions, count, longest = 0, 0, 0
    for n in sorted(int(x) for x in lengths):
        if count and (count + 1) * n > micro_tokens:
            positions += count * longest
            count = 0
        count += 1
        longest = n
    return positions + count * longest


def pack_stats(lengths: Sequence[int], packs: list[list[int]], capacity: int, micro_tokens: int | None = None) -> dict:
    arr = np.asarray(lengths, dtype=np.int64)
    per_pack = np.array([int(arr[p].sum()) for p in packs], dtype=np.int64)
    tokens = int(arr.sum())
    positions = len(packs) * capacity
    out = {
        "rows": int(len(arr)), "tokens": tokens, "capacity": capacity, "packs": len(packs), "positions": positions,
        "fill": round(tokens / positions, 6) if positions else None,
        "rows_per_pack": {"min": min(map(len, packs)), "max": max(map(len, packs)), "mean": round(len(arr) / len(packs), 3)} if packs else None,
        "fullest_pack_tokens": int(per_pack.max()) if len(per_pack) else 0,
        "emptiest_pack_tokens": int(per_pack.min()) if len(per_pack) else 0,
    }
    if micro_tokens is not None:
        pad = padded_positions(lengths, micro_tokens)
        out["unpacked"] = {"micro_tokens": micro_tokens, "positions": pad, "fill": round(tokens / pad, 6) if pad else None,
                           "packed_positions_over_unpacked": round(positions / pad, 6) if pad else None}
    return out


def read_lengths(path: Path) -> list[int]:
    """.jsonl or .jsonl.gz rows with `n_tokens`, `tokens` (the pack-build row of `sft_v1_lengths.py`) or `input_ids`; else one integer per line."""
    out: list[int] = []
    gz = path.suffix == ".gz"
    jsonl = path.suffix == ".jsonl" or (gz and Path(path.stem).suffix == ".jsonl")
    with (gzip.open(path, "rt", encoding="utf-8") if gz else open(path, encoding="utf-8")) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if jsonl:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise SystemExit(f"{path}: a line is JSON but not a row object")
                if "n_tokens" in row:
                    out.append(int(row["n_tokens"]))
                elif "tokens" in row:
                    out.append(int(row["tokens"]))
                elif "input_ids" in row:
                    out.append(len(row["input_ids"]))
                else:
                    raise SystemExit(f"{path}: a row has none of n_tokens, tokens or input_ids")
            else:
                out.append(int(line))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stats", help="pack the lengths and print the fill")
    p.add_argument("--lengths", required=True, help=".jsonl or .jsonl.gz with n_tokens, tokens or input_ids per row, or a text file with one length per line")
    p.add_argument("--capacity", type=int, default=32768)
    p.add_argument("--micro-tokens", type=int, default=None, help="also count the positions of the unpacked, length-sorted batches at this budget")
    args = parser.parse_args(argv)
    lengths = read_lengths(Path(args.lengths))
    if not lengths:
        raise SystemExit("no rows")
    packs = plan_packs(lengths, args.capacity)
    print(json.dumps(pack_stats(lengths, packs, args.capacity, args.micro_tokens), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
