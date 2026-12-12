"""sft_rows.Retok (the legacy tokenizer + KE2 table route) on its batched call. sft_slice_v1.build calls rt.rows(batch) since #1702, and
Retok.__init__ stored the byte table as self.rows, which shadowed the method: every legacy slice stopped with "'numpy.ndarray' object is not
callable". The table is now self.table. A tiny character tokenizer and its byte table, CPU only.

    python -m pytest capstone/test_sft_rows_legacy_batch.py -q -p no:cacheprovider
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tokenizers")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft_rows  # noqa: E402

CHARS = list("ab \n<|>_imstrenduxy")


def tiny(tmp_path: Path) -> sft_rows.Retok:
    from tokenizers import Tokenizer, models
    tok = Tokenizer(models.BPE({c: i for i, c in enumerate(CHARS)}, []))
    tok.save(str(tmp_path / "tok.json"))
    raw = [c.encode() for c in CHARS]
    table = np.zeros((len(raw), 4), dtype=np.uint8)
    for i, b in enumerate(raw):
        table[i, : len(b)] = np.frombuffer(b, dtype=np.uint8)
    np.savez(tmp_path / "table.npz", bytes=table, lengths=np.array([len(b) for b in raw], dtype=np.int64))
    return sft_rows.Retok(tmp_path / "tok.json", tmp_path / "table.npz")


def test_the_batched_call_is_a_method_and_equals_one_call_per_row(tmp_path):
    rt = tiny(tmp_path)
    rows = [{"id": "r1", "text": "ab ab", "train_spans": [[3, 5]]}, {"id": "r2", "text": "ba", "train_spans": [[0, 2]]},
            {"id": "r3", "text": "aa", "train_spans": [[0, 0]]}]
    got = rt.rows(rows)
    assert got == [rt.row(r) for r in rows]
    assert got[0][1] == "ok" and got[0][0]["loss_mask"] == [0, 0, 0, 1, 1] and got[2] == (None, "empty_mask")
    assert isinstance(rt.table, np.ndarray) and callable(rt.rows)


def test_a_row_whose_ids_do_not_spell_its_text_is_refused(tmp_path):
    rt = tiny(tmp_path)
    rt.table[0, 0] = ord("z")   # the table row of "a" no longer holds its bytes
    assert rt.rows([{"id": "r", "text": "ab", "train_spans": [[0, 2]]}]) == [(None, "no_exact_roundtrip")]
