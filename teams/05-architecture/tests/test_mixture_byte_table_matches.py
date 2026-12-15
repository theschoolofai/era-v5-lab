"""The trainer refuses to start when Team 6's loader and the trainer read token ids through different byte tables.

Under --mixture-config two byte tables are in play. The trainer's (--byte-table, week2/artifacts.py) gives the model
its byte input for every id and the held-out bytes. The loader's (the stage config's byte_table, tied to its
dictionary_sha256; dataio/mixture/config.py read_byte_table) gives the byte count of every training target. On main
0863fad3 (the line numbers here are from it), the trainer compared only the pad id with the loader
(train_week2.py:614-617). #1867 checks that the trainer's table has the model's row count, which a table of the same
size from another dictionary also has. Nothing checked that the two tables were the same table, or gave the same bytes
for each id. If they differed, the shards' ids reached the model with another dictionary's bytes, and the training byte
counts and the held-out bytes came from different tables, with no error at all.

The test runs main's trainer as Team 5's pad-id test does (test_mixture_source.py, the stand-in loader and Data A's
leak summary), with a loader whose byte table has another sha256 and one id with another byte count, and the same pad
id, row count and shards. The trainer must refuse at start (exit 2, no batch read). The control loader has the trainer's
table (the same file sha256 and byte counts, EOS counted as no text as the loader does) and must train. Both runs and
the setup checks (the control trains; no existing start check refused the other run) are in setUpClass, so a broken
setup is reported as an error.

On main 0863fad3 the run started and trained on the loader's batches (#1926). Release's #1938 refuses a loader byte
table that is not the trainer's, and the test passes on main now.

  cd teams/05-architecture/tests && python -m pytest test_mixture_byte_table_matches.py -q
"""

import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_mixture_source import BOS, PAD, StandInLoader, leak_summary
from test_week2_model import TEAM, fixture
import train_week2
from week2 import mixture_source

OTHER_ID = 5                                    # the one id whose byte count differs in the other table
EXISTING_REFUSALS = ("pads rows with id", "needs --leak-check", "did not pass", "does not cover")
TABLE_FILE_SHA = "f" * 64                       # the trainer's --byte-table file sha256


def run(same_table):
    """Run main's trainer with a loader that has the trainer's byte table (same_table) or another one; return what
    escaped (None when the run finished), stderr and the number of batches the loader gave."""
    cfg, byte_rows, _ = fixture()
    cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
    cfg["run"]["pack"] = True
    lengths = np.ones(len(byte_rows), dtype=np.int16)
    identity = {"tokenizer_sha256": "t" * 64, "table_file_sha256": TABLE_FILE_SHA, "table_content_sha256": "c" * 64,
                "vocab_size": len(lengths), "pos_dim": byte_rows.shape[1], "bos_id": BOS, "pad_id": PAD}
    artifacts = SimpleNamespace(
        bytes=byte_rows, lengths=lengths, pos_dim=byte_rows.shape[1], bos_id=BOS, pad_id=PAD,
        encode=lambda text: [ord(c) - ord("a") + 2 for c in text], identity=lambda: dict(identity),
        normalize_input=False, tokenizer_sha=identity["tokenizer_sha256"], table_file_sha=TABLE_FILE_SHA,
        table_content_sha=identity["table_content_sha256"],
    )
    reads = []
    eos = len(lengths) - 1
    byte_len = lengths.astype(np.int64)
    byte_len[eos] = 0                           # the loader counts EOS as no text (#890)
    if not same_table:
        byte_len[OTHER_ID] = 2

    class Loader(StandInLoader):
        """The trainer's pad id, rows and shards; the trainer's byte table or another dictionary's."""
        bos, pad = BOS, PAD
        dictionary_sha256, encoder_sha256 = "d" * 64, "e" * 64
        byte_table = {"name": "byte_table.npz", "sha256": TABLE_FILE_SHA if same_table else "0" * 64}

        def __init__(self, rows, seq_len):
            super().__init__(rows, seq_len)
            self.eos, self.byte_len = eos, byte_len.copy()

        def header(self):
            return {"specials": {"bos_id": self.bos, "pad_id": self.pad, "eos_id": self.eos},
                    "byte_table": self.byte_table,
                    "pins": {"dictionary_sha256": self.dictionary_sha256, "encoder_sha256": self.encoder_sha256}}

        def next(self):
            reads.append(1)
            return super().next()

    with TemporaryDirectory() as temp:
        root = Path(temp)
        val = root / "val.jsonl"
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        leak = root / "leak_summary.json"
        leak.write_text(json.dumps(leak_summary(heldout=val.read_bytes(), dictionary=Loader.dictionary_sha256)), encoding="utf8")
        args = [
            "train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
            "--mixture-config", "mixture.yaml", "--heldout-data", str(val), "--eval-batch-tokens", "64",
            "--leak-check", str(leak), "--smoke", "--smoke-steps", "2", "--smoke-batch-size", "2",
            "--out", str(root / "out"),
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: Loader(2, 8)),
            patch.object(sys, "path", [str(TEAM.parent / "07-infrastructure"), *sys.path]),
            patch.dict(os.environ, {"INTERVAL_S": "600", "V5_RUNS_DIR": str(root / "exit-notes")}),
            patch("sys.stderr", new_callable=io.StringIO) as err,
        ):
            try:
                train_week2.main()
            except SystemExit as error:
                raised = error
            else:
                raised = None
    return raised, err.getvalue(), len(reads)


class MixtureByteTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.same = run(same_table=True)
        cls.other = run(same_table=False)
        raised, stderr, reads = cls.same
        if raised is not None or reads == 0:
            raise AssertionError(f"setup: the control run with the trainer's own table did not train "
                                 f"({raised!r}, {reads} batches): {stderr[-500:]}")
        refused_by = [words for words in EXISTING_REFUSALS if words in cls.other[1]]
        if refused_by:
            raise AssertionError(f"setup: an existing start check refused the run ({refused_by}): "
                                 f"{cls.other[1][-500:]}")

    def test_control_a_loader_with_the_trainers_table_trains(self):
        raised, _, reads = self.same
        self.assertIsNone(raised)
        self.assertGreater(reads, 0)

    def test_a_loader_byte_table_that_is_not_the_trainers_is_refused_at_start(self):
        raised, _, reads = self.other
        self.assertIsInstance(
            raised, SystemExit,
            f"the trainer started with a loader byte table that is not its own (another sha256, id {OTHER_ID} with "
            f"another byte count) and read {reads} batches",
        )
        self.assertEqual(raised.code, 2)
        self.assertEqual(reads, 0)


if __name__ == "__main__":
    unittest.main()
