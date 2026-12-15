"""The trainer refuses to start when Team 6's loader and the trainer read token ids through different byte tables.

Under --mixture-config two byte tables are in play. The trainer's (--byte-table, week2/artifacts.py) gives the model
its byte input for every id and the held-out bytes. The loader's (the stage config's byte_table, tied to its
dictionary_sha256; dataio/mixture/config.py read_byte_table) gives the byte count of every training target. The trainer
compares only the pad id with the loader (train_week2.py:614-617). #1867 checks that the trainer's table has the
model's row count, which a table of the same size from another dictionary also has. Nothing checks that the two
tables are the same table, or give the same bytes for each id. If they differ, the shards' ids reach the model with
another dictionary's bytes, and the training byte counts and the held-out bytes come from different tables, with no
error at all.

The test runs main's trainer as Team 5's pad-id test does (test_mixture_source.py, the stand-in loader and Data A's
leak summary), with a loader whose byte table has another sha256 and one id with another byte count, and the same pad
id, row count and shards. The trainer must refuse at start (exit 2, no batch read). The control loader has the trainer's
table (the same file sha256 and byte counts, EOS counted as no text as the loader does) and must train. Both runs and
the setup checks (the control trains; no existing start check refused the other run) are in setUpClass, so a broken
setup is reported as an error, not as the expected failure.

On main 0863fad3 the run started and trained on the loader's batches. With the fix (mixture_source.check_byte_table)
the trainer refuses at start. The tests after MixtureByteTableTests check check_byte_table itself: the name, the byte
counts, EOS, the row count, a loader that does not say, and the record in the manifest.

MixtureByteTableTests is adapted from Team 1's test_mixture_byte_table_matches.py (#1926, #1887), without its
expectedFailure mark.

  cd teams/05-architecture/tests && python -m pytest test_mixture_byte_table_guard.py -q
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

    def test_the_refusal_names_both_tables(self):
        _, stderr, _ = self.other
        self.assertIn("--mixture-config", stderr)
        self.assertIn(f"has sha256 {'0' * 64}", stderr)
        self.assertIn(f"--byte-table has {TABLE_FILE_SHA}", stderr)
        self.assertIn(f"the first is id {OTHER_ID} (2 bytes in the loader's, 1 in the trainer's)", stderr)


class CheckByteTableTests(unittest.TestCase):
    """mixture_source.check_byte_table and MixtureStream.byte_table, without the trainer."""

    LENGTHS = np.array([1, 1, 3, 2, 4, 1, 2], dtype=np.int16)      # the trainer's table; id 6 is EOS

    def table(self, sha="a" * 64, lengths=None, eos=6):
        byte_len = (self.LENGTHS if lengths is None else np.asarray(lengths)).astype(np.int64)
        if eos is not None:
            byte_len = byte_len.copy()
            byte_len[eos] = 0                   # as the loader does (#890)
        return {"name": "byte_table.npz", "sha256": sha, "eos_id": eos, "byte_len": byte_len}

    def test_the_same_table_passes(self):
        self.assertEqual(mixture_source.check_byte_table(self.table(), "a" * 64, self.LENGTHS), [])

    def test_eos_counted_as_no_text_is_not_a_difference(self):
        self.assertEqual(mixture_source.check_byte_table(self.table(eos=6), "a" * 64, self.LENGTHS), [])
        problems = mixture_source.check_byte_table(self.table(eos=None, lengths=[1, 1, 3, 2, 4, 1, 0]), "a" * 64,
                                                   self.LENGTHS)
        self.assertIn("the first is id 6", "; ".join(problems))

    def test_another_name_is_refused_even_with_the_same_byte_counts(self):
        problems = mixture_source.check_byte_table(self.table(sha="b" * 64), "a" * 64, self.LENGTHS)
        self.assertEqual(len(problems), 2)
        self.assertIn(f"has sha256 {'b' * 64}", problems[0])

    def test_another_byte_count_is_refused_even_with_the_same_name(self):
        lengths = self.LENGTHS.copy()
        lengths[2], lengths[4] = 2, 3
        problems = mixture_source.check_byte_table(self.table(lengths=lengths), "a" * 64, self.LENGTHS)
        self.assertIn("2 ids have another byte count", problems[0])
        self.assertIn("the first is id 2 (2 bytes in the loader's, 3 in the trainer's)", problems[0])

    def test_another_row_count_is_refused(self):
        problems = mixture_source.check_byte_table(self.table(lengths=[1, 1, 3, 2, 4, 1, 2, 5], eos=6), "a" * 64,
                                                   self.LENGTHS)
        self.assertIn("has 8 ids, the trainer's has 7", problems[0])

    def test_a_trainer_without_a_table_name_still_compares_the_byte_counts(self):
        self.assertEqual(mixture_source.check_byte_table(self.table(sha="b" * 64), None, self.LENGTHS), [])
        lengths = self.LENGTHS.copy()
        lengths[3] = 1
        self.assertTrue(mixture_source.check_byte_table(self.table(lengths=lengths), None, self.LENGTHS))

    def test_the_stream_reports_the_loaders_table(self):
        loader = SimpleNamespace(byte_table={"name": "t.npz", "sha256": "c" * 64}, byte_len=np.array([1, 2, 0]),
                                 eos=2, dictionary_sha256="d" * 64)
        got = mixture_source.MixtureStream(loader, 2, 8).byte_table()
        self.assertEqual({k: got[k] for k in ("name", "sha256", "dictionary_sha256", "eos_id")},
                         {"name": "t.npz", "sha256": "c" * 64, "dictionary_sha256": "d" * 64, "eos_id": 2})
        self.assertEqual(got["byte_len"].tolist(), [1, 2, 0])

    def test_a_loader_that_does_not_say_is_not_checked(self):
        self.assertIsNone(mixture_source.MixtureStream(StandInLoader(2, 8), 2, 8).byte_table())


if __name__ == "__main__":
    unittest.main()
