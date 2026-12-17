"""The trainer can load the final dictionary's byte table (#1510: a plain byte table folder with duplicate_rows.tsv).

Artifacts already reads a plain byte table when given expected_vocab, duplicate_rows and pos_dim
(tests/test_week2_artifacts_plain_table.py). train_week2.py built Artifacts with none of them: expected_vocab stayed
the 131,072 default and a folder byte table raised "needs duplicate_rows and pos_dim", so the dictionary
(1,287,967 rows) could not be loaded from the command line at all. The config's vocabulary value itself is a
separate change (the signed config_v1.yaml, TSAI's sign-off); this file tests only the trainer's inputs.

    python -m pytest teams/05-architecture/tests/test_week2_dictionary_table_inputs.py -q
"""
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer, models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
import check_week2  # noqa: E402
import train_week2  # noqa: E402
from week2.artifacts import plain_table_listing, sha256  # noqa: E402
from test_week2_artifacts_plain_table import PIECES, REPEATS, ROWS, write_duplicate_rows, write_plain_table  # noqa: E402
from test_week2_model import fixture  # noqa: E402


class DictionaryTableInputsTests(unittest.TestCase):
    def run_trainer(self, root, byte_table, extra=()):
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=0, pad_id=1, normalize_input=False,
            encode=lambda text: [ord(c) - ord("a") + 2 for c in text], identity=lambda: {},
        )
        calls = []

        def recording(*args, **kwargs):
            calls.append((args, kwargs))
            return artifacts

        train, heldout = root / "train.jsonl", root / "heldout.jsonl"
        train.write_text('{"text":"aaaa"}\n', encoding="utf8")
        heldout.write_text('{"text":"bbbb"}\n', encoding="utf8")
        argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                "--byte-table", str(byte_table), "--train-data", str(train), "--heldout-data", str(heldout),
                "--eval-batch-tokens", "64", "--smoke", "--smoke-steps", "1", "--no-checkpoint",
                "--out", str(root / "out"), *extra]
        with (
            patch.object(sys, "argv", argv),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", side_effect=recording),
        ):
            train_week2.main()
        return cfg, calls

    def test_a_plain_table_folder_passes_the_config_vocab_duplicate_rows_and_pos_dim(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "byte_table"
            folder.mkdir()
            tsv = root / "duplicate_rows.tsv"
            tsv.write_text("id\tfirst_id_with_same_bytes\n", encoding="ascii")
            cfg, calls = self.run_trainer(root, folder, ["--duplicate-rows", str(tsv)])
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args[1], folder)
        self.assertEqual(kwargs["expected_vocab"], cfg["model"]["vocab_size"])
        self.assertEqual(kwargs["duplicate_rows"], tsv)
        self.assertEqual(kwargs["pos_dim"], cfg["model"]["ke_max_pos"])

    def test_an_npz_table_passes_the_config_vocab_and_no_folder_inputs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, calls = self.run_trainer(root, root / "table.npz")
        args, kwargs = calls[0]
        self.assertEqual(kwargs["expected_vocab"], cfg["model"]["vocab_size"])
        self.assertIsNone(kwargs.get("duplicate_rows"))
        self.assertIsNone(kwargs.get("pos_dim"))

    def test_a_plain_table_folder_without_duplicate_rows_is_refused_before_loading(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "byte_table"
            folder.mkdir()
            with patch("sys.stderr", new_callable=io.StringIO) as err, self.assertRaises(SystemExit) as failure:
                self.run_trainer(root, folder)
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("--duplicate-rows", err.getvalue())


class DictionaryFilesReachTheLoaderTests(unittest.TestCase):
    """The trainer's dictionary inputs end to end, on real files, with nothing of the loader replaced: the same flags
    mainrun.sbatch forwards (#1866: --byte-table and --duplicate-rows, tested there) carry a tiny plain byte table
    folder (#1510's three files), its duplicate_rows.tsv and a tokenizer.json through train_week2.py to Artifacts,
    which reads them, and the run's manifest.json records the table it loaded (Team 5's ask on #1867).

    The table is test_week2_artifacts_plain_table's ten rows, two of them repeats (5 -> 0, 9 -> 1). The only patches
    are the config (a ten-id smoke model) and the tokenizer release pin, which has to name this stand-in file."""

    def write_dictionary(self, root):
        folder, tsv, tok = root / "byte_table", root / "duplicate_rows.tsv", root / "tokenizer.json"
        write_plain_table(folder, list(ROWS))
        write_duplicate_rows(tsv, REPEATS)
        tokenizer = Tokenizer(models.WordLevel(dict(PIECES), unk_token="c"))
        tokenizer.add_special_tokens(["<|begin_of_text|>", "<|pad|>"])
        tokenizer.save(str(tok))
        return folder, tsv, tok

    def run_trainer(self, root, vocab_size, pos_dim, folder, tsv, tok):
        cfg, _, _ = fixture()
        cfg["model"]["vocab_size"] = vocab_size
        cfg["model"]["ke_max_pos"] = pos_dim
        train, heldout, out = root / "train.jsonl", root / "heldout.jsonl", root / "out"
        # The stand-in tokenizer has no pre-tokenizer, so a document is one piece; the loader checks that the
        # table's bytes rebuild each text exactly.
        train.write_text('{"text":"ab"}\n{"text":"a"}\n{"text":"c"}\n{"text":"ab"}\n', encoding="utf8")
        heldout.write_text('{"text":"b"}\n', encoding="utf8")   # no document in common with train (the overlap check)
        argv = ["train_week2.py", "--config", "smoke.yaml", "--tokenizer", str(tok), "--byte-table", str(folder),
                "--duplicate-rows", str(tsv), "--train-data", str(train), "--heldout-data", str(heldout),
                "--eval-batch-tokens", "64", "--smoke", "--smoke-steps", "1", "--no-checkpoint", "--out", str(out)]
        with (
            patch.object(sys, "argv", argv),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.dict(train_week2.TOKENIZER_RELEASES, {"v0": sha256(tok)}),
        ):
            train_week2.main()
        return json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    def test_the_manifest_records_the_dictionary_table_the_trainer_loaded(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder, tsv, tok = self.write_dictionary(root)
            manifest = self.run_trainer(root, len(ROWS), 32, folder, tsv, tok)
            artifacts = manifest["artifacts"]
            self.assertEqual(artifacts["vocab_size"], len(ROWS))
            self.assertEqual(artifacts["pos_dim"], 32)
            self.assertEqual(artifacts["duplicate_rows_sha256"], sha256(tsv))
            self.assertEqual(artifacts["tokenizer_sha256"], sha256(tok))
            listing = plain_table_listing(folder, len(ROWS)).encode("ascii")
            self.assertEqual(artifacts["table_file_sha256"], hashlib.sha256(listing).hexdigest())
            self.assertEqual(artifacts["bos_id"], PIECES["<|begin_of_text|>"])
            self.assertEqual(artifacts["pad_id"], PIECES["<|pad|>"])

    def test_a_config_vocabulary_that_is_not_the_tables_row_count_stops_the_run_by_id_count(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder, tsv, tok = self.write_dictionary(root)
            with self.assertRaises(ValueError) as refused:
                self.run_trainer(root, len(ROWS) + 1, 32, folder, tsv, tok)
            self.assertIn("table shape", str(refused.exception))   # Artifacts refuses the row count before any step
            self.assertFalse((root / "out" / "manifest.json").exists())

    def check_config(self, root, vocab_size, *table):
        """check_week2.py, the check before a run, on the same files: its exit code and what it printed."""
        cfg, _, _ = fixture()
        cfg["model"].update(vocab_size=vocab_size, ke_max_pos=32)
        argv = ["check_week2.py", "smoke.yaml", "--tokenizer", str(root / "tokenizer.json"), *map(str, table)]
        with (
            patch.object(sys, "argv", argv),
            patch.object(check_week2, "load_runtime", return_value=cfg),
            patch.dict(check_week2.TOKENIZER_RELEASES, {"v0": sha256(root / "tokenizer.json")}),
            patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            return check_week2.main(), out.getvalue()

    def test_check_week2_reads_the_table_the_trainer_reads(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder, tsv, _ = self.write_dictionary(root)
            code, out = self.check_config(root, len(ROWS), "--byte-table", folder, "--duplicate-rows", tsv)
            self.assertEqual(code, 0, out)
            self.assertIn(f'"duplicate_rows_sha256": "{sha256(tsv)}"', out)
            code, out = self.check_config(root, len(ROWS) + 1, "--byte-table", folder, "--duplicate-rows", tsv)
            self.assertEqual(code, 1)
            self.assertIn("table shape", out)
            code, out = self.check_config(root, len(ROWS), "--byte-table", folder)
            self.assertEqual(code, 1)
            self.assertIn("duplicate_rows", out)

    def test_check_week2_still_reads_a_npz_table(self):
        with TemporaryDirectory() as temp, patch.object(check_week2, "Artifacts", side_effect=ValueError("stop")) as loader:
            root = Path(temp)
            self.write_dictionary(root)
            self.assertEqual(self.check_config(root, 10, "--byte-table", root / "raw.npz")[0], 1)
        kwargs = loader.call_args.kwargs
        self.assertEqual((kwargs["expected_vocab"], kwargs["duplicate_rows"], kwargs["pos_dim"]), (10, None, None))


if __name__ == "__main__":
    unittest.main()
