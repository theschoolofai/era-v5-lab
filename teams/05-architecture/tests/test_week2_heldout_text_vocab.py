"""#2047 part 1: the trainer refuses --heldout-data text above p1536's 131,072 ids.

train_week2.py encodes the held-out text with --tokenizer (Artifacts.encode, through DocumentWindows). Up to 131,072
ids that is the encoder of the training shards. Above them the ids are a dictionary's, and its training shards come
from Team 1's unit encoder, which tokenizer.json does not reproduce: Team 9 measured other ids on 112 of 113
documents (#1945), and the byte round trip still passed. So val/bpb would score a segmentation the model never trains
on, from step 0, with no error. Team 9's val_bpb.py refuses text encoding above p1536 for the same reason; the
trainer now refuses too, before any data is read. Reading the held-out set as shards is part 2 of #2047.

    python -m pytest teams/05-architecture/tests/test_week2_heldout_text_vocab.py -q
"""
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
import train_week2  # noqa: E402
from test_week2_model import fixture  # noqa: E402

P1536_IDS = 131_072


class HeldoutTextRefusalTests(unittest.TestCase):
    def test_up_to_p1536_the_text_can_be_scored(self):
        self.assertIsNone(train_week2.heldout_text_refusal(P1536_IDS))
        self.assertIsNone(train_week2.heldout_text_refusal(31))

    def test_above_p1536_the_text_is_refused_and_the_reason_named(self):
        for vocab in (P1536_IDS + 1, 1_287_967):
            reason = train_week2.heldout_text_refusal(vocab)
            self.assertIsNotNone(reason)
            self.assertIn(f"{vocab:,}", reason)
            self.assertIn("#2047", reason)


class TrainerRefusesHeldoutTextTests(unittest.TestCase):
    """The trainer itself, with only the config and Artifacts replaced (test_week2_dictionary_table_inputs' way)."""

    def run_trainer(self, root, vocab):
        cfg, _, _ = fixture()
        cfg["model"]["vocab_size"] = vocab
        cfg["model"]["head_mode"] = "kas_v2"   # a dictionary run names the KAS head (a dense head is refused there)
        cfg["model"]["ke_max_pos"] = 32                 # kas_v2 needs P = 32
        cfg["run"]["head_chunk"] = 64   # a dictionary run must set it (#2118)
        encoded = []
        artifacts = SimpleNamespace(
            bytes=np.zeros((vocab, 32), dtype=np.uint8), lengths=np.ones(vocab, dtype=np.int16),
            pos_dim=32, bos_id=0, pad_id=1, normalize_input=False,
            encode=lambda text: encoded.append(text) or [2] * len(text), identity=lambda: {},
        )
        train, heldout = root / "train.jsonl", root / "heldout.jsonl"
        train.write_text('{"text":"aaaa"}\n', encoding="utf8")
        heldout.write_text('{"text":"bbbb"}\n', encoding="utf8")
        argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                "--byte-table", str(root / "table.npz"), "--train-data", str(train), "--heldout-data", str(heldout),
                "--eval-batch-tokens", "64", "--smoke", "--smoke-steps", "1", "--no-checkpoint",
                "--out", str(root / "out")]
        with (
            patch.object(sys, "argv", argv),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch("sys.stderr", new_callable=io.StringIO) as err,
        ):
            try:
                train_week2.main()
                stopped = None
            except BaseException as e:   # main: a later error, after the held-out text was encoded
                stopped = e
        return stopped, err.getvalue(), encoded

    def test_a_dictionary_vocabulary_stops_the_run_before_any_text_is_encoded(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            stopped, err, encoded = self.run_trainer(root, 1_287_967)
            self.assertEqual(encoded, [])                       # refused before DocumentWindows read any text
            self.assertIsInstance(stopped, SystemExit)
            self.assertEqual(stopped.code, 2)
            self.assertIn("--heldout-data", err)
            self.assertIn("#2047", err)
            self.assertFalse((root / "out" / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
