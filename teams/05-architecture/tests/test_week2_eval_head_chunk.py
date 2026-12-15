"""Held-out evaluation scores the head over run.head_chunk positions at a time, not a fixed 512.

week2/evaluation.py split the hidden states into EVAL_HEAD_TOKENS = 512 positions per head call whatever the
vocabulary. Training is bounded by run.head_chunk (train_week2.py head_chunk_size: the positions whose scores fit
run.head_chunk_budget_mb), which shrinks as the vocabulary grows; evaluation was not. At the final dictionary's
1,287,967 ids one [512, V] fp32 tensor is 2.6 GB and the KAS head holds several at once, so every held-out pass,
step 0 included, needs about 10 GB the budget never counted. evaluate() now takes head_chunk and the trainer passes
its own; other callers keep 512.

    python -m pytest teams/05-architecture/tests/test_week2_eval_head_chunk.py -q
"""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
import train_week2  # noqa: E402
from week2.data import DocumentWindows  # noqa: E402
from week2.evaluation import EVAL_HEAD_TOKENS, evaluate  # noqa: E402
from test_week2_model import fixture  # noqa: E402


class ByteFixture:
    bos_id = 256
    pad_id = 257
    lengths = [1] * 256 + [0, 0]

    def encode(self, text):
        return list(text.encode("utf8"))


class RecordingHeadModel(torch.nn.Module):
    """hidden() gives one feature per position; head() records how many positions it scores per call."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def hidden(self, x, valid):
        return torch.zeros(*x.shape, 4)

    def head(self, h):
        self.calls.append(h.shape[0])
        return torch.zeros(h.shape[0], 258)

    def forward(self, x, valid):
        return torch.zeros(*x.shape, 258)


class EvalHeadChunkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        path = Path(self.tmp.name) / "heldout.jsonl"
        texts = ["Hello world, a longer line of text!", "नमस्ते दुनिया", "ଓଡ଼ିଆ ଭାଷା", "abcdefghij"]
        path.write_text("\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in texts) + "\n", encoding="utf8")
        self.ds = DocumentWindows(path, ByteFixture(), 16)

    def tearDown(self):
        self.tmp.cleanup()

    def test_head_chunk_bounds_the_positions_per_head_call(self):
        model = RecordingHeadModel()
        evaluate(model, self.ds, 1, torch.device("cpu"), nullcontext, max_batch_tokens=64, head_chunk=5)
        self.assertTrue(model.calls)
        self.assertLessEqual(max(model.calls), 5)
        self.assertEqual(sum(model.calls), sum(1 for row in self.ds.windows for _ in row[1]))

    def test_without_head_chunk_the_module_default_holds(self):
        model = RecordingHeadModel()
        evaluate(model, self.ds, 1, torch.device("cpu"), nullcontext, max_batch_tokens=64)
        self.assertLessEqual(max(model.calls), EVAL_HEAD_TOKENS)
        self.assertEqual(EVAL_HEAD_TOKENS, 512)

    def test_the_result_does_not_depend_on_the_chunk(self):
        a = evaluate(RecordingHeadModel(), self.ds, 1, torch.device("cpu"), nullcontext, max_batch_tokens=64, head_chunk=3)
        b = evaluate(RecordingHeadModel(), self.ds, 1, torch.device("cpu"), nullcontext, max_batch_tokens=64, head_chunk=64)
        self.assertEqual(a["val/bpb"], b["val/bpb"])


class TrainerPassesItsHeadChunkTests(unittest.TestCase):
    def smoke(self, head_chunk):
        """One smoke step of train_week2.main; returns the head_chunk values evaluate was called with."""
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        if head_chunk is None:
            cfg["run"].pop("head_chunk", None)   # the default path: no config on main sets run.head_chunk
        else:
            cfg["run"]["head_chunk"] = head_chunk
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=0, pad_id=1, normalize_input=False,
            encode=lambda text: [ord(c) - ord("a") + 2 for c in text], identity=lambda: {},
        )
        seen = []
        real = train_week2._evaluate_orig

        def recording(*args, **kwargs):
            seen.append(kwargs.get("head_chunk"))
            return real(*args, **kwargs)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            train, heldout = root / "train.jsonl", root / "heldout.jsonl"
            train.write_text('{"text":"aaaa"}\n{"text":"abab"}\n', encoding="utf8")
            heldout.write_text('{"text":"bbbb"}\n', encoding="utf8")
            argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                    "--byte-table", str(root / "table.npz"), "--train-data", str(train), "--heldout-data", str(heldout),
                    "--eval-batch-tokens", "64", "--smoke", "--smoke-steps", "1", "--no-checkpoint",
                    "--out", str(root / "out")]
            with (
                patch.object(sys, "argv", argv),
                patch.object(train_week2, "load_runtime", return_value=cfg),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(train_week2, "_evaluate_orig", recording),
            ):
                train_week2.main()
        self.assertTrue(seen, "evaluate was not called")
        return seen

    def test_the_trainer_evaluates_with_run_head_chunk(self):
        self.assertEqual(set(self.smoke(7)), {7})

    def test_without_run_head_chunk_the_trainer_keeps_the_module_default(self):
        """head_chunk_size gives 0 when run.head_chunk is unset (no chunking in training); evaluate must then get
        None, not 0, which it refuses (Team 5's review of #2045)."""
        self.assertEqual(set(self.smoke(None)), {None})


if __name__ == "__main__":
    unittest.main()
