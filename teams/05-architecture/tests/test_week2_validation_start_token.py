"""Held-out validation starts each document with the same token the production loader does.

Team 6's loader (configs/mixture/stage1_placeholder.yaml) starts every document with EOS 130822 (TSAI's 3 Dec rule);
the trainer's Artifacts.bos_id is `<|begin_of_text|>` 130725, an id that is never a loader input. With --mixture-config
the held-out DocumentWindows must use the loader's start token, or every first-window prediction of the validation
loss is conditioned on an embedding row the model never trains.

    python -m pytest teams/05-architecture/tests/test_week2_validation_start_token.py -q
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
import train_week2  # noqa: E402
from week2 import mixture_source  # noqa: E402
from week2.data import DocumentWindows  # noqa: E402
from test_mixture_source import BOS, PAD, StandInLoader, leak_summary  # noqa: E402
from test_week2_model import fixture  # noqa: E402


class ByteArtifacts:
    """Letters a.. are ids 2.., one byte each; 0 is BOS and 1 is PAD."""
    bos_id, pad_id, eos_id, normalize_input = BOS, PAD, 9, False
    lengths = np.ones(64, dtype=np.int16)

    def encode(self, text):
        return [ord(c) - ord("a") + 2 for c in text]

    def identity(self):
        return {}


class AdapterTests(unittest.TestCase):
    def test_the_adapter_reports_the_loaders_start_token(self):
        class WithBos(StandInLoader):
            bos = 9
        self.assertEqual(mixture_source.MixtureStream(WithBos(1, 8), 1, 8).bos_id(), 9)
        self.assertIsNone(mixture_source.MixtureStream(StandInLoader(1, 8), 1, 8).bos_id())


class WindowTests(unittest.TestCase):
    def test_start_id_is_the_first_input_of_every_document(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "heldout.jsonl"
            path.write_text('{"text":"abcd"}\n{"text":"ef"}\n', encoding="utf8")
            default = DocumentWindows(path, ByteArtifacts(), 3)
            loader_rule = DocumentWindows(path, ByteArtifacts(), 3, start_id=9)
        self.assertEqual([w[0][0] for w in default.windows if w[1][0] in (2, 6)], [BOS, BOS])
        self.assertEqual([w[0][0] for w in loader_rule.windows if w[1][0] in (2, 6)], [9, 9])
        # Only the first input changes: targets, lengths and later inputs are the same.
        self.assertEqual([(w[1], w[2]) for w in default.windows], [(w[1], w[2]) for w in loader_rule.windows])
        self.assertEqual([w[0][1:] for w in default.windows], [w[0][1:] for w in loader_rule.windows])

    def test_start_id_refuses_the_window_cache(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"G5_DOCUMENT_CACHE_DIR": temp}):
            path = Path(temp) / "heldout.jsonl"
            path.write_text('{"text":"abcd"}\n', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "G5_DOCUMENT_CACHE_DIR"):
                DocumentWindows(path, ByteArtifacts(), 3, start_id=9)


class TrainerTests(unittest.TestCase):
    def test_mixture_runs_validate_with_the_loaders_start_token(self):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        cfg["run"]["pack"] = True
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=BOS, pad_id=PAD, encode=lambda text: [ord(c) - ord("a") + 2 for c in text],
            identity=lambda: {}, normalize_input=False,
        )

        class EosStart(StandInLoader):
            bos = 9                                  # the loader starts documents with another id than Artifacts.bos_id

        seen = []
        original = train_week2.DocumentWindows

        def recording(*args, **kwargs):
            seen.append(kwargs.get("start_id"))
            return original(*args, **kwargs)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            val = root / "val.jsonl"
            val.write_text('{"text":"bbbb"}\n', encoding="utf8")
            leak = root / "leak_summary.json"
            leak.write_text(json.dumps(leak_summary(heldout=val.read_bytes())), encoding="utf8")
            argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                    "--byte-table", "fixture.npz", "--mixture-config", "mixture.yaml", "--heldout-data", str(val),
                    "--eval-batch-tokens", "64", "--leak-check", str(leak), "--smoke", "--smoke-steps", "1",
                    "--smoke-batch-size", "2", "--no-checkpoint", "--out", str(root / "out")]
            with (
                patch.object(sys, "argv", argv),
                patch.object(train_week2, "load_runtime", return_value=cfg),
                patch.object(train_week2, "Artifacts", return_value=artifacts),
                patch.object(train_week2, "DocumentWindows", side_effect=recording),
                patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: EosStart(2, 8)),
            ):
                train_week2.main()
            manifest = json.loads((root / "out" / "manifest.json").read_text())
        self.assertEqual(seen, [9])                  # one DocumentWindows (held-out), started with the loader's token
        self.assertEqual(manifest["batch_source"]["start_token"], 9)


if __name__ == "__main__":
    unittest.main()
