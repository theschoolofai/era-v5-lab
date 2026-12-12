"""run.head_chunk holds on the z-loss path, the path every recipe arm takes.

run.head_chunk (#891) scores the head a few positions at a time, so the vocabulary-wide logits of a whole row are never
held at once (scored_ntp_loss). Any run.z_loss_weight other than None, 0.0 included, takes scored_ntp_and_z instead
(train_week2.py:1355-1360), which scores every position of the microbatch in one call and ignores run.head_chunk.
Every recipe arm sets z_loss_weight: 0.0 (configs/arms/recipe/control.yaml:20: "Every recipe-test arm inherits this
file"). At the final dictionary's 1,287,967 ids, one microbatch (micro_batch_size 1, one packed row of 2,048 positions)
has 2.64 billion scores: 10.6 GB in fp32, which the KAS head scores in, before the backward pass. #891 added
run.head_chunk when one row's scores were 2 GiB.

The test runs main's trainer on Team 5's smoke fixture with run.head_chunk 1 and records how many positions reach
token_nll in each training call (gradients on; the checkpoint probe runs under no_grad). The control, with no
z_loss_weight, shows that the harness sees the chunking. The marked test's run and its setup check (the training step
reached token_nll) are in setUpClass, so a broken setup is reported as an error, not as the expected failure.

Expected to fail on main 3d7c3f8f: with z_loss_weight 0.0 the head scores 4 positions in one call. The control passes
on main and is not marked. Remove @unittest.expectedFailure with the fix; until then a pass is an unexpected success.

  cd teams/05-architecture/tests && python -m pytest test_week2_head_chunk_z_loss.py -q
"""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_week2_model import TEAM, fixture
import train_week2

CHUNK, STEPS = 1, 2


def head_call_sizes(z_loss_weight):
    """Positions per training call of token_nll in a smoke run with run.head_chunk CHUNK."""
    team7 = TEAM.parent / "07-infrastructure"
    nll = train_week2.token_nll
    sizes = []

    def recording_nll(logits, targets):
        if torch.is_grad_enabled():
            sizes.append(int(logits.shape[0]))
        return nll(logits, targets)

    with TemporaryDirectory() as temp:
        root = Path(temp)
        cfg, byte_rows, _ = fixture()
        cfg["model"]["ke_max_pos"] = byte_rows.shape[1]
        cfg["run"]["head_chunk"] = CHUNK
        if z_loss_weight is not None:
            cfg["run"]["z_loss_weight"] = z_loss_weight
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16),
            pos_dim=byte_rows.shape[1], bos_id=0, pad_id=1,
            encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
            identity=lambda: {}, normalize_input=False,
        )
        train, val = root / "train.jsonl", root / "val.jsonl"
        train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        args = [
            "trainer", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
            "--byte-table", "fixture.npz", "--train-data", str(train),
            "--heldout-data", str(val), "--eval-batch-tokens", "64", "--out", str(root / "out"),
            "--smoke", "--smoke-steps", str(STEPS), "--smoke-batch-size", "1",
            "--checkpoint-store", str(root / "store"), "--run-id", "head-chunk",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "path", [str(team7), *sys.path]),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(train_week2, "token_nll", recording_nll),
            patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}),
        ):
            train_week2.main()
    return sizes


class HeadChunkZLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z_sizes = head_call_sizes(0.0)
        if not cls.z_sizes:
            raise AssertionError("setup: with z_loss_weight 0.0 the training step never reached token_nll")

    def test_control_without_z_loss_the_head_chunk_holds(self):
        sizes = head_call_sizes(None)
        self.assertGreater(len(sizes), STEPS, f"no row was longer than the chunk, so nothing was split: {sizes}")
        self.assertLessEqual(max(sizes), CHUNK, sizes)

    @unittest.expectedFailure
    def test_z_loss_weight_zero_keeps_the_head_chunk(self):
        sizes = self.z_sizes
        self.assertLessEqual(
            max(sizes), CHUNK,
            f"with z_loss_weight 0.0 and run.head_chunk {CHUNK}, the head scored {max(sizes)} positions in one call; "
            f"positions per training call: {sizes}",
        )


if __name__ == "__main__":
    unittest.main()
