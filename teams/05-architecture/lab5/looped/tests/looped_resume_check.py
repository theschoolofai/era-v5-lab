"""Looped arms and Team 7's checkpoint resume: IM and SM resume bit for bit, a commit after step 1 (when the gate's D
matrices have no Muon momentum buffer yet) resumes, and an IM checkpoint does not load into R (or the reverse).

Team 7's strict key, shape and dtype check is not loosened: only Muon buffers the manifest records as never created may
be absent, and the new parameters exist only with a switch on.
"""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import test_week2_team7_checkpoints as team7_tests
import looped_arms_check as arms
import train_week2

TEAM = arms.TEAM
TEAM7 = TEAM.parent / "07-infrastructure"
G8 = TEAM.parent / "08-monitoring" / "metrics_logger"


def arm_fixture(arm):
    def fixture(mtp=False):
        c, rows, lengths = arms.loop_fixture(arm)
        c["model"].update(mtp=mtp, mtp_weight=1.0 if mtp else 0.0)
        return c, rows, lengths
    return fixture


def artifacts_for(rows):
    return SimpleNamespace(
        bytes=rows, lengths=np.ones(len(rows), dtype=np.int16), pos_dim=rows.shape[1], bos_id=0, pad_id=1,
        encode=lambda text: [ord(ch) - ord("a") + 2 for ch in text], identity=lambda: {}, normalize_input=False,
    )


class LoopResumeTests(unittest.TestCase):
    def test_team7_resume_bit_equal_for_loop_arms(self):
        for arm in ("IM", "SM"):
            for at_start in (False, True):
                with self.subTest(arm=arm, at_start=at_start), patch.object(team7_tests, "fixture", arm_fixture(arm)):
                    team7_tests.Team7CheckpointTests("check_resume").check_resume("muon", False, at_start=at_start)

    def run_store(self, root, cfg, rows, name, *args):
        common = [
            "train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
            "--train-data", str(root / "train.jsonl"), "--heldout-data", str(root / "val.jsonl"),
            "--smoke", "--smoke-steps", "5", "--smoke-batch-size", "1", "--expert-load-every", "1",
            "--checkpoint-store", str(root / "store"), "--run-id", "g5-loop", "--checkpoint-interval-s", "600",
        ]
        with patch.object(sys, "argv", [*common, "--out", str(root / name), *args]), \
                patch.object(train_week2, "load_runtime", return_value=cfg), \
                patch.object(train_week2, "Artifacts", return_value=artifacts_for(rows)), \
                patch.object(sys, "path", [str(TEAM7), str(G8), *sys.path]), \
                patch.dict(os.environ, {"V5_RUNS_DIR": str(root / "notes")}):
            train_week2.main()
        return root / name

    def prepare(self, arm, root):
        cfg, rows, _ = arms.loop_fixture(arm)
        cfg["model"].update(ke_max_pos=rows.shape[1], mtp=False, mtp_weight=0.0)
        cfg["optim"].update(name="muon", muon_lr=0.01)
        (root / "train.jsonl").write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
        (root / "val.jsonl").write_text('{"text":"bbbb"}\n', encoding="utf8")
        return cfg, rows

    def test_commit_after_step_one_resumes_with_gate_buffers_absent(self):
        """After one step the gate's D matrices and message queries had a zero gradient: no Muon buffer yet. A commit
        there must restore, and the run to step 5 must equal the uninterrupted one."""
        for arm in ("IM", "IL"):
            with self.subTest(arm=arm), TemporaryDirectory() as temp:
                root = Path(temp)
                cfg, rows = self.prepare(arm, root)
                baseline = self.run_store(root, cfg, rows, "baseline", "--run-id", "g5-base")
                first = self.run_store(root, cfg, rows, "first", "--stop-after", "1")
                latest = json.loads((root / "store" / "g5-loop" / "latest.json").read_text())
                manifest = json.loads((root / "store" / "g5-loop" / latest["path"] / "MANIFEST.json").read_text())
                self.assertEqual(manifest["step"], 1)
                resumed = self.run_store(root, cfg, rows, "resumed", "--resume-committed")
                for name in ("losses.txt", "total_losses.txt"):
                    self.assertEqual((resumed / name).read_bytes(), (baseline / name).read_bytes(), name)
                sums = [json.loads((o / "summary.json").read_text())["final_model_sha256"] for o in (baseline, resumed)]
                self.assertEqual(sums[0], sums[1])
                rows_out = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in rows_out], list(range(6)))
                self.assertEqual(rows_out[-1]["step"], 5)

    def test_loop_checkpoint_does_not_load_into_r_and_back(self):
        """Exit 78 through Team 7's strict load, in both directions, with --resume-allow-change (which accepts the
        changed config identity but not changed tensors)."""
        for first_arm, second_arm in (("IM", "R"), ("R", "IM"), ("AR", "IM")):
            with self.subTest(first=first_arm, second=second_arm), TemporaryDirectory() as temp:
                root = Path(temp)
                cfg_a, rows = self.prepare(first_arm, root)
                cfg_b, _ = self.prepare(second_arm, root)
                self.run_store(root, cfg_a, rows, "first", "--checkpoint-at-start", "--stop-after", "2")
                with self.assertRaises(SystemExit) as failure:
                    self.run_store(root, cfg_b, rows, "second", "--resume-committed", "--resume-allow-change")
                self.assertEqual(failure.exception.code, 78)
                notes = [json.loads(p.read_text()) for p in (root / "notes").rglob("exit-*.json")]
                self.assertTrue(any("strict load failed" in n["detail"] for n in notes), notes)


if __name__ == "__main__":
    unittest.main()
