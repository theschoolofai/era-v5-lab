"""#1943: the main trainer continues across a reviewed change, and across nothing else.

Before this change a committed resume across any change (a fix in week2/*.py, a new --lr, a new image) was refused,
and the only override, --resume-allow-change, is for smoke runs. Team 7's launcher now passes a reviewed change
record as --resume-approved-change (V5_CHANGE_APPROVAL; Team 7's common/approval.py). These tests run the real
trainer through Team 7's real filesystem store, as test_week2_team7_checkpoints.py does:

- a refused resume exits 78 and prints the record to fill in (the checkpoint, old and new hashes);
- that record, signed, continues the run, and the approval is logged (stdout and a run.change_approved event);
- a record for another change, an unsigned record, or another environment difference still holds (78);
- a record left in place after the change approves nothing new;
- the run keeps the approved change in approved_changes (checkpoint history, manifest.json, summary.json), so it is
  not eligible for a quality comparison (Team 5's review on #1977);
- the tensor load stays strict, and a rollback cannot take a record (D4: strict identity).

    cd teams/05-architecture/tests && python -m pytest test_week2_approved_change.py -q
"""
from contextlib import redirect_stderr, redirect_stdout
import copy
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

from test_week2_model import TEAM, fixture
import train_week2

TEAM7 = TEAM.parent / "07-infrastructure"
SIGNED = {"approved_by": "shivman", "reference": "https://github.com/theschoolofai/era-v5-lab/pull/1",
          "reason": "reviewed: gradient clip 0.5"}


class ApprovedChangeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1])
        self.cfg = cfg
        self.artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
            bos_id=0, pad_id=1, encode=lambda text: [ord(char) - ord("a") + 2 for char in text],
            identity=lambda: {}, normalize_input=False,
        )
        train, val = self.root / "train.jsonl", self.root / "val.jsonl"
        train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf8")
        val.write_text('{"text":"bbbb"}\n', encoding="utf8")
        self.common = [
            "train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table",
            "fixture.npz", "--train-data", str(train), "--heldout-data", str(val), "--eval-batch-tokens", "64",
            "--smoke", "--smoke-steps", "4", "--smoke-batch-size", "1",
            "--checkpoint-store", str(self.root / "store"), "--run-id", "g5-approved", "--checkpoint-interval-s", "600",
        ]
        self.env = {"V5_RUNS_DIR": str(self.root / "notes"), "V5_EVENTS_DIR": str(self.root / "events"),
                    "IMAGE_DIGEST": "sha256:image-1"}
        self.train("first", self.cfg, "--checkpoint-at-start", "--stop-after", "2")
        self.changed = copy.deepcopy(self.cfg)
        self.changed["run"]["grad_clip"] = 0.5

    def tearDown(self):
        self.temp.cleanup()

    def train(self, name, run_cfg, *args, env=None):
        """Run the trainer; return (exit code, stdout, stderr). Exit 0 when it finishes."""
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with (
            patch.object(train_week2, "Artifacts", return_value=self.artifacts),
            patch.object(sys, "path", [str(TEAM7), *sys.path]),
            patch.dict(os.environ, {**self.env, **(env or {})}),
            patch.object(sys, "argv", [*self.common, "--out", str(self.root / name), *args]),
            patch.object(train_week2, "load_runtime", return_value=run_cfg),
            redirect_stdout(out), redirect_stderr(err),
        ):
            try:
                train_week2.main()
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def record_from_log(self, err, **signed):
        """The record a refused resume prints, signed by the reviewer."""
        line = next(x for x in err.splitlines() if x.startswith("CHANGED SINCE THE CHECKPOINT"))
        record = json.loads(line[line.index("{"):])
        record.update(signed or SIGNED)
        path = self.root / f"record-{len(list(self.root.glob('record-*')))}.json"
        path.write_text(json.dumps(record), encoding="utf8")
        return path, record

    def notes(self):
        return [json.loads(p.read_text()) for p in sorted((self.root / "notes").rglob("exit-*.json"))]

    def events(self, name):
        return [json.loads(line) for p in sorted((self.root / "events").glob("*.jsonl"))
                for line in p.read_text().splitlines() if json.loads(line)["event"] == name]

    def test_a_refused_resume_prints_the_record_to_fill_in(self):
        code, _, err = self.train("refused", self.changed, "--resume-committed")
        self.assertEqual(code, 78)
        _, record = self.record_from_log(err)
        self.assertEqual(record["kind"], "change")
        self.assertEqual(record["run_id"], "g5-approved")
        self.assertEqual(record["env"], {})                      # Team 7's environment did not change
        old, new = record["identity"]
        self.assertNotEqual(old, new)
        self.assertIn("V5_CHANGE_APPROVAL", err)
        self.assertIn("compare the fields of this attempt's manifest.json", err)   # the record alone shows hashes

    def test_the_approved_change_continues_and_is_logged(self):
        _, _, err = self.train("refused", self.changed, "--resume-committed")
        path, record = self.record_from_log(err)
        code, out, err = self.train("approved", self.changed, "--resume-committed", "--resume-approved-change", str(path))
        self.assertEqual(code, 0, err)
        self.assertTrue((self.root / "approved" / "summary.json").exists())
        self.assertIn("RESUME ACROSS AN APPROVED CHANGE", out)
        self.assertIn("approved by shivman (https://github.com/theschoolofai/era-v5-lab/pull/1)", out)
        logged, = self.events("run.change_approved")
        self.assertEqual(logged["identity"], record["identity"])
        self.assertEqual(logged["approved_by"], "shivman")
        self.assertEqual(logged["checkpoint"], record["checkpoint"])
        summary = json.loads((self.root / "approved" / "summary.json").read_text())
        manifest = json.loads((self.root / "approved" / "manifest.json").read_text())
        kept, = summary["approved_changes"]
        self.assertEqual(manifest["approved_changes"], [kept])
        self.assertEqual((kept["checkpoint"], kept["identity"], kept["env"]),
                         (record["checkpoint"], record["identity"], {}))
        self.assertEqual((kept["approved_by"], kept["reference"], kept["reason"], kept["step"]),
                         (SIGNED["approved_by"], SIGNED["reference"], SIGNED["reason"], 2))
        self.assertFalse(summary["eligible_for_quality_comparison"])

    def test_the_approved_change_stays_in_the_run_history(self):
        _, _, err = self.train("refused", self.changed, "--resume-committed")
        path, _ = self.record_from_log(err)
        self.assertEqual(self.train("approved", self.changed, "--resume-committed", "--resume-approved-change",
                                  str(path), "--stop-after", "3")[0], 0)
        # A later attempt restores a commit made after the change: the change comes back from the checkpoint
        # history, once, with or without the record left in place.
        for name, extra in (("plain", []), ("record", ["--resume-approved-change", str(path)])):
            with self.subTest(attempt=name):
                code, _, err = self.train(name, self.changed, "--resume-committed", *extra)
                self.assertEqual(code, 0, err)
                summary = json.loads((self.root / name / "summary.json").read_text())
                manifest = json.loads((self.root / name / "manifest.json").read_text())
                self.assertEqual([c["approved_by"] for c in summary["approved_changes"]], ["shivman"])
                self.assertEqual(manifest["approved_changes"], summary["approved_changes"])
                self.assertFalse(summary["eligible_for_quality_comparison"])

    def test_a_run_without_a_change_lists_none(self):
        code, _, err = self.train("same", self.cfg, "--resume-committed")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads((self.root / "same" / "summary.json").read_text())["approved_changes"], [])

    def test_another_change_still_holds(self):
        _, _, err = self.train("refused", self.changed, "--resume-committed")
        path, _ = self.record_from_log(err)
        other = copy.deepcopy(self.cfg)
        other["run"]["grad_clip"] = 0.25
        code, _, err = self.train("other", other, "--resume-committed", "--resume-approved-change", str(path))
        self.assertEqual(code, 78)
        self.assertEqual(self.notes()[-1]["cause"], "EnvMismatchError")
        self.assertIn("identity changed in another way than the record approves", self.notes()[-1]["detail"])
        self.assertFalse(self.events("run.change_approved"))

    def test_an_unsigned_record_holds(self):
        _, _, err = self.train("refused", self.changed, "--resume-committed")
        path, _ = self.record_from_log(err, approved_by="", reference="", reason="")
        code, _, _ = self.train("unsigned", self.changed, "--resume-committed", "--resume-approved-change", str(path))
        self.assertEqual(code, 78)
        self.assertIn("does not say approved_by", self.notes()[-1]["detail"])

    def test_a_new_image_needs_its_own_line_in_the_record(self):
        image = {"IMAGE_DIGEST": "sha256:image-2"}
        _, _, err = self.train("refused", self.changed, "--resume-committed")
        identity_only, _ = self.record_from_log(err)            # approves the identity, not the new image
        code, _, _ = self.train("image", self.changed, "--resume-committed", "--resume-approved-change",
                              str(identity_only), env=image)
        self.assertEqual(code, 78)
        self.assertIn("environment differs from the checkpoint in other ways", self.notes()[-1]["detail"])
        _, _, err = self.train("refused2", self.changed, "--resume-committed", env=image)
        both, record = self.record_from_log(err)
        self.assertEqual(record["env"], {"image_digest": ["sha256:image-1", "sha256:image-2"]})
        code, out, err = self.train("both", self.changed, "--resume-committed", "--resume-approved-change", str(both),
                                  env=image)
        self.assertEqual(code, 0, err)
        self.assertIn('environment {"image_digest": ["sha256:image-1", "sha256:image-2"]}', out)

    def test_a_record_left_in_place_approves_nothing_new(self):
        _, _, err = self.train("refused", self.changed, "--resume-committed")
        path, _ = self.record_from_log(err)
        self.assertEqual(self.train("approved", self.changed, "--resume-committed", "--resume-approved-change",
                                  str(path), "--stop-after", "3")[0], 0)
        # The approved attempt committed under the new identity. The same record now finds nothing to cross ...
        code, out, err = self.train("again", self.changed, "--resume-committed", "--resume-approved-change", str(path))
        self.assertEqual(code, 0, err)
        self.assertNotIn("RESUME ACROSS", out)
        # ... and approves no further change.
        other = copy.deepcopy(self.changed)
        other["run"]["grad_clip"] = 0.25
        code, _, _ = self.train("further", other, "--resume-committed", "--resume-approved-change", str(path))
        self.assertEqual(code, 78)

    def test_the_tensor_load_stays_strict(self):
        wider = copy.deepcopy(self.cfg)
        wider["model"]["n_embd"] = self.cfg["model"]["n_embd"] * 2
        _, _, err = self.train("refused", wider, "--resume-committed")
        path, _ = self.record_from_log(err)
        code, _, _ = self.train("wider", wider, "--resume-committed", "--resume-approved-change", str(path))
        self.assertEqual(code, 78)
        self.assertIn("strict load failed", self.notes()[-1]["detail"])

    def test_the_option_needs_a_committed_resume_and_no_rollback(self):
        record = self.root / "record.json"
        record.write_text("{}", encoding="utf8")
        for args in (["--resume-approved-change", str(record)],
                     ["--resume-committed", "--resume-approved-change", str(record), "--resume-allow-change"],
                     ["--resume-committed", "--resume-approved-change", str(record), "--from-step", "0"]):
            with self.subTest(args=args):
                code, _, err = self.train("bad", self.changed, *args)
                self.assertEqual(code, 2)
                self.assertIn("--resume-approved-change", err)


if __name__ == "__main__":
    unittest.main()
