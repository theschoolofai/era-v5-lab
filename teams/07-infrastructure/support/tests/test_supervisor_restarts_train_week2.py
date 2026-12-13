"""Without Slurm, supervisor.py cannot restart Team 5's train_week2.py after a stop: the same command is refused (#1944).

Team 7's runbook gives supervisor.py as the route without Slurm (docs/runbook.md, "Without Slurm": one machine, the
TSAI runner, the CPU tests). On main it starts the same command again after a 75 or a crash. train_week2.py refuses
that command on a restart: the first attempt filled its --out (exit 2), and --checkpoint-at-start is refused once a
commit exists. After 3 such exits the supervisor holds the run as a crash loop (78).

#1944 asked Teams 5 and 7 to pick a fix. Team 5 picked option 1: the supervisor picks the start mode and a new --out
for each attempt, as mainrun.sbatch does. Release's #1954 adds it as --week2-out-root DIR, with RUN_ID and
V5_REMOTE_ROOT in the environment. Team 7's pick is still open. The test runs the supervisor's command line, as the
runbook does.

The trainer is train_week2.py on the fixture of Team 5's tests/test_week2_attempt.py (a tiny model and byte table, 3
smoke steps). Its first attempt trains one step (--stop-after 1), which commits step 1, then exits 75, as a stop
signal after a save would. Later attempts run the command as given.

- Control: the runbook's command, the same on every attempt, is refused on each restart (exit 2, three times) and
  held as a crash loop (78). This holds on main and with option 1, which leaves train_week2.py as it is.
- Marked: with --week2-out-root, the supervisor exits 0, the restart resumes from step 1 as a child of the first
  attempt, and step 3 is committed.
The runs and the setup checks (each run's first attempt commits step 1 and stops with 75, or, for the marked run on
main, the supervisor refuses the option before any trainer starts) are in setUpClass, so a broken setup is reported as
an error, not as the expected failure.

Expected to fail on main 0863fad3: the supervisor does not know --week2-out-root and exits 2. Remove
@unittest.expectedFailure when a fix for #1944 is on main; until then a pass is an unexpected success. If Team 7 picks
another option, the marked run's command changes.

  python -m pytest teams/07-infrastructure/support/tests/test_supervisor_restarts_train_week2.py -q
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TEAM7 = Path(__file__).resolve().parents[2]
HARNESS, T5_TESTS = TEAM7.parent / "05-architecture" / "harness", TEAM7.parent / "05-architecture" / "tests"
SUPERVISOR = TEAM7 / "ckpt" / "supervisor.py"
sys.path.insert(0, str(TEAM7))
from ckpt.store import open_store  # noqa: E402

# train_week2.py with test_week2_attempt.py's fixture, run as the supervisor's child (argv: harness, tests, team 7,
# then the trainer's own options).
TRAINER = r"""
import os, sys
from types import SimpleNamespace
from unittest.mock import patch
harness, tests, infra = sys.argv[1:4]
sys.path[:0] = [harness, tests, infra]
import numpy as np
from test_week2_model import fixture
import train_week2
cfg, byte_rows, _ = fixture()
cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
artifacts = SimpleNamespace(bytes=byte_rows, lengths=np.ones(len(byte_rows), dtype=np.int16), pos_dim=byte_rows.shape[1],
                            bos_id=0, pad_id=1, encode=lambda text: [ord(c) - ord("a") + 2 for c in text],
                            identity=lambda: {}, normalize_input=False)
first = os.environ.get("V5_RESTART_COUNT") == "0"
args = sys.argv[4:] + (["--stop-after", "1"] if first else [])
with patch.object(train_week2, "load_runtime", return_value=cfg), \
     patch.object(train_week2, "Artifacts", return_value=artifacts), \
     patch.object(sys, "argv", ["train_week2.py", *args]):
    train_week2.main()
sys.exit(75 if first else 0)
"""


def supervise(root, options, trainer_options):
    """The supervisor's command line on the fixture trainer, in its own folder: (process result, log rows, step that
    latest.json names or None)."""
    root.mkdir()
    (root / "trainer.py").write_text(TRAINER, encoding="utf-8")
    (root / "store").mkdir()
    train, val = root / "train.jsonl", root / "val.jsonl"
    train.write_text('{"text":"aaaa"}\n{"text":"aaa"}\n', encoding="utf-8")
    val.write_text('{"text":"bbbb"}\n', encoding="utf-8")
    trainer = [sys.executable, str(root / "trainer.py"), str(HARNESS), str(T5_TESTS), str(TEAM7),
               "--config", "fixture.yaml", "--tokenizer", "fixture.json", "--byte-table", "fixture.npz",
               "--train-data", str(train), "--heldout-data", str(val), "--eval-batch-tokens", "64",
               "--smoke", "--smoke-steps", "3", "--smoke-batch-size", "1", "--checkpoint-interval-s", "600"]
    env = {**os.environ, "RUN_ID": "e2e", "V5_REMOTE_ROOT": str(root / "store"), "PYTHONDONTWRITEBYTECODE": "1",
           "V5_EVENTS_DIR": str(root / "events"), "V5_RUNS_DIR": str(root / "notes")}
    log = root / "supervisor.jsonl"
    p = subprocess.run([sys.executable, str(SUPERVISOR), "--backoff", "0", "--log", str(log), *options, "--",
                        *trainer, *trainer_options], env=env, capture_output=True, text=True, timeout=900)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []
    try:
        step = open_store(str(root / "store" / "e2e")).get_json("latest.json")["step"]
    except Exception:
        step = None
    return p, rows, step


class SupervisorRestartsTrainWeek2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("the trainer needs torch")
        if not (T5_TESTS / "test_week2_model.py").is_file() or not (HARNESS / "train_week2.py").is_file():
            raise unittest.SkipTest("Team 5's trainer and test fixture are not in this checkout")
        cls.tmp = TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.same = supervise(root / "same", [], ["--out", str(root / "same" / "out"), "--run-id", "e2e",
                                                 "--checkpoint-store", str(root / "same" / "store"), "--checkpoint-at-start"])
        cls.flag_root = root / "flag" / "attempts"
        cls.flag = supervise(root / "flag", ["--week2-out-root", str(cls.flag_root)], [])
        p, rows, step = cls.same
        if not rows or rows[0]["rc"] != 75 or step is None:
            raise RuntimeError(f"setup: the first attempt did not commit and stop with 75 (child exits "
                               f"{[r['rc'] for r in rows]}, committed step {step}): {p.stderr[-500:]}")
        p, rows, step = cls.flag
        refused = p.returncode == 2 and not rows and "--week2-out-root" in p.stderr
        if not refused and (not rows or rows[0]["rc"] != 75):
            raise RuntimeError(f"setup: with --week2-out-root the first attempt did not stop with 75 and the option was "
                               f"not refused (exit {p.returncode}, child exits {[r['rc'] for r in rows]}): {p.stderr[-500:]}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_control_the_runbook_command_is_refused_on_each_restart_and_held(self):
        p, rows, step = self.same
        self.assertEqual(([r["rc"] for r in rows], p.returncode, step), ([75, 2, 2, 2], 78, 1))
        self.assertTrue(rows[-1]["reason"].startswith("crash loop"), rows[-1]["reason"])

    @unittest.expectedFailure
    def test_with_week2_out_root_the_supervisor_resumes_train_week2_after_a_stop(self):
        p, rows, step = self.flag
        records = [json.loads(m.read_text(encoding="utf-8")).get("attempt") for m in sorted(self.flag_root.rglob("*"))
                   if m.name == "manifest.json"] if self.flag_root.is_dir() else []
        attempts = sorted((a for a in records if isinstance(a, dict) and "start_step" in a), key=lambda a: a["start_step"])
        seen = {"exit": p.returncode, "child exits": [r["rc"] for r in rows], "committed step": step,
                "attempts": [(a.get("reason"), a.get("start_step")) for a in attempts]}
        self.assertTrue(p.returncode == 0 and seen["child exits"] == [75, 0] and step == 3
                        and seen["attempts"] == [("fresh", 0), ("resume", 1)]
                        and attempts[1].get("parent_id") == attempts[0].get("id"),
                        f"supervisor.py --week2-out-root did not restart train_week2.py after a stop: {seen}; "
                        f"stderr: {p.stderr.strip()[-200:]}")


if __name__ == "__main__":
    unittest.main()
