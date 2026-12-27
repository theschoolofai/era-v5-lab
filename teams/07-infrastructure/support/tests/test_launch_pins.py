"""launch.sh gives the main run its tokenizer and dictionary pins, and refuses to launch without them.

The main run's checkpoints refuse a save or restore without full pins only when V5_PRODUCTION=1 (ckpt.check_pins,
#1524, #1697), and #1866 makes mainrun.sbatch hold without them. On the cluster path the job's settings come from
launch.sh: it submits from the controller as $V5_SUBMIT_USER with `--export=ALL,RUN_ID=...`, so "ALL" is that
remote shell, not the operator's. Before this change nothing in that path set V5_PRODUCTION, TOKENIZER_SHA or
DICTIONARY_SHA (not cluster.env.example, not node.env, not the docs), so the main run trained with the pin check off,
and with #1866 it would hold only after Slurm had given it the GPUs.

Now (the same rule as spot_launch.py, #1824):
- preflight stops before any host is touched unless TOKENIZER_SHA and DICTIONARY_SHA in cluster.env are full sha256
  values (64 lowercase hex);
- submit checks them again (`--from submit` skips preflight) and passes V5_PRODUCTION=1 and both pins in --export;
- V5_MAIN_ENV may not set the three names, so a stray pair cannot replace them.

The runs use `launch.sh --dry-run`, which prints each host command instead of running it, with a cluster.env in a
temporary folder. Linux or macOS (bash).

  cd teams/07-infrastructure/support/tests && python -m pytest test_launch_pins.py -q
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
LAUNCH = HERE.parents[1] / "launch" / "launch.sh"

TOK = "a" * 64
DICT = "12940ddad79d" + "0" * 52

BASE = """V5_DBD_HOST=ctl-1
V5_CTLD_HOSTS="ctl-1 ctl-2"
V5_NODES="gpu-1 gpu-2 gpu-3"
V5_MIN_NODES=2
V5_REMOTE_ROOT=/shared/ckpt
RUN_ID=v5main
V5_EXEC="ssh -o BatchMode=yes %h"
"""


class LaunchPinsTests(unittest.TestCase):
    def launch(self, *args, env_text):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = os.path.join(tmp, "cluster.env")
            Path(env_file).write_text(env_text)
            env = {k: v for k, v in os.environ.items()
                   if k not in ("TOKENIZER_SHA", "DICTIONARY_SHA", "V5_PRODUCTION", "V5_MAIN_ENV")}
            env.update(V5_CLUSTER_ENV=env_file, V5_LAUNCH_LOG=os.path.join(tmp, "launch.log"))
            p = subprocess.run(["bash", str(LAUNCH), "--dry-run", *args], env=env, capture_output=True, text=True,
                               timeout=60)
        return p.returncode, p.stderr

    def sbatch_line(self, err):
        lines = [ln for ln in err.splitlines() if "sbatch --parsable" in ln]
        return lines[0] if lines else ""

    def test_submit_passes_the_production_switch_and_both_pins(self):
        code, err = self.launch("--only", "submit",
                                env_text=BASE + f"TOKENIZER_SHA={TOK}\nDICTIONARY_SHA={DICT}\n")
        self.assertEqual(code, 0, err)
        line = self.sbatch_line(err)
        for pair in ("V5_PRODUCTION=1", f"TOKENIZER_SHA={TOK}", f"DICTIONARY_SHA={DICT}"):
            self.assertIn(pair, line, f"the main run's --export does not set {pair}: {line}")

    def test_preflight_stops_without_the_pins(self):
        code, err = self.launch("--only", "preflight", env_text=BASE)
        self.assertEqual(code, 1, f"preflight passed without TOKENIZER_SHA / DICTIONARY_SHA:\n{err}")
        self.assertIn("TOKENIZER_SHA", err)
        self.assertIn("DICTIONARY_SHA", err)

    def test_preflight_stops_on_a_pin_that_is_not_a_full_sha256(self):
        for tok, dic in ((TOK[:12], DICT), (TOK, DICT.upper()), (TOK, "unknown")):
            with self.subTest(tok=tok[:16], dic=dic[:16]):
                code, err = self.launch("--only", "preflight",
                                        env_text=BASE + f"TOKENIZER_SHA={tok}\nDICTIONARY_SHA={dic}\n")
                self.assertEqual(code, 1, f"preflight passed with a pin that is not 64 lowercase hex:\n{err}")
                self.assertIn("64", err)

    def test_submit_alone_stops_without_the_pins_and_submits_nothing(self):
        code, err = self.launch("--from", "submit", env_text=BASE)
        self.assertEqual(code, 1, f"--from submit went on without the pins:\n{err}")
        self.assertEqual(self.sbatch_line(err), "", "the main run was submitted without the pins")

    def test_main_env_cannot_set_the_pins(self):
        code, err = self.launch("--only", "preflight", env_text=BASE + f"TOKENIZER_SHA={TOK}\nDICTIONARY_SHA={DICT}\n"
                                + 'V5_MAIN_ENV="STEPS=100,TOKENIZER_SHA=' + "b" * 64 + '"\n')
        self.assertEqual(code, 1, f"preflight passed with TOKENIZER_SHA in V5_MAIN_ENV:\n{err}")
        self.assertIn("V5_MAIN_ENV", err)

    def test_control_full_settings_pass_preflight(self):
        code, err = self.launch("--only", "preflight",
                                env_text=BASE + f"TOKENIZER_SHA={TOK}\nDICTIONARY_SHA={DICT}\n")
        self.assertEqual(code, 0, err)


if __name__ == "__main__":
    unittest.main()
