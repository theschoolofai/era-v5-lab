"""node_boot.sh uploads the attempt record again when the upload fails, before the node powers off.

supervise decides every relaunch from that record alone (spot_launch.outcome): exit 0 ends the run, 78 holds it for a
person, 75 relaunches, anything else is a crash. Without a record, a node that ended without a Spot loss counts as a
crash. Before this change node_boot.sh tried the upload once, logged "could not upload the attempt record" and powered
off, so one refused S3 call turned a trainer that held (78, e.g. a NaN or a changed environment) into a "crash", and
supervise started a new node on it.

The runs render node_boot.sh as spot_launch.py sends it to EC2 and run it with bash, as test_spot_launch.py does, with
an `aws` on PATH that copies to a local folder and refuses the first N calls, and V5_NO_SHUTDOWN=1.

  cd teams/07-infrastructure/spot && python -m pytest test_spot_boot_record.py -q
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import spot_launch as sl  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("git") or not shutil.which("bash"), reason="needs git and bash")

# A stand-in for the AWS CLI: `aws [--endpoint-url URL] s3 cp SRC DST` copies SRC to $FAKE_S3/<DST without scheme>.
# It refuses the first $FAKE_AWS_FAIL calls and logs every call to $FAKE_S3/calls.
FAKE_AWS = r"""#!/bin/bash
n=$(( $(cat "$FAKE_S3/calls" 2>/dev/null | wc -l) + 1 ))
echo "$*" >> "$FAKE_S3/calls"
(( n <= FAKE_AWS_FAIL )) && { echo "upload failed: An error occurred (SlowDown) (test)" >&2; exit 1; }
args=("$@"); nargs=${#args[@]}; src="${args[nargs-2]}"; dst="${args[nargs-1]}"; dst="${dst#*://}"   # no negative indexes: macOS bash 3.2
mkdir -p "$FAKE_S3/$(dirname "$dst")" && cp "$src" "$FAKE_S3/$dst"
"""


def boot(tmp_path, trainer_exit: int, fail_uploads: int):
    repo = tmp_path / "code"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f").write_text("x")
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "code"], check=True)
    sha = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    # Start from the launcher's own defaults, so a setting added to DEFAULTS later (#2178's
    # V5_FINAL_CHECKPOINT_TIMEOUT_S) reaches render_user_data here too; then set what this test needs.
    # The pins have no default (#1824 requires them), so the test gives stand-ins with the release prefixes.
    cfg = dict(sl.DEFAULTS)
    cfg.update({"V5_RUN_ID": "run", "V5_REMOTE_ROOT": "s3://bucket/ckpt", "V5_CODE_URL": f"file://{repo}",
                "V5_CODE_SHA": sha, "V5_CODE_DIR": str(tmp_path / "node" / "code"), "V5_IMAGE": "",
                "V5_STOP_DEADLINE_S": "5", "V5_PRODUCTION": "1",
                "TOKENIZER_SHA": "e6b93a93" + "0" * 56, "DICTIONARY_SHA": "12940dda" + "0" * 56})
    plan = {"train_cmd": f"exit {trainer_exit}", "mode": "resume", "start_args": "--resume-committed"}
    text = sl.render_user_data(cfg, plan)
    text = text.replace("sleep $((try * 10))", ":").replace("sleep $((up * 5))", ":")   # no waiting in tests
    script = tmp_path / "user_data.sh"
    script.write_text(text)

    s3, bin_dir, logs = tmp_path / "s3", tmp_path / "bin", tmp_path / "log"
    s3.mkdir()
    bin_dir.mkdir()
    (bin_dir / "aws").write_text(FAKE_AWS)
    (bin_dir / "aws").chmod(0o755)
    env = dict(os.environ, V5_LOG_DIR=str(logs), V5_NO_SHUTDOWN="1", FAKE_S3=str(s3),
               FAKE_AWS_FAIL=str(fail_uploads), PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    p = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=120)
    uploaded = list((s3 / "bucket" / "ckpt" / "run" / "attempts").glob("*.json")) if (s3 / "bucket").exists() else []
    calls = (s3 / "calls").read_text().splitlines() if (s3 / "calls").exists() else []
    return p, uploaded, calls, (logs / "boot.log").read_text() if (logs / "boot.log").exists() else ""


def test_one_refused_upload_is_tried_again_and_the_hold_reaches_supervise(tmp_path):
    p, uploaded, calls, log = boot(tmp_path, trainer_exit=78, fail_uploads=1)
    assert p.returncode == 78, p.stdout + p.stderr
    assert uploaded, f"the attempt record never reached S3 after one refused upload ({len(calls)} call(s)):\n{log}"
    rec = json.loads(uploaded[0].read_text())
    assert rec["exit"] == 78
    assert sl.outcome(rec, {"state": "terminated", "reason": ""}) == "hold"


def test_without_the_record_supervise_counts_a_hold_as_a_crash():
    # why the upload matters: the same ended node, with and without its record
    end = {"state": "terminated", "reason": "Client.InstanceInitiatedShutdown"}
    assert sl.outcome({"exit": 78}, end) == "hold"
    assert sl.outcome(None, end) == "crash"


def test_an_upload_that_keeps_failing_is_tried_a_few_times_then_reported(tmp_path):
    p, uploaded, calls, log = boot(tmp_path, trainer_exit=0, fail_uploads=99)
    assert p.returncode == 0, p.stdout + p.stderr
    assert uploaded == []
    assert len(calls) == 5, f"{len(calls)} upload call(s): {calls}"
    assert "could not upload the attempt record" in log


def test_control_an_upload_that_works_is_sent_once(tmp_path):
    p, uploaded, calls, log = boot(tmp_path, trainer_exit=0, fail_uploads=0)
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(uploaded) == 1 and len(calls) == 1
    assert json.loads(uploaded[0].read_text())["exit"] == 0
