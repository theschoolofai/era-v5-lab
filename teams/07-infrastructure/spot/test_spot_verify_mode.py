"""#2049: the Spot node's commit re-check compares the SHA-256 S3 kept at upload (V5_VERIFY_MODE=head). CPU only, no
network, no emulator, under a second.

Run from teams/07-infrastructure/:  python -m pytest -q spot/test_spot_verify_mode.py

In simple words: ckpt.py's own default (full) downloads the whole checkpoint again at every commit to check it. The
launcher now sends head to the node, keeps full when the operator asks for it, and holds on a misspelt value, which
ckpt.py would otherwise read as full without a word.
"""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spot_launch as sl  # noqa: E402

SETTINGS = {"V5_RUN_ID": "spot-2049", "V5_REMOTE_ROOT": "s3://v5-ckpt-test/runs", "V5_LAUNCH_TEMPLATE": "v5-spot-test",
            "V5_CODE_URL": "https://example.org/v5.git", "V5_CODE_SHA": "0123456789abcdef0123456789abcdef01234567",
            "V5_TRAIN_CMD": "torchrun --nproc_per_node 8 train.py --config cfg.yaml"}
PLAN = {"mode": "fresh", "train_cmd": SETTINGS["V5_TRAIN_CMD"], "start_args": "--checkpoint-at-start"}


def user_data(**over):
    return sl.render_user_data(sl.load_config(environ=dict(SETTINGS, **over)), PLAN)


def test_the_node_verifies_commits_by_the_checksum_s3_kept():
    assert sl.load_config(environ=dict(SETTINGS))["V5_VERIFY_MODE"] == "head"
    assert "export V5_VERIFY_MODE=head\n" in user_data()


def test_a_verify_mode_the_operator_set_reaches_the_node():
    """Control: full, when the operator asks for it (a small run, a suspect store), is what the node gets."""
    ud = user_data(V5_VERIFY_MODE="full")
    assert "export V5_VERIFY_MODE=full\n" in ud and "export V5_VERIFY_MODE=head\n" not in ud


def test_a_misspelt_verify_mode_holds():
    with pytest.raises(sl.Hold, match="V5_VERIFY_MODE"):
        sl.load_config(environ=dict(SETTINGS, V5_VERIFY_MODE="Head"))
