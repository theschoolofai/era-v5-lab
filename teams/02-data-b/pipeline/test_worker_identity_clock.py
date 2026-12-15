"""Run-start finding from the first dry run on a Linux box: the worker's start identity must not move when the clock is corrected.

`ps -o lstart` turns the kernel's start tick count into a wall-clock time, so an NTP step changed it by seconds; start_workers.sh stop then called the worker
"not the recorded worker", did not signal it, and the wrapper refused to verify the store ("the worker did not stop"). The identity is now the tick count
(/proc/PID/stat field 22) where /proc exists."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
pytestmark = pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc (Linux)")


def bash(script, env=None):
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=60)


def test_the_identity_is_the_start_ticks_and_does_not_read_ps(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "ps").write_text("#!/bin/bash\ndate +%N\n")           # a ps whose answer differs on every call, like lstart across a clock step
    (fake / "ps").chmod(0o755)
    out = bash(f'source "{HERE}/worker_launch.sh"; sleep 30 & p=$!; a=$(proc_start_id $p); sleep 0.2; b=$(proc_start_id $p); kill $p; echo "$a|$b"',
               env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"})
    a, b = out.stdout.strip().split("|")
    assert a == b and a.startswith("ticks:") and a[6:].isdigit(), out


def test_a_gated_worker_is_found_by_stop_even_when_ps_start_time_moves(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "ps").write_text("#!/bin/bash\nfor a in \"$@\"; do case $a in lstart=) date +%N; exit 0;; esac; done\nexec /bin/ps \"$@\"\n")
    (fake / "ps").chmod(0o755)
    logd = tmp_path / "logs"
    logd.mkdir()
    script = textwrap.dedent(f'''
        source "{HERE}/worker_launch.sh"
        launch_gated "{logd}" w1 "{logd}/w1.log" sleep 30
        want=$(cat "{logd}/w1.pid.start"); have=$(proc_start_id "$(cat {logd}/w1.pid)")
        kill "$(cat {logd}/w1.pid)"; echo "$want|$have"
    ''')
    out = bash(script, env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"})
    want, have = out.stdout.strip().splitlines()[-1].split("|")
    assert want == have and want.startswith("ticks:"), out
