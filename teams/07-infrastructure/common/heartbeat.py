"""Outside heartbeat (TSAI, review of #1080): the trainer touches a file after each step; the supervisor
(ckpt/supervisor.py --heartbeat-s) sends SIGKILL when the file is older than the limit.

The in-process step watchdog (Team 05's week2/watchdog.py) is a thread in the trainer, so it cannot see a stopped
process (SIGSTOP) or native code holding the GIL. This file is checked from outside the process, so it can.

    from common.heartbeat import beat
    ... after each optimizer step: beat()

A no-op unless the supervisor set V5_HEARTBEAT_FILE. One open + utime per step.
"""
import os


def beat() -> None:
    p = os.environ.get("V5_HEARTBEAT_FILE")
    if p:
        with open(p, "a"):
            os.utime(p)
