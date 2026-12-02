"""Outside heartbeat (TSAI, review of #1080): each rank touches its own file after each step; the supervisor
(ckpt/supervisor.py --heartbeat-s) SIGKILLs the whole trainer process tree when any rank's file is older than the
limit.

The in-process step watchdog (Team 05's week2/watchdog.py) is a thread in the trainer, so it cannot see a stopped
process (SIGSTOP) or native code holding the GIL. These files are checked from outside the process, so it can.

    from common.heartbeat import beat
    ... after each optimizer step (next to watchdog.arm()): beat()
    ... after the last step, before the final save and wait(): beat(final=True)

One file per rank (<V5_HEARTBEAT_FILE>.rank<RANK>), so a healthy rank's beats cannot hide a stopped one.
final=True writes "final": the supervisor stops watching that rank, so a slow final upload is not killed as a hang.
A no-op unless the supervisor set V5_HEARTBEAT_FILE. One open + utime per step.
"""
import os


def beat(final: bool = False) -> None:
    base = os.environ.get("V5_HEARTBEAT_FILE")
    if not base:
        return
    p = f"{base}.rank{os.environ.get('RANK', '0')}"
    with open(p, "w" if final else "a") as f:
        if final:
            f.write("final")
    os.utime(p)
