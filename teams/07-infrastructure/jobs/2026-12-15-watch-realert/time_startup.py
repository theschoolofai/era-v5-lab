"""Time the parts of one watcher round, and the start-up read-back of past alerts, on the same event folder.

    python3 -B time_startup.py <teams/07-infrastructure> <events folder> <alerts folder>

The alerts folder holds alert.fired events an earlier watcher wrote; they are added to the events, as in
v5-watch.service, where emit() writes them into the folder the watcher reads.
"""
import statistics
import sys
import time
from pathlib import Path

TEAM7, EVENTS, ALERTS = (Path(p).resolve() for p in sys.argv[1:4])
sys.path.insert(0, str(TEAM7 / "metrics"))
import watch  # noqa: E402

RUN, REPEATS = "v5main", 7


def timed(fn):
    out, ts = None, []
    for _ in range(REPEATS):
        s = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - s)
    return out, ts


ev, t_read = timed(lambda: watch.read_all(str(EVENTS)) + watch.read_all(str(ALERTS)))
_, t_compute = timed(lambda: watch.compute(watch.Run(ev, RUN, 600), 2, False, now=time.time()))
mine = []                                   # the service: V5_EVENTS_DIR is the --events folder
state, t_back = timed(lambda: watch.raised_before(ev + mine, RUN))

print(f"{len(ev):,} events, {sum(e.get('event') == 'alert.fired' for e in ev)} alert.fired; "
      f"read-back state: {sorted(state)}; median and fastest of {REPEATS}:")
for name, ts in (("each round: read_all", t_read), ("each round: compute", t_compute),
                 ("once at start: raised_before", t_back)):
    print(f"  {name:<30} {statistics.median(ts) * 1000:8.1f} ms  {min(ts) * 1000:8.1f} ms")
