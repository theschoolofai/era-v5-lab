#!/usr/bin/env python3
"""test_worker_events.py - the worker's event lines for Team 8's worker_no_event alarm (All-CAP row 3): a `worker.alive`
line every WORKER_BEAT_S seconds while the run goes on, one `worker.done` when it stops idle, none when it fails, and
nothing at all without V5_EVENTS_DIR. The lines are checked against Team 7's common/events.py emit() and read back by
Team 8's r1_rules.WorkerSilenceMonitor. CPU only, a temporary folder. Run from this folder:
    python3 test_worker_events.py
"""
import importlib.util
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stream_v1 as sv  # noqa: E402
import test_stream_v1 as T  # noqa: E402

setUpModule, tearDownModule = T.setUpModule, T.tearDownModule

TEAMS = HERE.parent.parent
EVENTS_PY = TEAMS / "07-infrastructure" / "common" / "events.py"
RULES_PY = TEAMS / "08-monitoring" / "alarms" / "r1_rules.py"
NO_ENV = {"V5_EVENTS_DIR": "", "RUN_ID": "", "SLURM_JOB_ID": ""}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lines(folder):
    """Every event line in the folder, in file order."""
    out = []
    for p in sorted(Path(folder).glob("*.jsonl")):
        out += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return out


class WorkerEvent(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.events = self.tmp / "events"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_nothing_is_written_without_an_events_folder(self):
        with unittest.mock.patch.dict(os.environ, NO_ENV):
            self.assertIsNone(sv.worker_event("worker.alive", "w0"))
        self.assertFalse(self.events.exists())
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_the_line_is_team_7s_emit_line(self):
        env = {"V5_EVENTS_DIR": str(self.events), "RUN_ID": "data-r1", "SLURM_JOB_ID": "4242"}
        with unittest.mock.patch.dict(os.environ, env):
            rec = sv.worker_event("worker.alive", "w3")
        self.assertEqual(rec, {"schema": "v5-event/1", "time": rec["time"], "host": socket.gethostname(),
                               "run_id": "data-r1", "job_id": "4242", "event": "worker.alive", "worker": "w3"})
        self.assertRegex(rec["time"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual([p.name for p in self.events.iterdir()], [f"{socket.gethostname()}-{os.getpid()}.jsonl"])
        self.assertEqual(lines(self.events), [rec])
        if EVENTS_PY.is_file():   # the same keys, values and file as common/events.py emit(event, worker=...)
            ev = load(EVENTS_PY, "t07_events")
            other = self.tmp / "emit"
            with unittest.mock.patch.dict(os.environ, {**env, "V5_EVENTS_DIR": str(other)}):
                theirs = ev.emit("worker.alive", worker="w3")
            self.assertEqual({k: v for k, v in theirs.items() if k != "time"}, {k: v for k, v in rec.items() if k != "time"})
            self.assertEqual([p.name for p in other.iterdir()], [p.name for p in self.events.iterdir()])
            self.assertLess(abs(ev.parse_time(theirs["time"]) - ev.parse_time(rec["time"])), 60)

    def test_the_time_is_utc_with_milliseconds(self):
        with unittest.mock.patch.dict(os.environ, NO_ENV):
            rec = sv.worker_event("worker.alive", "w0", events_dir=self.events, wall=lambda: 1765600000.25)
        self.assertEqual(rec["time"], "2025-12-13T04:26:40.250Z")

    @unittest.skipUnless(RULES_PY.is_file(), "Team 8's r1_rules.py is not in this checkout")
    def test_team_8s_alarm_reads_the_lines(self):
        rules = load(RULES_PY, "t08_r1_rules")
        t0 = 1765600000.0
        with unittest.mock.patch.dict(os.environ, NO_ENV):
            sv.worker_event("worker.alive", "w0", events_dir=self.events, wall=lambda: t0)
            sv.worker_event("worker.alive", "w1", events_dir=self.events, wall=lambda: t0)
            sv.worker_event("worker.done", "w1", events_dir=self.events, wall=lambda: t0 + 5)
        m = rules.WorkerSilenceMonitor(600, ["w0", "w1"])
        for rec in lines(self.events):
            m.observe(rec)
        self.assertEqual(m.check(t0 + 599), [])
        hits = m.check(t0 + 600)   # w0 fell silent; w1 stopped idle and is no longer watched
        self.assertEqual([(h["rule"], h["worker"]) for h in hits], [("worker_no_event", "w0")])


class Beat(unittest.TestCase):
    def setUp(self):
        self.written, self.logs = [], []

    def write(self, event, worker):
        self.written.append((event, worker))

    def test_alive_at_the_start_and_then_every_interval_and_no_done_without_done(self):
        with sv.WorkerBeat("w0", every=0.05, log=self.logs.append, write=self.write) as b:
            self.assertEqual(self.written, [("worker.alive", "w0")])   # at once, not 60 s later
            time.sleep(0.3)
        n = len(self.written)
        self.assertGreaterEqual(n, 3)
        self.assertEqual(set(self.written), {("worker.alive", "w0")})   # a block that ends without done(): no worker.done
        self.assertFalse(b.thread.is_alive())
        time.sleep(0.12)
        self.assertEqual(len(self.written), n)   # the thread has stopped

    def test_done_stops_the_beats_then_writes_worker_done_once(self):
        with sv.WorkerBeat(7, every=0.02, log=self.logs.append, write=self.write) as b:
            time.sleep(0.1)
            b.done()
            n = len(self.written)
            time.sleep(0.08)
        self.assertEqual(self.written[-1], ("worker.done", "7"))
        self.assertEqual(len(self.written), n)   # no worker.alive after worker.done
        self.assertEqual([e for e, _ in self.written].count("worker.done"), 1)

    def test_a_failing_write_is_logged_and_the_beats_go_on(self):
        calls = []

        def bad(event, worker):
            calls.append(event)
            raise OSError("disk full")
        with sv.WorkerBeat("w0", every=0.02, log=self.logs.append, write=bad) as b:
            time.sleep(0.15)
            self.assertTrue(b.thread.is_alive())
        self.assertGreaterEqual(len(calls), 3)
        self.assertIn("worker events: could not write worker.alive: disk full", self.logs)

    def test_a_failing_log_does_not_end_the_beats(self):
        def bad_log(msg):
            raise RuntimeError("log closed")

        def bad(event, worker):
            raise OSError("disk full")
        with sv.WorkerBeat("w0", every=0.02, log=bad_log, write=bad) as b:
            time.sleep(0.08)
            self.assertTrue(b.thread.is_alive())

    def test_the_default_interval_is_well_inside_the_alarm_limit(self):
        self.assertEqual(sv.WORKER_BEAT_S, 60)
        self.assertEqual(sv.WorkerBeat("w0").every, 60)
        if RULES_PY.is_file():
            rules = load(RULES_PY, "t08_r1_rules")
            self.assertLessEqual(sv.WORKER_BEAT_S * 5, rules.SILENT_S)


class RunEvents(T.Base):
    """The run's own lines: worker.alive from the start, worker.done only when it stops idle."""

    def setUp(self):
        super().setUp()
        self.ev = self.tmp / "events"

    def test_a_run_that_stops_idle_ends_with_worker_done(self):
        with unittest.mock.patch.dict(os.environ, {**NO_ENV, "V5_EVENTS_DIR": str(self.ev)}):
            c = self.run_once(worker_id="w0")
        self.assertEqual(c["done"], 3)
        recs = lines(self.ev)
        self.assertEqual([r["event"] for r in recs][0], "worker.alive")
        self.assertEqual([r["event"] for r in recs][-1], "worker.done")
        self.assertEqual([r["event"] for r in recs].count("worker.done"), 1)
        self.assertEqual({r["worker"] for r in recs}, {"w0"})

    def test_the_default_worker_id_is_the_claims_worker_id(self):
        with unittest.mock.patch.dict(os.environ, {**NO_ENV, "V5_EVENTS_DIR": str(self.ev)}):
            self.run_once()
        wid = (self.work / ".worker-id").read_text(encoding="utf-8").strip()
        self.assertEqual({r["worker"] for r in lines(self.ev)}, {wid})

    def test_on_idle_runs_after_worker_done(self):
        seen = []
        real = sv.subprocess.run

        def fake(cmd, *a, **kw):
            if cmd != ["shutdown", "-h", "now"]:
                return real(cmd, *a, **kw)
            seen.append([r["event"] for r in lines(self.ev)])   # the events written when --on-idle runs
            return real(["true"])
        with unittest.mock.patch.dict(os.environ, {**NO_ENV, "V5_EVENTS_DIR": str(self.ev)}), \
                unittest.mock.patch.object(sv.subprocess, "run", fake):
            self.run_once(worker_id="w0", on_idle="shutdown -h now")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][-1], "worker.done")

    def test_a_run_that_dies_writes_no_worker_done(self):
        third = self.parts[2]["part"]

        def killer(url, dest):
            if third in url:
                raise KeyboardInterrupt
            sv.fetch(url, dest)
        with unittest.mock.patch.dict(os.environ, {**NO_ENV, "V5_EVENTS_DIR": str(self.ev)}):
            with self.assertRaises(KeyboardInterrupt):
                self.run_once(worker_id="w0", fetcher=killer)
        events = [r["event"] for r in lines(self.ev)]
        self.assertIn("worker.alive", events)
        self.assertNotIn("worker.done", events)   # silent from here: Team 8's alarm pages after 600 s

    def test_a_run_writes_nothing_without_an_events_folder(self):
        calls, real = [], sv.worker_event

        def spy(event, worker, *a, **kw):   # every event the run asks for, and what was written for it
            rec = real(event, worker, *a, **kw)
            calls.append((event, rec))
            return rec
        with unittest.mock.patch.dict(os.environ, NO_ENV), unittest.mock.patch.object(sv, "worker_event", spy):
            self.run_once(worker_id="w0")
        self.assertEqual([e for e, _ in calls][0], "worker.alive")   # the run did ask for its events ...
        self.assertEqual([e for e, _ in calls][-1], "worker.done")
        self.assertEqual({rec for _, rec in calls}, {None})          # ... and none was written anywhere
        self.assertFalse(self.ev.exists())


if __name__ == "__main__":
    unittest.main()
