"""The node supervisor: completion is what the store says, not what a process list or an exit code says (review FL-001, FL-003, FL-007, G2).

A stream_v1 worker that exits 0 has done only its own part: parts may still be under another worker's live claim, failed in this pass, or not yet
started. The outer script must therefore own the loop: start workers, wait for the workers IT started, reconcile the queue against the store
(done markers, claims, failed states), and start another round until every expected part has a done marker, or the time budget, a drain request
or the retry limit stops it. Every outcome is a durable status record. Only an empty `pending` set makes a pack COMPLETE.

  node_supervisor.py reconcile --queue Q --store S [--commit C]              exit 0 all parts done, 1 some pending, 2 usage or store error
  node_supervisor.py pack --pack P --queue Q --store S --status-file F --log-dir D [--start CMD] [--stop CMD] [--deadline-epoch T] ...
  node_supervisor.py summary --manifest M --region R --status-dir DIR --out F [--node N] [--trusted-sha256 S]

Status values of a pack: COMPLETE, BUDGET_STOP (time, or a drain request: resumable, lists the unfinished parts), FAILED (a part used its attempts, or workers could
not start), INCOMPLETE (the round limit). Exit codes of `pack`: 0 COMPLETE, 3 BUDGET_STOP, 4 FAILED or INCOMPLETE, 2 usage.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import stream_v1  # noqa: E402

COMPLETE, BUDGET_STOP, FAILED, INCOMPLETE = "COMPLETE", "BUDGET_STOP", "FAILED", "INCOMPLETE"
EXIT = {COMPLETE: 0, BUDGET_STOP: 3, FAILED: 4, INCOMPLETE: 4}


def atomic_write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def marker_ok(marker, pid, commit):
    """A done marker counts when it is this part's and, if a commit is required, was written by that code."""
    if not isinstance(marker, dict):
        return False
    if marker.get("part") not in (None, pid):
        return False
    if commit:
        got = marker.get("script_commit") or (marker.get("pins") or {}).get("script_commit")
        return got == commit
    return True


def snapshot(store, queue, commit=None, wall=time.time):
    """The state of the queue's parts in the store, from one listing of done/ and, for the rest, their claim and state records."""
    expected = [p["part"] for p in queue]
    done, failed, held, other = [], {}, {}, []
    listed = {n[:-5] for n in store.names("done/") if n.endswith(".json")}
    for pid in expected:
        if pid in listed:
            try:
                if marker_ok(store.get_json(f"done/{pid}.json"), pid, commit):
                    done.append(pid)
                    continue
            except (OSError, ValueError, KeyError):
                pass
            other.append(pid)   # a marker that cannot be read or is another code's: the part is not done
            continue
        try:
            claim = store.get_json(f"claims/{pid}.json") if store.exists(f"claims/{pid}.json") else None
        except (OSError, ValueError):
            claim = None
        if claim and claim.get("status") == "claimed" and float(claim.get("expires", 0)) > wall():
            held[pid] = {"worker": claim.get("worker"), "expires": float(claim["expires"])}
        try:
            st = store.get_json(f"state/{pid}.json") if store.exists(f"state/{pid}.json") else None
        except (OSError, ValueError):
            st = None
        if st and st.get("status") == "failed":
            failed[pid] = str(st.get("error", ""))[:300]
    pending = [p for p in expected if p not in set(done)]
    return {"expected": len(expected), "done": len(done), "pending": pending, "held": {p: held[p] for p in pending if p in held},
            "failed": {p: failed[p] for p in pending if p in failed}, "unusable_markers": other}


def owned_pids(log_dir):
    out = {}
    for f in sorted(Path(log_dir).glob("*.pid")):
        try:
            out[f.stem] = int(f.read_text().strip())
        except (OSError, ValueError):
            continue
    return out


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:   # a zombie is not running
        st = Path(f"/proc/{pid}/stat").read_text()
        return st.rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


class Supervisor:
    def __init__(self, pack, queue_path, store, status_file, log_dir, start, stop, commit=None, deadline=None, max_rounds=20, max_attempts=3,
                 poll=20.0, claim_grace=5.0, max_claim_wait=1800.0, drain_file=None, archive=None, wall=time.time, sleep=time.sleep, run_cmd=None, pids=owned_pids, is_alive=alive):
        self.pack, self.queue, self.store, self.status_file, self.log_dir = pack, stream_v1.read_queue(queue_path), store, Path(status_file), Path(log_dir)
        self.start_cmd, self.stop_cmd, self.commit, self.deadline = start, stop, commit, deadline
        self.max_rounds, self.max_attempts, self.poll, self.claim_grace, self.max_claim_wait = max_rounds, max_attempts, poll, claim_grace, max_claim_wait
        self.drain_file, self.archive = drain_file, archive
        self.wall, self.sleep, self.pids, self.is_alive = wall, sleep, pids, is_alive
        self.run_cmd = run_cmd or self._run
        self.attempts, self.events, self.round = {}, [], 0

    @staticmethod
    def _run(cmd):
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).returncode

    def log(self, msg, **kw):
        ev = dict(kw, at=self.wall(), pack=self.pack, round=self.round, msg=msg)
        self.events.append(ev)
        print(f"[supervisor] {self.pack} round {self.round}: {msg}", flush=True)

    def write(self, status, snap, reason=""):
        atomic_write(self.status_file, {
            "pack": self.pack, "status": status, "reason": reason, "round": self.round, "expected": snap["expected"], "done": snap["done"],
            "pending": snap["pending"], "held": snap["held"], "failed": snap["failed"], "attempts": self.attempts,
            "terminal_failed": sorted(p for p, n in self.attempts.items() if n >= self.max_attempts and p in snap["pending"]),
            "resumable": status in (BUDGET_STOP, INCOMPLETE), "updated": self.wall(), "events": self.events[-50:]})

    def draining(self):
        return bool(self.drain_file and Path(self.drain_file).exists())

    def out_of_time(self):
        return self.deadline is not None and self.wall() >= self.deadline

    def wait_for_owned_workers(self):
        """Wait for the workers THIS round started (their pid files), not for any process whose name matches."""
        mine = self.pids(self.log_dir)
        while any(self.is_alive(p) for p in mine.values()):
            if self.out_of_time() or self.draining():
                return False
            self.sleep(self.poll)
        return True

    def finish(self, status, snap, reason):
        self.write(status, snap, reason)
        self.log(f"{status}: {reason}; done {snap['done']} of {snap['expected']}, pending {len(snap['pending'])}")
        return status

    def run(self):
        snap = snapshot(self.store, self.queue, self.commit, self.wall)
        waits = 0
        while True:
            if not snap["pending"]:
                return self.finish(COMPLETE, snap, "every expected part has a done marker")
            if self.draining():
                return self.finish(BUDGET_STOP, snap, "drain requested")
            if self.out_of_time():
                return self.finish(BUDGET_STOP, snap, "the time budget of the node is used")
            live_failed = [p for p in snap["pending"] if self.attempts.get(p, 0) < self.max_attempts]
            if not live_failed:
                return self.finish(FAILED, snap, f"{len(snap['pending'])} part(s) used {self.max_attempts} attempts")
            if self.round >= self.max_rounds:
                return self.finish(INCOMPLETE, snap, f"the round limit {self.max_rounds} is reached")
            only_held = all(p in snap["held"] for p in snap["pending"])
            if only_held and waits >= 500:
                return self.finish(INCOMPLETE, snap, "waited 500 times for claims of other workers")
            if only_held:   # every unfinished part is under a live claim of another worker: wait for the claim to end or the part to finish
                wake = min(h["expires"] for h in snap["held"].values()) + self.claim_grace
                wait = max(0.0, min(wake - self.wall(), self.max_claim_wait))
                self.write(INCOMPLETE, snap, f"waiting {wait:.0f} s for a live claim of another worker")
                self.log(f"{len(snap['held'])} part(s) are under a live claim of another worker; waiting {wait:.0f} s")
                if self.deadline is not None and self.wall() + wait >= self.deadline:
                    return self.finish(BUDGET_STOP, snap, "the claims would outlast the time budget")
                waits += 1
                self.sleep(wait)
                snap = snapshot(self.store, self.queue, self.commit, self.wall)
                continue
            self.round += 1
            self.log(f"starting workers for {len(snap['pending'])} pending part(s)")
            rc = self.run_cmd(self.start_cmd)
            if rc != 0:
                self.log(f"the start command failed with exit {rc}")
                self.run_cmd(self.stop_cmd)
                self.archive_logs()
                return self.finish(FAILED, snapshot(self.store, self.queue, self.commit, self.wall), f"workers could not start (exit {rc})")
            self.wait_for_owned_workers()
            self.run_cmd(self.stop_cmd)
            self.archive_logs()
            before = set(snap["pending"])
            snap = snapshot(self.store, self.queue, self.commit, self.wall)
            for p in snap["pending"]:
                if p in before and p in snap["failed"]:   # tried in this round and failed: one attempt used
                    self.attempts[p] = self.attempts.get(p, 0) + 1
            self.write(INCOMPLETE, snap, "round ended")

    def archive_logs(self):
        if self.archive:
            self.run_cmd(self.archive)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reconcile")
    r.add_argument("--queue", required=True)
    r.add_argument("--store", required=True)
    r.add_argument("--commit")
    r.add_argument("--json")
    p = sub.add_parser("pack")
    p.add_argument("--pack", required=True)
    p.add_argument("--queue", required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--status-file", required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--start", default="bash teams/02-data-b/pipeline/start_workers.sh start ${WORKERS:?}")
    p.add_argument("--stop", default="bash teams/02-data-b/pipeline/start_workers.sh stop")
    p.add_argument("--archive")
    p.add_argument("--commit")
    p.add_argument("--deadline-epoch", type=float)
    p.add_argument("--max-rounds", type=int, default=20)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--poll", type=float, default=20)
    p.add_argument("--drain-file")
    s = sub.add_parser("summary")
    s.add_argument("--manifest", required=True)
    s.add_argument("--trusted-sha256")
    s.add_argument("--region", required=True)
    s.add_argument("--status-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--node", default="")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "reconcile":
            snap = snapshot(stream_v1.open_store(a.store), stream_v1.read_queue(a.queue), a.commit)
            if a.json:
                atomic_write(a.json, snap)
            print(f"{snap['done']} of {snap['expected']} parts have a done marker; pending {len(snap['pending'])}, held by another worker {len(snap['held'])}, failed {len(snap['failed'])}")
            return 0 if not snap["pending"] else 1
        if a.cmd == "pack":
            sup = Supervisor(a.pack, a.queue, stream_v1.open_store(a.store), a.status_file, a.log_dir, a.start, a.stop, a.commit, a.deadline_epoch,
                             a.max_rounds, a.max_attempts, a.poll, drain_file=a.drain_file, archive=a.archive)
            return EXIT[sup.run()]
        return summary(a)
    except (stream_v1.QueueRefused, OSError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


def summary(a):
    """The node's result against the MANIFEST: every pack of this region must have a COMPLETE status. A missing status file is an unfinished pack."""
    import run_manifest as rm
    m = rm.load(a.manifest, a.trusted_sha256)
    want = sorted(p for p, v in m["packs"].items() if v["region"] == a.region)
    result, bad = {}, []
    for p in want:
        f = Path(a.status_dir) / f"{p}.json"
        try:
            st = json.loads(f.read_text(encoding="utf-8"))
            status = st["status"] if st.get("pack") == p and st.get("expected") == m["packs"][p]["parts"] else "MISMATCH"
        except (OSError, ValueError, KeyError):
            status = "MISSING"
        result[p] = status
        if status != COMPLETE:
            bad.append(p)
    out = {"manifest_digest": m["digest"], "run_id": m["run_id"], "region": a.region, "node": a.node, "packs": result, "not_complete": bad,
           "status": COMPLETE if not bad else INCOMPLETE, "at": time.time()}
    atomic_write(a.out, out)
    print(f"NODE_{'DONE' if not bad else 'INCOMPLETE'} packs {len(want)} not complete {len(bad)}" + (f": {', '.join(bad[:10])}" if bad else ""))
    return 0 if not bad else 4


if __name__ == "__main__":
    raise SystemExit(main())
