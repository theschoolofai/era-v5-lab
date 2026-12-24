"""The node supervisor: completion is what the store says, not what a process list or an exit code says (review FL-001, FL-003, FL-007, G2).

A stream_v1 worker that exits 0 has done only its own part: parts may still be under another worker's live claim, failed in this pass, or not yet
started. The outer script must therefore own the loop: start workers, wait for the workers IT started, reconcile the queue against the store
(done markers, claims, failed states), and start another round until every expected part has a done marker, or the time budget, a drain request
or the retry limit stops it. Every outcome is a durable status record. Only an empty `pending` set makes a pack COMPLETE.

  node_supervisor.py reconcile --queue Q --store S [--commit C]              exit 0 all parts done, 1 some pending, 2 usage or store error
  node_supervisor.py pack --pack P --queue Q --store S --status-file F --log-dir D [--start CMD] [--stop CMD] [--deadline-epoch T] ...
  node_supervisor.py summary --manifest M --region R --status-dir DIR --out F [--node N] [--trusted-sha256 S]

The start, stop and archive commands run with LOG_DIR set to --log-dir: the supervisor waits on the pid files start_workers.sh writes there. Each
round's worker logs (<log dir>/<worker id>.log) are moved to <log dir>/round-NNN/ after the round, before --archive runs, so an --archive
command copies the round-NNN/ folders. NNN counts on from the highest round-NNN already in the log folder, so a rerun, or the next pack's
supervisor in the same folder, does not overwrite earlier logs.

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


HEX64 = __import__("re").compile(r"[0-9a-f]{64}")


def marker_ok(marker, pid, commit):
    """A done marker counts only when it is THIS part's, names a winning attempt, a fingerprint and a complete inventory of output objects under that attempt (key, size, sha256), and, if a
    commit is required, was written by that code. A marker with only a matching commit (the earlier test) is not a done part."""
    if not isinstance(marker, dict) or marker.get("part") != pid:
        return False
    attempt, outs = marker.get("attempt"), marker.get("outputs")
    if not attempt or not HEX64.fullmatch(str(marker.get("fingerprint") or "")) or not isinstance(outs, list) or not outs:
        return False
    if len({o.get("key") for o in outs if isinstance(o, dict)}) != len(outs):
        return False
    for o in outs:
        if not (isinstance(o, dict) and str(o.get("key", "")).startswith(f"out/{pid}/{attempt}/") and isinstance(o.get("bytes"), int) and HEX64.fullmatch(str(o.get("sha256", "")))):
            return False
    if commit:
        got = marker.get("script_commit") or (marker.get("pins") or {}).get("script_commit")
        return got == commit
    return True


def snapshot(store, queue, commit=None, wall=time.time, cache=None):
    """The state of the queue's parts in the store. Cost: ONE listing each of done/, claims/ and state/, one read per NEW done marker (a validated marker is immutable and kept in `cache`),
    and one read of a claim or state record only for a part that is pending AND listed: a cold 32,606-part queue costs three listings, not 65,212 existence probes."""
    cache = cache if cache is not None else {}
    expected = [p["part"] for p in queue]
    done, failed, failed_at, held, other, owner = [], {}, {}, {}, [], {}
    mod = getattr(store, "version_map", None) or getattr(store, "modified_map", None)
    versions = {}
    if mod is not None:                                              # Data A review: requeue_stale deletes and replaces markers, so a cached "valid" is tied to the object identity (ETag or file identity) listed with it
        versions = {n[:-5]: t for n, t in mod("done/").items() if n.endswith(".json")}
        listed = set(versions)
    else:
        listed = {n[:-5] for n in store.names("done/") if n.endswith(".json")}
    claimed = {n[:-5] for n in store.names("claims/") if n.endswith(".json")}
    stated = {n[:-5] for n in store.names("state/") if n.endswith(".json")}
    for pid in expected:
        if pid in listed:
            if cache.get(pid) is not None and cache.get(pid) == versions.get(pid, True):
                done.append(pid)
                continue
            cache.pop(pid, None)
            try:
                if marker_ok(store.get_json(f"done/{pid}.json"), pid, commit):
                    cache[pid] = versions.get(pid, True)
                    done.append(pid)
                    continue
            except (OSError, ValueError, KeyError):
                pass
            other.append(pid)   # a marker that cannot be read, is incomplete or is another code's: the part is not done
            continue
        if pid in claimed:
            try:
                claim = store.get_json(f"claims/{pid}.json")
            except (OSError, ValueError):
                claim = None
            if claim and claim.get("status") == "claimed":   # not released, live or expired: whose it was (a killed worker's stays claimed)
                owner[pid] = {"worker": claim.get("worker"), "host": claim.get("host")}
            if claim and claim.get("status") == "claimed" and float(claim.get("expires", 0)) > wall():
                held[pid] = {"worker": claim.get("worker"), "expires": float(claim["expires"])}
        if pid in stated:
            try:
                st = store.get_json(f"state/{pid}.json")
            except (OSError, ValueError):
                st = None
            if st and st.get("status") == "failed":
                failed[pid] = str(st.get("error", ""))[:300]
                failed_at[pid] = st.get("updated")
    done_set = set(done)
    pending = [p for p in expected if p not in done_set]
    return {"expected": len(expected), "done": len(done), "pending": pending, "held": {p: held[p] for p in pending if p in held},
            "failed": {p: failed[p] for p in pending if p in failed}, "failed_at": {p: failed_at[p] for p in pending if p in failed}, "unusable_markers": other,
            "claimed_by": {p: owner[p] for p in pending if p in owner}}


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
        self.cache = {}
        self.no_result = {}   # part -> why it used an attempt with no failed state (its worker was killed); in this process only, the count is in attempts_file
        self.attempts_file = self.status_file.with_name(self.status_file.stem + ".attempts.json")    # attempts survive a supervisor restart (they were process-local)
        try:
            self.attempts = {k: int(v) for k, v in json.loads(self.attempts_file.read_text()).items()}
        except (OSError, ValueError):
            pass
        self.last_output = ""
        self.round_base = max((int(d.name[6:]) for d in self.log_dir.glob("round-*") if d.name[6:].isdigit()), default=0)   # earlier runs' rounds

    def _run(self, cmd):
        """Run a start, stop or archive command with LOG_DIR set to --log-dir, so start_workers.sh writes its pid files where this supervisor
        looks for them. The last lines of the output are kept: a failed start reports them instead of a bare exit code."""
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=dict(os.environ, LOG_DIR=str(self.log_dir)))
        lines = [x for x in (r.stdout + "\n" + r.stderr).splitlines() if x.strip()]
        self.last_output = " | ".join(lines[-5:])[-1000:]
        return r.returncode

    def log(self, msg, **kw):
        ev = dict(kw, at=self.wall(), pack=self.pack, round=self.round, msg=msg)
        self.events.append(ev)
        print(f"[supervisor] {self.pack} round {self.round}: {msg}", flush=True)

    def write(self, status, snap, reason=""):
        atomic_write(self.status_file, {
            "pack": self.pack, "status": status, "reason": reason, "round": self.round, "expected": snap["expected"], "done": snap["done"],
            "pending": snap["pending"], "held": snap["held"], "failed": self.failures(snap), "attempts": self.attempts,
            "terminal_failed": sorted(p for p, n in self.attempts.items() if n >= self.max_attempts and p in snap["pending"]),
            "resumable": status in (BUDGET_STOP, INCOMPLETE), "updated": self.wall(), "events": self.events[-50:]})

    def failures(self, snap):
        """Each pending part's last failure: the worker's failed state, else the kill this supervisor counted."""
        out = {p: self.no_result[p] for p in snap["pending"] if p in self.no_result}
        out.update(snap["failed"])
        return out

    def draining(self):
        return bool(self.drain_file and Path(self.drain_file).exists())

    def out_of_time(self):
        return self.deadline is not None and self.wall() >= self.deadline

    def wait_for_owned_workers(self, mine):
        """Wait for the workers THIS round started (their pid files), not for any process whose name matches."""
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
        snap = snapshot(self.store, self.queue, self.commit, self.wall, self.cache)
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
                why = self.failures(snap)
                return self.finish(FAILED, snap, f"{len(snap['pending'])} part(s) used {self.max_attempts} attempts: "
                                   + "; ".join(f"{p}: {why.get(p, 'no failure recorded')}" for p in snap["pending"][:5]))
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
                snap = snapshot(self.store, self.queue, self.commit, self.wall, self.cache)
                continue
            self.round += 1
            self.log(f"starting workers for {len(snap['pending'])} pending part(s)")
            self.last_output = ""
            rc = self.run_cmd(self.start_cmd)
            if rc != 0:
                said = self.last_output
                self.log(f"the start command failed with exit {rc}" + (f": {said}" if said else ""))
                self.run_cmd(self.stop_cmd)
                self.keep_round_logs()
                self.archive_logs()
                return self.finish(FAILED, snapshot(self.store, self.queue, self.commit, self.wall, self.cache),
                                   f"workers could not start (exit {rc})" + (f": {said}" if said else ""))
            mine = self.pids(self.log_dir)
            if not mine:   # nothing to wait for: the round would end at once and the stop command would kill workers that are running
                self.log(f"the start command exited 0 but left no pid file in {self.log_dir}")
                self.run_cmd(self.stop_cmd)
                self.keep_round_logs()
                self.archive_logs()
                return self.finish(FAILED, snapshot(self.store, self.queue, self.commit, self.wall, self.cache),
                                   f"workers could not be found: no pid file in --log-dir {self.log_dir} (a --start command must write its workers' pid files there; "
                                   "start_workers.sh does, through LOG_DIR)")
            exited = self.wait_for_owned_workers(mine)   # False: stopped for the deadline or a drain, not a try of any part
            self.run_cmd(self.stop_cmd)
            self.keep_round_logs()
            self.archive_logs()
            before, failed_before = set(snap["pending"]), snap["failed_at"]
            snap = snapshot(self.store, self.queue, self.commit, self.wall, self.cache)
            # A worker killed on a part (out of memory, SIGKILL) writes no failed state but leaves its claim: once every worker of the round has
            # exited on its own, a pending part still claimed by one of them was being worked on when it died, and that is one attempt too.
            # shortcut: the part the worker prefetched (claimed, downloaded, not started) is counted with it; the claim does not say which was running.
            # this node only: worker ids are $PREFIX-w<i> and PREFIX defaults to the short hostname, so two nodes can share an id; the claim names its host
            killed = {p for p, c in snap["claimed_by"].items() if c["worker"] in mine and c["host"] == stream_v1.HOST} if exited else set()
            # a failed state counts only if this round wrote it: one left from an earlier round (or an earlier run) is the same record, unchanged
            # (stream_v1 stamps every write with `updated`); a record with no `updated` counts every round, as before
            new_failed = {p for p, at in snap["failed_at"].items() if at is None or failed_before.get(p, ()) != at}
            for p in snap["pending"]:
                if p in before and (p in new_failed or p in killed):   # tried in this round and failed or killed: one attempt used, never two
                    if p in killed and p not in new_failed:
                        self.no_result[p] = "the worker exited without a result while the part was claimed (killed: out of memory or SIGKILL)"
                    else:
                        self.no_result.pop(p, None)
                    self.attempts[p] = self.attempts.get(p, 0) + 1
            atomic_write(self.attempts_file, self.attempts)
            self.write(INCOMPLETE, snap, "round ended")

    def keep_round_logs(self):
        """Move this round's worker logs (<worker id>.log) to <log dir>/round-NNN/: the next round starts the same worker ids and would overwrite them.
        NNN is this round's number after the highest round-NNN that was in the folder when this supervisor started (round_base)."""
        dest = self.log_dir / f"round-{self.round_base + self.round:03d}"
        logs = sorted(self.log_dir.glob("*.log"))
        for f in logs:
            dest.mkdir(parents=True, exist_ok=True)
            os.replace(f, dest / f.name)
        if logs:
            self.log(f"worker logs kept in {dest}")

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
