# Launch (`launch/`): starting the whole stack, in order

Plain-words overview and the reasons behind it: [team briefing §3.7](../TEAM_BRIEFING.md#37-starting-the-cluster-operations).
Full step table: [team README](../README.md#starting-production-opslaunchsh).

| File | What |
|---|---|
| `launch.sh` | starts and checks everything in order; stops at the first failure; safe to run twice |
| `cluster.env.example` | what `launch.sh` needs: hosts, minimum healthy nodes, checkpoint store, run id (no secrets) |

## How it works, step by step

```text
cp launch/cluster.env.example /etc/v5/cluster.env   (edit hosts, store, run id)
launch/launch.sh            every step: do it (only if not already done) → check it → next, or STOP with the reason

 1 preflight   settings complete · every host reachable · the same code on every host
 2 munge       munged on every host · a credential from the controller decodes everywhere (one key, clocks ok)
 3 slurmdbd    accounting daemon up and answering
 4 dbbackup    dump the accounting database AND restore it into a scratch copy (a backup counts only then)
 5 slurmctld   primary and backup controller up (scontrol ping)
 6 accounts    slurm/setup_accounts.sh (QOS, team accounts, GPU shares, budgets) · main run may preempt
 7 slurmd      every GPU node registered (a node drained on purpose stays drained)
 8 health      health_check.py --mode full on every node at once · a failing node is drained ·
               fewer healthy nodes than V5_MIN_NODES → STOP
 9 services    alert watcher + eval-lag alarm (idle until V5_TEAM08_DIR and V5_CLICKHOUSE_URL are set) + hot-spare timer (controller) · spot watcher (every node)
10 store       ckpt.py probe-store: write, read, and a stale write refused · shared folders also need the lock check below
11 submit      main run submitted unless already queued · it claimed its epoch, restored and started
12 status      job_queue.py status
```

```bash
launch/launch.sh --list          # the steps
launch/launch.sh --dry-run       # what would run where; nothing changes
launch/launch.sh --from health   # continue after fixing a failed step
launch/launch.sh --only store    # one step
```

Hosts are reached through `V5_EXEC` (`ssh -o BatchMode=yes %h` by default; the Docker test uses
`docker exec -i slurm-docker-%h-1`). Secrets never sit in `cluster.env`: the database password is read on its host
from `/etc/v5/db.env`.

## Shared folder lock check

The controller's `probe-store` verifies conditional writes from one host. Before submitting a job
against a shared folder, verify that an exclusive lock held by one checkpoint writer blocks a writer
on a different node. Run this check using the trainer's user and mount namespace, on the actual
checkpoint mount. Repeat it after changes to the mounts or writer nodes. Mount options that keep
locks local can pass the controller probe and still break fencing across nodes.

On the first writer node, in a shell that will stay open:

```bash
: "${V5_REMOTE_ROOT:?Set V5_REMOTE_ROOT to the mounted checkpoint folder}"
probe=$(mktemp "${V5_REMOTE_ROOT%/}/.v5-flock-probe.XXXXXXXX") || exit 1
exec 9<>"$probe"
flock -n -x 9 || exit 1
printf 'Lock held on %s. Probe path: %s\n' "$(hostname)" "$probe"
```

While that shell holds the lock, use the reported path on each other writer node. If the mount paths
differ, use the corresponding path to that same file. Check that the hostname differs from the holder.

```bash
hostname
probe=/path/reported/by/first/node
test -f "$probe" || exit 1
rc=0
flock -n -x -E 75 "$probe" true || rc=$?
test "$rc" -eq 75 || { echo "Expected lock contention (75), got $rc" >&2; exit 1; }
```

Exit 75 is the expected contention result. Exit 0 while the first node holds the lock means the
nodes can lock independently. Any other result also fails this check. On the first node, release the
lock with `exec 9>&-`, then run `flock -n -x -E 75 "$probe" true` again on the other nodes. It must
now succeed. Remove the scratch file from the first node after all checks finish. Keep the results
with the launch log and do not submit if the check fails. For an S3 store, the conditional-write
probe is the applicable check.
