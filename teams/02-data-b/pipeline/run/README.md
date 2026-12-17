# Run glue: from queues to a finished store (and the SFT lane)

These scripts run the data run in order. They sit in the repo so a reader sees how the pieces are called. Each one reads pinned inputs and refuses on a mismatch.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `make_queues.sh` (calls `make_queue_one.sh`) | One sealed queue per queued pack in the caps file, 8 at a time, from the repository root of the pinned code. Output: `out/control/<pack>/` and `out/control.tgz`. |
| 2 | `split_control.py` | Splits the sealed queues between two regions by capacity. Writes two bundles and `SPLIT.csv`. |
| 3 | `check_control.py` | Checks every bundle: queue, admission sidecar and verify sample present, sha256 of the queue, one admission id per queue, unique claim files, valid file entries, no pack in two bundles. With `--caps`, every queued pack must be in one bundle. Exit 0 only when all checks pass. |
| 4 | workers (`../start_workers.sh`) | Read a queue part, clean, tokenize, write shards. |
| 5 | `finish_all.sh` (calls `finish_pack.sh`) | One pack at a time: sync that pack's folders from the store, run `finish_data_a.py` with the store readback, write a receipt, delete the local copy. `NO_S3_READBACK=1` is for rehearsals only. |
| 6 | `post_training_run.sh` | Runs the SFT lane (native route) for a list of set ids and writes parts and records. |

Tests: `cd teams/02-data-b/pipeline/run && python -m pytest test_check_control.py -q`.
