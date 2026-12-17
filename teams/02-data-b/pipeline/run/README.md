# Run glue: from queues to a finished store (and the post-training lane)

These scripts run the data run in order. They sit in the repo so a reader sees how the pieces are called. Each one reads pinned inputs and refuses on a mismatch. A run starts from ONE
frozen run manifest (`run_manifest.py`): the packs, their queues and admission digests, the file selection each cap allows, the identities of the code, dictionary, encoder, cleaner and
locked requirements, the worker envelope and the stage allocation (`../../registry/stage_allocation_10t.json`). Every later step is checked against it.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `make_queues.sh` (calls `make_queue_one.sh`, or `make_stream_queue.py` for the eight IndicCorpV2 packs) | One sealed queue per queued pack in the caps file, 8 at a time, from the repository root of the pinned code. With `MATERIALIZE=1` (default) each pack is cut to a finite selection of its files: fraction = min(1, cap / supply), files in list order, the crossing file kept whole; the selection is recorded in the sealed admission. Fails closed: a pack that is neither built nor deliberately excluded stops the build and no `control.tgz` is written. |
| 2 | `split_control.py` | Splits the sealed queues between two regions by capacity. Writes two bundles and `SPLIT.csv`. |
| 3 | `run_manifest.py compile` / `check_control.py` | Compiles the manifest from the two bundles (every pack needs its queue, sealed admission, verify sample and materialization record) and checks any bundle against it. An empty bundle, a missing pack, an unsealed admission, a stale queue or a pack in two bundles fails. |
| 4 | `verify_release.py` (on the node) | Checks the manifest, code, control and dictionary archives and the locked requirements against the pinned hashes before anything is extracted. |
| 5 | `access_check.py`, `node_supervisor.py`, workers (`../start_workers.sh`) | Access check per gated pack; the supervisor runs rounds over the pack's parts with leases, attempts and budget stops, and judges completion against the manifest. |
| 6 | `finish_fetch.py`, `finish_pack.sh`, `finish_all.sh` | Exact winning objects from the done markers, resumable hashed fetch, `finish_data_a.py`, a receipt per pack (production needs `s3_verified`), an aggregate release receipt. |
| 7 | `post_training_run.sh` (uses `teams/10-post-training/sft/post_plan.py`) | Checks the frozen post plan first (unknown, repeated, unpinned, refused or empty selections stop the run), converts each SFT set into a fingerprinted, resumable namespace, publishes committed parts then the manifest then the pointer, and ends with `POST_TRAINING_DONE` only when every required set is complete. |
| 8 | `d3_select.py` | D3 long-document selection from the committed catalog (`winning_plan.json`): verified shards, deterministic budgets and shortfalls, atomic publication. |

Tests: `cd teams/02-data-b/pipeline/run && python -m pytest -q`.
