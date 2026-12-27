# Data A runbook: the streamed production run

Data A's steps of a streamed production run, in order: what to run, what it needs, what it writes, and the check before
moving on. Team 2's and the workers' steps are referenced, not repeated. Every value written `$LIKE_THIS` is a variable
TSAI fills in at run time (TSAI's rule: stage values are variables, no defaults in code). Commands run from the
repository root.

**The run's procedure is `teams/02-data-b/pipeline/run/README.md` (#2343).** Steps 1 to 3 here are its steps 1 to 5, and
steps 4 to 8 its step 6, the finish, which runs one pack at a time. The run ends with every pack accepted and the release
record (step 8). The training hand-over (step 9) needs a release-wide view, and where that view is made is TSAI's to decide.

**Shard check against the cleaned data (TSAI on #1546, 7 Dec):** the production stages keep one cleaned part per pack,
chosen by a fixed rule (the first part by id), `verify_shards.py --final` runs on that sample, and the choice and the
result are written in the receipt (steps 2, 3 and 8).

## Variables

| Variable | What | Example / where it comes from |
|---|---|---|
| `$RUN_DIR` | the run folder `run_pipeline.py` writes from `prepare_run.py`'s `run.json` (holds `cfg/clean.json`, `pipeline_manifest.json`); not `RUN`, which `start_workers.sh` refuses since #2343 | `out/pipeline/<run id>` |
| `$BUNDLE`, `$INPUT_ROOT`, `$RUN_ID` | for a new run of record only (step 1): the inventory bundle under `out/` that the job's `build_inventory.py` made (`input_manifest.json`, `expected_inventory.json`; `prepare_run.py` writes `run.json` into it), the root of the raw parts it names (read only), and the run's label | the job folder; `RUN_ID` is also what `verify_release.py env` exports |
| `$CODE_ROOT` | the extracted code archive on the node: the repository root the commands run from | the node (`run/README.md`, step 4) |
| `$QUEUE` | one pack's queue | `$CONTROL/<pack>/queue.jsonl`, from step 2 |
| `$S3_STORE` | the store the workers upload to: one region and class | `s3://<bucket>/<prefix>/<run id>/corpus/shared`, or `/corpus/private` for the tsai-only packs (`finish_all.sh` refuses any other ending) |
| `$STORE` | in the finish, one pack's copy of its winning objects (`done/`, `out/`), fetched into `$WORK/<pack>` | step 4 |
| `$PINS` | the run's pins, JSON `{pin: value}`: `finish_pack.sh` writes each pack's `expect_pins.json` from `teams/02-data-b/pipeline/pins_v1.json` with `script_commit`, the code the nodes ran | step 4 |
| `$RUN_OF_RECORD` | the pinned run of record (its `cfg/clean.json` gives the cleaner pins): `teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record` | `verify_release.py env --file $MANIFEST --region $REGION` |
| `$R2B_CONFIG`, `$R2B_OUT` | R2b's config and output folder (MinHash on only): `finish_pack.sh` writes the config per pack, from `teams/01-data-a/jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json` | steps 6 and 7 |
| `$TOKENIZER`, `$TOKENIZER_SHA256`, `$VOCAB_SIZE`, `$EOS_ID`, `$SPECIAL_START`, `$SPECIAL_END` | the shard tokenizer's values | p1536 (`--tokenizer`) |
| `$DICT_DIR`, `$ENCODER_BINARY`, `$THREADS`, `$BYTE_TABLE_DIR`, `$BYTE_TABLE_SHA256`, `$DICTIONARY_SHA256` | dictionary mode (#1540, #1566): the top-1M dictionary folder, the `supertok_enc` binary, its threads, the plain byte table folder and its pin; `--tokenizer-sha256` is then the dictionary's sha256 | indic3, as `stages_top1m.json` passes them (V = 1,287,967, EOS 130,822, specials 130,725 to 131,072, 12 forced rows from 1,131,072, placeholders in `$DICT_DIR/MANIFEST.json`) |
| `$FORCED_ROWS`, `$FORCED_START`, `$FORCED_PLACEHOLDERS` | the forced placeholder rows (#1522) | indic3: 12, 1131072, the dictionary's `spec.json` or `MANIFEST.json`; p1536: leave all three out |
| `$PACK_TABLE` | the pack metadata table | `teams/01-data-a/shards/pack_table.json` (`finish_pack.sh`) |
| `$SAMPLE` | the verify sample: one part per pack whose cleaned part is kept | `$CONTROL/<pack>/verify_sample.json`, made with the queue in step 2; `VERIFY_SAMPLE` for `start_workers.sh` |
| `$LINEAGE_PACKS` | the packs whose shards stage runs the writer with `--require-lineage`, space-separated (their converters write lineage) | `LINEAGE_PACKS=$(grep -l -- --require-lineage teams/02-data-b/pipeline/stages_packs/stages_top1m_*.json \| sed -E 's\|.*/stages_top1m_(.*)\.json$\|\1\|' \| tr '\n' ' ')`: 58 of the 87 on 24 Dec |
| `$MANIFEST`, `$MANIFEST_SHA256` | the frozen run manifest (`run_manifest.py`) and its trusted pin | TSAI's release record |
| `$PY` | the Python that runs the finish: one where Team 6's loader imports, which until #2274 merges is the trainer environment (torch). The CPU worker requirements have no torch | the node |
| `$REGION`, `$CLASS`, `$CONTROL`, `$WORK`, `$RECEIPTS`, `$FLEET_SPEC` | the store's region (`east`, `west`) and class (`shared`, or `tsai-only` for a `/corpus/private` store), the folder of its extracted control bundle (`<pack>/queue.jsonl`, `<pack>/verify_sample.json`), the finish's scratch folder, its kept receipts folder, and the frozen fleet spec of a managed run | the node, per store |
| `$CHECKS` | one pack's finish folder, `$RECEIPTS/<pack>/finish`: the receipt, each step's report and log | step 4 |
| `$RELEASE` | the release record that `finish_fetch.py release` writes | step 8 |
| `$RECEIPTS_EAST`, `$RECEIPTS_WEST` | the `$RECEIPTS` folder of the east and of the west store, where each store's `finish_all.sh` wrote `FINISH_RESULT_<region>_<class>.json`; one per store of the run (a `tsai-only` store adds its own) | step 8 |
| `$PACK_RECEIPTS` | every accepted pack's receipts folder, `<that store's $RECEIPTS>/<pack>` (its `ACCEPTED.json` and `d3_catalog.json`), one for each pack of `$RELEASE`'s `pack_receipts` | built by the first line of step 9's script |
| `$V5_TRAIN_ARGS_FILE` | Team 5's main-run argument file, one `--option=value` per line, that `teams/07-infrastructure/slurm/mainrun.sbatch` reads | Team 5 and Team 7 (`teams/07-infrastructure/docs/mainrun_command_checklist.md`, C2) |
| `$TRAIN_STORE`, `$VIEW`, `$LEAK_OUT` | the lasting copy of the store (`done/`, `out/`) that the release-wide view is frozen from, the view folder, and the leak check's output folder | where TSAI decides (step 9) |

## 0. Before the run: everything pinned

- Cleaner: cleaner v1.5, the pin in `pins_v1.json`. The run of record
  `teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record` keeps its v1.4 folder name, pins v1.5 (#1590) and
  has `"minhash": false` (#1582). The run manifest records both (`cleaner_sha256`, `clean_config_sha256`).
- Tokenizer, dictionary and encoder: the shards stage's values above, which the run manifest also records (its
  `dictionary_sha256`, `encoder_sha256` and `byte_table_sha256`).
- Stages file: one per pack, `teams/02-data-b/pipeline/stages_packs/stages_top1m_<pack>.json`, made by `make_pack_stages.py` from the
  converter table and `stages_top1m_v14.json` (#1534: every tokenizer value is a placeholder; #1546: its last stage,
  `keep_sample`, keeps one cleaned part per pack, the first part by id).
- Caps file: `teams/02-data-b/supply/source_list_v1_caps_10t.csv`, with the packs this run does not build listed in
  `teams/02-data-b/supply/run_exclusions_10t.tsv` (`run/README.md`, "Deliberate exclusions").

## 1. The run of record (Team 1, pinned)

The production run prepares no run folder: the stages and the finish name the pinned run of record above. Its
`cfg/clean.json` gives the cleaner and its settings, and its `pipeline_manifest.json` the shard values. It is
`start_workers.sh`'s default `RUN_OF_RECORD`, and the one `verify_release.py env --file $MANIFEST --region $REGION`
exports. On each node, `verify_release.py config --file $MANIFEST --root $CODE_ROOT` checks that its `cfg/clean.json` is
the manifest's `clean_config_sha256`, and `verify_release.py stages --file $MANIFEST --root $CODE_ROOT --region $REGION`
renders every stage file of the region and checks its cleaner configuration.
**Check:** both pass (step 3).

A new run of record (not this run) is made with `prepare_run.py`:
```bash
python -I teams/01-data-a/pipeline/prepare_run.py --bundle $BUNDLE --input-root $INPUT_ROOT \
    --tokenizer $TOKENIZER --run-id $RUN_ID [--require-url-source] [--text-hash]
```
It writes the run config `$BUNDLE/run.json`, and the sizing gate's `run_clean.json` and `run_production.json`, after it has
checked the tokenizer file against its values. `run_pipeline.py --config $BUNDLE/run.json` then writes `$RUN_DIR`, with
`cfg/clean.json` (pinned cleaner, input manifest) and `pipeline_manifest.json` (the tokenizer values).

## 2. Queues, verify samples and the run manifest (Team 2 and TSAI)

`teams/02-data-b/pipeline/run/README.md`, steps 1 to 3:
- `make_queues.sh` builds one sealed queue per queued pack of the caps file, 8 at a time, with `EXCLUDE_FILE` set to the
  exclusions file. It runs `make_queue_one.sh` for each pack: `second_pack_queue.sh` for a pack of files,
  `make_stream_queue.py` for the eight IndicCorpV2 stream packs. Each pack gets its queue, the sealed admission sidecar
  `<queue>.admission.json` (a worker refuses a queue line that is not in it) and its verify sample. A queued pack that is
  neither built nor excluded stops the build.
- `split_control.py` splits the queues between the two regions, `run_manifest.py compile` makes the frozen run
  manifest from the two bundles, and `check_control.py` checks each bundle against it.

The verify sample is Team 1's rule (TSAI on #1546, 7 Dec): one part per pack, the first part by id, the only parts whose
cleaned output is kept, for step 8's `verify_shards.py --final`. Both queue builders make it with
`teams/01-data-a/pipeline/verify_sample.py` (`plan`, then `check`), as `verify_sample.json` next to the queue:
```bash
python -I teams/01-data-a/pipeline/verify_sample.py plan --queue $QUEUE --out $SAMPLE
```
The manifest needs every pack's verify sample, each worker gets it as `VERIFY_SAMPLE=$SAMPLE` (`start_workers.sh`
checks it is this queue's sample and fills the stages file's `<VERIFY_SAMPLE>` with it), and the finish checks it again (`run_manifest.py queue-ok`, then
`finish_data_a.py`: still the rule's choice for the queue).
**Check:** `make_queues.sh` ends with `QUEUES_COMPLETE`, and `check_control.py` passes for both bundles.

## 3. Stream the parts (workers; TSAI / Team 7)

On each node, `verify_release.py` checks the manifest, the code, control and dictionary archives, the locked
requirements, the cleaner configuration and the stage files before anything fetched is extracted or run (`run/README.md`,
step 4). Then `access_check.py`, `node_supervisor.py` and the workers (`teams/02-data-b/pipeline/start_workers.sh`), step 5.
A start takes one pack's queue (`QUEUE`) and the run's store (`STORE`, `$S3_STORE`), and each worker runs `stream_v1.py run`
on that queue. Per part: part (the converter), clean
(no MinHash signatures: the run of record has `"minhash": false`), then shards (`run_shards.py --no-f2` with the
tokenizer values), then `keep_sample` (`verify_sample.py keep`: the shards output passed on unchanged, plus, for a sampled
part only, the Parquet the shards stage read as `final_sample/`; its `--final` is that stage's input folder,
`{in}/../01-clean` in the production stages files), upload (`*.parquet` and `*.dump.md` included), and the `done/` marker
last. Every worker's `run_shards.py` runs `verify_shards.py` on its part's shards against its cleaned part before the
upload. Nothing for Data A to run here.

## 4. The finish, one pack at a time (TSAI's run glue; Team 1's finisher)

Since #2343 the finish runs per pack, on a scratch copy of that pack's winning objects only: the store is not copied down
whole, and no config is written by hand. `teams/02-data-b/pipeline/run/finish_all.sh` finishes every pack of one store (one
region and class) that the run manifest names (`teams/02-data-b/pipeline/run/README.md`, step 6), on the node, after
`eval "$(python -I teams/02-data-b/pipeline/run/verify_release.py env --file $MANIFEST --region $REGION)"` has exported
`SCRIPT_COMMIT`, `BYTE_TABLE_SHA256` and the run's other pins:

```bash
env PY=$PY DICT_DIR=$DICT_DIR ENCODER=$ENCODER_BINARY BYTE_TABLE_DIR=$BYTE_TABLE_DIR \
    MANIFEST=$MANIFEST MANIFEST_SHA256=$MANIFEST_SHA256 REGION=$REGION S3_STORE=$S3_STORE \
    CONTROL=$CONTROL WORK=$WORK RECEIPTS=$RECEIPTS FLEET_SPEC=$FLEET_SPEC \
    bash teams/02-data-b/pipeline/run/finish_all.sh
```

For each pack of the manifest (this region, this class), in order:

1. `run_manifest.py queue-ok`: the pack's queue and verify sample in `$CONTROL/<pack>/` are the manifest's.
2. `finish_fetch.py check-accepted`: a pack whose `ACCEPTED.json` still passes against this manifest is skipped, so a retry
   never finishes a pack twice.
3. `finish_fetch.py plan`: the exact winning objects (key, bytes, sha256) from the pack's done markers. It refuses before any
   transfer when a queued part has no marker, or the scratch disk cannot hold the objects plus a margin. With `FLEET_SPEC`,
   every winner must name an attempt its slot's fence record knows, and a winner that a fenced attempt committed at or after
   its fence, or within 10 s before it (`SKEW_S`: the two clocks are not compared closer), is refused: requeue that part
   (below).
4. `finish_fetch.py fetch`: each object into `$WORK/<pack>`, hashed while it streams and checked against the marker. A
   verified object gets a receipt and is not fetched again on a retry.
5. `finish_pack.sh`: writes the pack's config, `$RECEIPTS/<pack>/finish.json`: this pack's copy and queue, the run of record,
   `expect_pins.json` (`pins_v1.json` with `script_commit`), the pack table, the verify sample, the dictionary-mode shard
   values, `"s3": "$S3_STORE"` and `"view": null`. It then runs `finish_data_a.py --config <that file> --plan` and
   `finish_data_a.py --config <that file>`: steps 5 to 9 below, on this pack's copy.
6. `finish_fetch.py receipt`: the pack's `finish/finish_receipt.json` says `complete` and, in production, `completion`
   `s3_verified`.
7. `finish_fetch.py accept`: writes `$RECEIPTS/<pack>/ACCEPTED.json` and `d3_catalog.json` (the winning objects with their
   store, region and class), then deletes the scratch copy. `ACCEPTED.json`'s `oversized_rows` is the count the parts'
   claims carry; `null`, with `claims_read` 0, means the rows were not counted, not that there were none. On main every
   pack's is `null` (#2367). #2424 carries the count for packs made by `general_to_part_v1.py`; `hub_to_part_v1.py` and
   `txt_to_part.py` count no oversized rows, so their packs stay `null`.

A pack that fails keeps its scratch copy with its per-object receipts, so the retry fetches only what is missing, and the
run exits 1. `finish_all.sh` goes on with the next pack meanwhile, so the finish disk needs room for the copies of the
packs that failed plus 1.1 times the largest pack (`run/README.md`, step 6); a later pack's plan refuses, before any
transfer, when it is short. An accepted pack's copy is removed, also on a retry after a run that was stopped before it
could be. At the end `finish_fetch.py summary` writes `$RECEIPTS/FINISH_RESULT_<region>_<class>.json`.

**Requeue a part whose winner a fenced attempt committed** (the `plan` refusal of item 3, in a managed run). Rerunning the
part does nothing: it has a done marker, so no worker claims it again. `finish_fetch.py requeue` takes the marker away, a
dry run first:

```bash
python -I teams/02-data-b/pipeline/run/finish_fetch.py requeue --store $S3_STORE --queue $CONTROL/$PACK/queue.jsonl \
    --fleet-spec "$FLEET_SPEC" --region $REGION --evidence "<why these winners are stale, 20 characters or more>"
```
It prints `would_requeue` with each part and its reason, and writes nothing. The same command with `--apply` prints
`requeued`: each marker is copied, with the reason and the evidence, to `quarantine/done/<part>.<store time>.json` and read
back, and only then is `done/<part>.json` deleted, if it is still the version that was read. One repair runs at a time
(`quarantine/_repair.lock.json`). The slot's current attempt then redoes the part: in the rehearsal of #2360 (step 11A,
`evidence/06-managed-requeue.txt`), the pack's supervisor ran again and the new attempt wrote the part under a new object
prefix. Then run `finish_all.sh` again. The fenced attempt's objects stay in the store, named by no done marker and no
`d3_catalog.json`.

The production profile is the default. It needs `FLEET_SPEC` (a managed run) or `UNMANAGED_RUN=1`, and it refuses
`NO_S3_READBACK`. `FINISH_PROFILE=rehearsal` also accepts `local_only` receipts and `NO_S3_READBACK=1`.
**Check:** `FINISH_OK <pack> (s3_verified)` for every pack, and `FINISH_SUMMARY ok=<packs> failed=0`.

**What `finish_data_a.py` runs for one pack.** The store check (step 5), R2b, the reconcile check and stamp and the
stamped check (steps 6 and 7, skipped with MinHash off), `verify_shards.py --final` on the sampled part and `s3_readback.py`
(step 8), and the freeze (step 9, skipped with `"view": null`), in that order. It stops at the first failure, checks that
each step follows from the one before (the parts count, the queue's sha256, the drop list's sha256 in every report), and
writes one receipt, `$CHECKS/finish_receipt.json` (rewritten after every step; `status` `complete` or `failed` with the step
and the reason). A retry of `finish_all.sh` runs it again on the kept copy. **Where it runs:** where Team 6's loader
imports. The store check reads every shard header with Team 6's `dataio.loader.open_shard`, and before any step the finish
checks that `dataio.loader` and `dataio.mixture.shards` import (`python -I`), and refuses with exit 2 if not. Until #2274
merges, the loader imports torch, so `$PY` is the trainer environment's Python.

## 5. Store check (the finish's first step, per pack)

`finish_data_a.py` runs the store check on the pack's copy (`$STORE` is `$WORK/<pack>`, `$QUEUE` the pack's queue, `$PINS`
its `expect_pins.json`, and `$CHECKS` its `$RECEIPTS/<pack>/finish`, where each step writes `<step>/` and `logs/<step>.log`):

```bash
python -I teams/01-data-a/pipeline/part_invariants.py --store $STORE --queue $QUEUE \
    --run-of-record $RUN_OF_RECORD --expect-pins $PINS --out $CHECKS/store_check
```
**Check:** no problems. `part_invariants.py` checks coverage (every queued part done and uploaded, nothing extra), the
pins (present, one value across the pack, the approved ones; `script_commit` is checked against `expect_pins.json`), the
balances and links, and every uploaded file's sha256. Each object was already checked against its done marker as it was
fetched (step 4).

## 6 and 7. Dedup and reconcile: not in this run

The run of record has `"minhash": false` (#1582), so the workers write no signature files, and every pack's finish receipt
lists `r2b`, `reconcile_check`, `reconcile_stamp` and `stamped_check` as `skipped`, with the reason. With MinHash on,
`finish_pack.sh` gives R2b (`teams/01-data-a/dedup/global_dedup_sharded.py`) the pack's own copy and queue, so the dedup is
within one pack, and `reconcile_drop_list.py` then checks and stamps that pack's part manifests.

## 8. Final checks, acceptance and the release

The finish's last steps, per pack:
- `verify_shards.py --final` on the pack's sampled part: its committed upload folder (`store_layout.upload_dir`, since #1604
  `out/<part id>/<attempt>/`) against the cleaned part kept in `final_sample/` (step 3), with the dictionary-mode values.
  A sampled part that the cleaner or F2 emptied has no shard: `run_shards.py` lists it in `shards_summary.json` as `empty`
  (no rows) or `all_left_out` (the writer left every document out), and `verify_shards.py` passes a folder that holds no
  shard file at all and lists only such parts (#2263). The store check counts both as done.
- `s3_readback.py`: reads every object on each done marker's upload list, and the marker, back from S3. With MinHash off it
  is read-only (no `--sync-stamped`, 0 restamped and 0 synced manifests). Production needs it: the receipt's `completion`
  is `s3_verified` only when it passed.

**Why a sample (TSAI on #1546, 7 Dec).** A streamed shard folder is checked against the data it was made from (`--final`),
and `stream_v1.py` deletes a part's local folders after the upload, so the cleaned parts are not in the store. Each worker
already verifies its shards before the upload, and #1540 re-encodes the first and last document of every piece. One part
per pack, the first part by id, is kept (`final_sample/`, step 3) and checked here. `finish_data_a.py` writes the choice (the
rule, the sample file's sha256, `{pack: part}`) and the result in the pack's receipt. **If a sampled part fails, the pack
fails: tell the team channel which part and why** (the receipt's `reason`, `$CHECKS/logs/verify_shards.log`).

**The independent audit (Team 1, by hand, per pack).** The shard auditor checks the same sampled part with code that
imports nothing from `shards/` or `pipeline/`: every shard, the part's shard map, and each `.docs.parquet`'s lineage.
`--require-lineage` adds the release profile (every document names its source, with the attributes its source's schema
needs). Pass it for the packs in `$LINEAGE_PACKS` only: the other packs' converters write no lineage, so the profile would
fail them. `finish_all.sh` deletes a pack's scratch copy once the pack is accepted, so the audit fetches the pack again into
a folder of its own. It audits only what was accepted:
- the pinned manifest names the pack in this store, and `$CONTROL` holds the pack's pinned queue and verify sample;
- the pack's `ACCEPTED.json` still passes `check-accepted`, with its finish receipt and its `d3_catalog.json`;
- step 4's plan, with the same fencing, finds exactly the winning objects `d3_catalog.json` holds, before anything is
  fetched; the plan also refuses when the disk cannot hold the pack.

**The fencing is a prerequisite.** A managed run sets `FLEET_SPEC` before the block, as for step 4, so the plan fences each
part by its fence record. The block's first line refuses to run without it, unless `UNMANAGED_RUN=1` says the run has no
fleet (step 4's production profile asks the same).

Run it as a bash script of its own: `set -euo pipefail` stops it at the first command that fails, so no audit row is
written for a pack whose objects are not the accepted ones.

```bash
set -euo pipefail
[ -n "${FLEET_SPEC:-}" ] || [ "${UNMANAGED_RUN:-}" = 1 ] || { echo "the audit needs FLEET_SPEC in a managed run (UNMANAGED_RUN=1: no fleet)" >&2; exit 2; }
A=$WORK/audit/$PACK; mkdir -p "$A" "$CHECKS/audit"
python -I teams/02-data-b/pipeline/run/run_manifest.py packs --manifest $MANIFEST --trusted-sha256 $MANIFEST_SHA256 \
    --region $REGION --class $CLASS | grep -qx "$PACK"
python -I teams/02-data-b/pipeline/run/run_manifest.py queue-ok --manifest $MANIFEST --pack $PACK \
    --queue $CONTROL/$PACK/queue.jsonl --sample $CONTROL/$PACK/verify_sample.json
python -I teams/02-data-b/pipeline/run/finish_fetch.py check-accepted --manifest $MANIFEST --pack $PACK \
    --file $RECEIPTS/$PACK/ACCEPTED.json
python -I teams/02-data-b/pipeline/run/finish_fetch.py plan --store $S3_STORE --queue $CONTROL/$PACK/queue.jsonl --local "$A" \
    --region $REGION --class $CLASS ${FLEET_SPEC:+--fleet-spec "$FLEET_SPEC"}
python -I -c 'import json, sys; k = lambda f: (lambda d: (d["store"], sorted((o["part"], o["key"], o["bytes"], o["sha256"]) for o in d["objects"])))(json.load(open(f))); sys.exit(None if k(sys.argv[1]) == k(sys.argv[2]) else "the winning objects are not the accepted ones (d3_catalog.json)")' "$A/winning_plan.json" "$RECEIPTS/$PACK/d3_catalog.json"
python -I teams/02-data-b/pipeline/run/finish_fetch.py fetch --store $S3_STORE --local "$A"
p=$(python -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["parts"][sys.argv[2]])' $CONTROL/$PACK/verify_sample.json $PACK)
up=$(python -I -c 'import sys; sys.path.insert(0, "teams/01-data-a/pipeline"); import store_layout; print(store_layout.upload_dir_strict(sys.argv[1], sys.argv[2]))' "$A" "$p")
lineage=; case " $LINEAGE_PACKS " in *" $PACK "*) lineage=--require-lineage ;; esac
python -I teams/01-data-a/audit/check_dictionary_shard.py "$up" --dictionary $DICT_DIR $lineage --json "$CHECKS/audit/$p.json"
```
(`$PACK` is the pack, and `$CHECKS` its `$RECEIPTS/$PACK/finish`. A rehearsal's receipts need `check-accepted --rehearsal`.
With p1536, the same auditor command without `--dictionary`: `check_dictionary_shard.py` gives a tokenizer shard
`check_shard.py`'s rows unchanged.) Delete `$A` afterwards.
**Check:** exit 0 for the sampled part. A FAIL row stops the hand-over, as a failed `verify_shards.py` does: tell the
team channel which part and which row (`$CHECKS/audit/<part id>.json`).

The auditor checks this run's shards as they are: since #2090 it knows the v1.3 to v1.5 cleaners and the empty F2 set
of a streamed run without F2. One case cannot meet that check yet: **a sampled part that the cleaner or F2 emptied has no
shard.** Until #2413 merges, the auditor stops on it with `no shard manifest` (exit 1), though step 8's `verify_shards.py`
passes it (#2263). An audit in that state has not passed: the hand-over (step 9) waits for the merge and for the audit
run again.

Then the release, once, after `finish_all.sh` has run for every store of the run:

```bash
python -I teams/02-data-b/pipeline/run/finish_fetch.py release --scope pretraining --manifest $MANIFEST \
    --trusted-sha256 $MANIFEST_SHA256 --result $RECEIPTS_EAST/FINISH_RESULT_east_shared.json \
    --result $RECEIPTS_WEST/FINISH_RESULT_west_shared.json --out $RELEASE
```
One `--result` for each store (region and class) of the run. **Check:** `RELEASE_COMPLETE accepted <packs> of <packs>`:
every pack of the manifest accepted. The release of the whole run (`--scope all`) also needs the D3 selection (`--d3`) and the post-training
receipt (`--post`, `--post-plan`, `--trusted-post-plan-sha256`): `run/README.md`, steps 7 and 8.

## 9. Hand over to Team 6

For each pack: `finish_receipt.json` with `status` `complete` and `completion` `s3_verified` (step 8), the `store_check`
report and `ACCEPTED.json`; for the run, the release record (step 8).

**The training view (TSAI on #1996, row 28a: "complete release. The finish step freezes the verified store once and writes
the view path and both pins into the finish receipt. Later parts at a stage boundary are not used.").** The per-pack finish
cannot make it: it runs on a scratch copy of one pack that is deleted once the pack is accepted, so a view frozen there
would link to a deleted `out/` and would not be the release's view. `finish_pack.sh` therefore writes `"view": null`, and
every pack's receipt lists `freeze` as `skipped` with the reason, `training_view` `null` and `training_handover` `blocked`.
The release-wide view is frozen from a lasting copy of the store, `$TRAIN_STORE`, into `$VIEW`. Where that runs, which
classes it covers and who runs it are TSAI's to decide (the proposal and its three questions are on #2267, 20 Dec).

**The release-wide training hand-over needs all of these, and is blocked until they hold:**
- **The view is the accepted release, object for object.** Each pack's `ACCEPTED.json` is the one `$RELEASE`'s
  `pack_receipts` names (its sha256), and its `d3_catalog.json` is the one `ACCEPTED.json` hashed (`d3_catalog_sha256`);
  the packs given are exactly the release's. The view's committed objects (the `outputs` of the done markers `FROZEN.json`
  lists, as `check` binds them) are exactly those catalogs' winning objects: for each part, the same keys, sizes and
  sha256. Part names alone do not show this: a view can hold the accepted parts with other objects.
- **`frozen_store_view.py check` passes**, run with `$PY` where Team 6's loader imports, so the view's done markers are still
  the store's, byte for byte, and its loader pins (`FROZEN.json`'s `loader_pins`, not null) are the loader's own values.
- **The production vocabulary.** `FROZEN.json`'s `vocabulary_pins` are the production `tokenizer_sha256` and
  `dictionary_sha256` of `teams/02-data-b/pipeline/pins_v1.json`. #2279 makes `freeze` record `vocabulary_pins` and `check`
  compare them with the view's manifests. Until #2279 merges, a view has no `vocabulary_pins`, the check below fails on it,
  and the hand-over waits.
- **A passing independent audit** (step 8) of every pack's sampled part: exit 0, with no FAIL row. An audit that stops on
  an emptied part waiting on #2413 has not passed.

The first three, as one fail-fast bash script (the audit's results are `$RECEIPTS/<pack>/finish/audit/`):

```bash
set -euo pipefail
PACK_RECEIPTS=$(python -I -c 'import json, sys; from pathlib import Path; packs = sorted(json.load(open(sys.argv[1]))["pack_receipts"]); print(" ".join(str(Path(r) / p) for p in packs for r in sys.argv[2:] if (Path(r) / p / "ACCEPTED.json").is_file()))' "$RELEASE" "$RECEIPTS_EAST" "$RECEIPTS_WEST")
$PY teams/01-data-a/pipeline/frozen_store_view.py check --view "$VIEW"
python -I - "$VIEW" "$RELEASE" teams/02-data-b/pipeline/pins_v1.json $PACK_RECEIPTS <<'EOF'
import hashlib, json, sys
from pathlib import Path
view, release, pins, folders = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), json.loads(Path(sys.argv[3]).read_text())["pins"], [Path(p) for p in sys.argv[4:]]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
problems, packs, accepted = [], [], {}
if release.get("complete") is not True:
    problems.append("the release record is not complete")
for d in folders:
    acc = json.loads((d / "ACCEPTED.json").read_text())
    packs.append(acc["pack"])
    if release["pack_receipts"].get(acc["pack"]) != sha(d / "ACCEPTED.json"):
        problems.append(f"{acc['pack']}: ACCEPTED.json is not the one the release record names")
    if acc["d3_catalog_sha256"] != sha(d / acc["d3_catalog"]):
        problems.append(f"{acc['pack']}: {acc['d3_catalog']} is not the one ACCEPTED.json hashed")
    for o in json.loads((d / acc["d3_catalog"]).read_text())["objects"]:
        accepted.setdefault(o["part"], set()).add((o["key"], o["bytes"], o["sha256"]))
if sorted(packs) != sorted(release["pack_receipts"]):
    problems.append(f"the packs given are not the release's: {sorted(set(release['pack_receipts']) - set(packs))} missing, "
                    f"{sorted(set(packs) - set(release['pack_receipts']))} not in it, {len(packs) - len(set(packs))} given twice")
frozen = json.loads((view / "FROZEN.json").read_text())
held = {p: {(o["key"], o["bytes"], o["sha256"]) for o in json.loads((view / "done" / f"{p}.json").read_text())["outputs"]}
        for p in frozen["parts"]}
if held != accepted:
    problems.append(f"the view's objects are not the accepted ones: {len(set(held) - set(accepted))} part(s) not accepted, "
                    f"{len(set(accepted) - set(held))} accepted part(s) not in it, "
                    f"{sum(held[p] != accepted[p] for p in set(held) & set(accepted))} part(s) with other objects")
if not frozen.get("loader_pins"):
    problems.append("FROZEN.json has no loader_pins: run frozen_store_view.py pins where Team 6's loader imports")
vocab = frozen.get("vocabulary_pins") or {}
for k in ("tokenizer_sha256", "dictionary_sha256"):
    if vocab.get(k) != pins[k]:
        problems.append(f"FROZEN.json vocabulary_pins {k} is {vocab.get(k)}, not the production pin (pins_v1.json; #2279 records it)")
print("\n".join(problems) or f"the view is the accepted release: {len(packs)} packs, {len(held)} parts, "
      f"{sum(map(len, held.values()))} objects, the production pins, the loader pins")
sys.exit(1 if problems else 0)
EOF
```

These checks follow TSAI's decision on where the release-wide freeze runs and who runs it (above); they do not make it.

**The training handover is blocked until a valid frozen view with both loader pins exists.** A receipt's
`training_handover` is `ready` only when `training_view` is set (its finish froze or checked a view of this store, with both
pins); otherwise it is `blocked`, with `training_handover_reason`. A blocked receipt can still be a data handover
(`completion`), never a training one: do not point `shards.roots` at a store or a per-pack copy instead. `finish_data_a.py`
freezes only with MinHash off and in dictionary mode (indic3): with MinHash on, the stamp rewrites the part manifests in
place, so they no longer match their done markers and `frozen_store_view.py` refuses the store; in p1536 tokenizer mode the
shards name no `dictionary_sha256`, and Team 6's loader reads only dictionary shards.

| MinHash (run of record) | Also handed over | Team 6's loader |
|---|---|---|
| on | `drop_list.csv` and its sha256, `global_dedup_summary.json`, `reconcile.json`, the `stamped_check` report, and the receipt's `stamped_manifests` (the stamped keys, bound to each part's original manifest, its done marker and the drop list) | applies the drop list at read time by `(pack_id, split, part, doc_id)` (#1322); its `config_sha256` includes the drop list's sha256, so a resumed run with another list is refused |
| off (#1582, the v1.4 run) | nothing more: there is no drop list. The receipt lists `r2b`, `reconcile_check`, `reconcile_stamp` and `stamped_check` as `skipped` with the reason | runs with no `drop_list` in its config (the key is optional, `dataio/mixture/loader.py`): every document of the store is read |

### Training while the stream still commits parts

The loader fixes its shard list at start and refuses a resume on another one (`dataio/mixture/loader.py`, `load_state_dict`). Pointed at the
live synced store, a restart after a crash is refused once another part has committed. Point it at a frozen view instead, made once before
the first step (`frozen_store_view.py`: copies of the done markers at that moment, `out/` linked, not copied; every loader check still
applies):

```bash
python3 teams/01-data-a/pipeline/frozen_store_view.py freeze --store "$TRAIN_STORE" --view "$VIEW"
python3 teams/01-data-a/pipeline/frozen_store_view.py check --view "$VIEW"    # also after every later sync of the store;
                                                                              # without torch it says "loader pins not checked"
```

`shards.roots` names `$VIEW`, not the store. With `V5_PRODUCTION=1` (the main run, #1866) the loader also needs a pin of the
shard set (#1939): `freeze` prints the stage config's `shards:` block with the view's two loader pins, `shard_list_sha256` and
`catalog_sha256` (also in `FROZEN.json` under `loader_pins`). Copy those; `store_catalog_sha256` in `FROZEN.json` is the store-level value
that `check` uses, not a loader pin, and the loader refuses it. Computing the pins needs Team 6's loader importable (the trainer
environment, torch, until #2274 merges): where it is missing, `freeze` still makes the view and says so, and `frozen_store_view.py pins --view "$VIEW"` prints the block later.

Freeze once per stage, and let every restart reuse the same view folder. A freeze on restart (for example in a node's start-up script) makes
a new, larger view, and the resume is refused again. A launch script should freeze only when the view folder does not exist yet:
`freeze` refuses a folder that is not empty, so a second freeze into the same path fails instead of making a new view. Parts committed
later join only through a new view and a new loader configuration at a planned point (as a drop list does); when is TSAI's and Team 6's
decision.

### The leak check the trainer needs (`--leak-check`)

A main run with `--mixture-config` needs `--leak-check`: `mainrun.sbatch` holds the job without it (#1866), and `train_week2.py` refuses
to start unless the summary covers every shard the loader reads, lists the held-out file the run scores (`--heldout-data`, heldout_v1) with
zero leaking pairs, and says it read dictionary shards with the dictionary's byte table (`mixture_source.check_leak_summary`). Team 5's
`teams/05-architecture/lab5/heldout_guard/heldout_leak_check.py` writes that summary; Data A's `teams/01-data-a/shards/leak_check.py` compares train with validation shards, a
different set, and its summary is refused. `view_leak_check.py` runs Team 5's check on the view's shard folders, listed the way the loader
lists them (the done markers' committed manifests), in one process, so a full run's list of folders does not meet the shell's limit on
the length of a command line:

```bash
python3 -I teams/01-data-a/pipeline/view_leak_check.py --view "$VIEW" \
  --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --tokenizer "$TOKENIZER" \
  --byte-table "$BYTE_TABLE_DIR" --out "$LEAK_OUT"
# exit 0: no leak; 1: a leak (leaks.csv names each pair); 2: refused (not a frozen view, the view changed since its freeze,
# or a shard folder holds a manifest, or a JSON file with a manifest's fields under any name, that no done marker lists)
```

Then add `--leak-check=$LEAK_OUT/leak_summary.json` to `$V5_TRAIN_ARGS_FILE`, next to `--mixture-config`.

- Run it on the view the loader reads, after `freeze`: the summary covers that view's shards. A new view (later parts joining) needs a
  new check and a new `--leak-check`. It refuses the live store (no `FROZEN.json`) and a view that no longer checks as
  `frozen_store_view.py check` does (done markers, listed objects, store catalog), before reading any shard.
- The summary covers the view's pretraining shards only. Post-training shards (SFT, RL, DPO) are not in the store, so a passing summary
  says nothing about them. A shard in the view whose manifest lacks a field the checker needs is refused (exit 2), not skipped.
- It removes `leak_summary.json` and `leaks.csv` from `--out` before it checks anything, so a refused or failed run never leaves an
  earlier passing summary there for the trainer.
- `--heldout` must be the same file as the run's `--heldout-data`: the trainer compares its sha256.
- The check reports; it removes nothing, and it is not part of `finish_data_a.py`. What a leak means for the corpus is #1990's question
  (TSAI): with a leak, the trainer does not start, and the pairs in `leaks.csv` go to TSAI with the summary.
- It reads every train shard and decodes each document with the byte table. On the full run's view it is a job of its own: it prints its
  time (`heldout_leak_check: exit N, K shard folders, S s`). Record it for the full-scale rehearsal before launch:

  | Rehearsal | View (parts, shard folders) | Time | Machine |
  | --- | --- | --- | --- |
  | (to run) | | | |

## If something fails

| Where | What it means | What to do |
|---|---|---|
| 4, `queue-ok` | the pack's queue or verify sample in `$CONTROL` is not the manifest's | stop: the control bundle is not this run's; do not finish the pack |
| 4, `finish_fetch.py plan` refuses | a queued part has no done marker, a winner is unknown to its fence record, or the scratch disk is too small | finish the stream (rerun the part) or give `$WORK` more space; rerun `finish_all.sh` (accepted packs are skipped) |
| 4, `plan` refuses a winner: `its winner was committed at <t> by attempt <a>, which was fenced at <t>` | a fenced attempt committed the part at or after its fence, or within 10 s before it | rerunning the part does nothing (it has a done marker): requeue it ("Requeue a part whose winner a fenced attempt committed", step 4), let the slot's current attempt redo it, then rerun `finish_all.sh` |
| 4, `finish_fetch.py fetch` fails | an object differs from its done marker | rerun `finish_all.sh`: verified objects are kept, only the failed ones are fetched again; if it fails again, report the object |
| 4, `finish_data_a.py` exit 2: Team 6's loader does not import | `$PY` has no torch (until #2274 merges, the loader needs it) | rerun `finish_all.sh` with `PY` set to the trainer environment's Python |
| 4, `finish_data_a.py` refuses the config | the sample is not the rule's choice for the queue (the queue changed after step 2) | make the sample again from this queue only if no part has streamed yet; otherwise report |
| 4, `accept` refused | the receipt or the winning objects do not match the manifest, queue or store | report it with `$RECEIPTS/<pack>.log`; the pack's copy is kept |
| 5, `store_check` | a part missing, not uploaded, or with other pins | fix the stream (rerun the part); do not accept a pack that fails |
| 6 and 7 (MinHash on only) | R2b refuses at plan, `failed_invariants`, or reconcile exit 1 | report it with the summary; do not stamp |
| 8, `verify_shards` on the sample | the sampled part's shards do not match its kept part, or it has no `final_sample/` (a part with no shard, listed `empty` or `all_left_out`, passes: #2263) | stop; tell the team channel which part (the receipt's `reason`); the pack is not accepted |
| 8, `s3_readback` | an object in S3 differs from the upload list, or is missing | re-upload that part's object from the worker's record, rerun `finish_all.sh`, and report |
| 8, the audit stops before the auditor runs | `FLEET_SPEC` is not set in a managed run, the manifest, the queue, the verify sample or `ACCEPTED.json` does not check, or the re-fetch's winners are not `d3_catalog.json`'s | the pack is not the accepted one: do not audit or hand it over; report it with the failing command's output |
| 8, the audit: a FAIL row | the sampled part's shards, shard map or lineage do not pass the auditor | do not hand over; tell the team channel which part and which row (`$CHECKS/audit/<part id>.json`) |
| 8, the audit: `no shard manifest` on a sampled part | the cleaner or F2 emptied that part (`shards_summary.json` lists it `empty` or `all_left_out`), and #2413 has not merged | the audit has not passed for that part, though step 8's `verify_shards.py` passed it (#2263): run the audit again when #2413 merges |
| 8, the release refuses | a pack of the manifest is not accepted, or an acceptance record no longer matches | finish that pack (rerun `finish_all.sh` for its store), then run the release again |
| 9, `freeze` skipped: `view is null`, `training_handover` `blocked` | a per-pack finish, as intended: no view is frozen from a per-pack copy | none for the pack; the training view comes from the release-wide freeze (TSAI, #2267). Do not hand a training view over from this receipt |
| 9, `freeze`: the view has no loader pins | Team 6's loader did not import where the freeze ran (no torch, until #2274 merges), or it cannot read the view's train shards | run `frozen_store_view.py pins --view "$VIEW"` where the loader imports (the trainer environment, until #2274 merges) |
| 9, `freeze`: exit 2, the view folder is not empty | the folder already holds a view, or a freeze stopped before it wrote `FROZEN.json` | first run `frozen_store_view.py check --view "$VIEW"`. If it passes, the view is valid: reuse it, do not freeze again. Remove the folder only when it has no `FROZEN.json` (an incomplete view: copies of done markers and a link to `out/`) and no run has read it (no loader state was saved on it), then run the same freeze again. A folder with `FROZEN.json` that fails `check` is not removed: report it |
| 9, `freeze`: the view holds other parts, another store, or a done marker differs from the store's | the view is not the store the steps before checked | do not hand it over; report it |
| 9, the release check: an `ACCEPTED.json` or `d3_catalog.json` is not the one the release names, or the view's objects are not the accepted ones | the receipts or the view are not this release's: another acceptance, a part committed again, or a view of another store | do not hand it over; report it with the check's output. A view is never edited to pass: it is frozen again, from a lasting copy whose done markers are the accepted ones |
| 9, the release check: no `vocabulary_pins`, or not the production pins | #2279 has not merged, or the view's shards name another tokenizer or dictionary | until #2279 merges, the hand-over waits; after it, a view with other pins is not the production release: report it |
| training, loader refuses at start: `shards.catalog_sha256 pins ...` or `shards.shard_list_sha256 pins ...` | the pin is not this root's: the roots are the live store and another part committed, or the pin was copied from `store_catalog_sha256` | point `shards.roots` at the frozen view and copy the pins from `loader_pins` (`frozen_store_view.py pins --view ...` prints them); do not change a pin to whatever the live store gives |
| training, `mainrun.sbatch` holds: `--mixture-config needs --leak-check` | the job has no leak summary | run `view_leak_check.py` on the view the loader reads (section "The leak check the trainer needs") and add `--leak-check=` to `V5_TRAIN_ARGS_FILE` |
| training, `train_week2.py` refuses `--leak-check: ...` | the summary is for another view or held-out file, was read without the byte table, or has a leak | a new view needs a new check; `--heldout` must be the run's `--heldout-data`; a leak goes to TSAI with `leaks.csv` (#1990) |
| training, loader refuses the resume: `state manifest ... is not this loader's shard list` | the loader read the live store and another part committed since the state was saved, or the view was frozen again on restart | do not change the state; point the run at the frozen view the state was saved on (step 9, "Training while the stream still commits parts"); report which run and when |
