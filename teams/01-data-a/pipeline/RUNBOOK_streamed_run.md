# Data A runbook: the streamed production run

> **How the production run uses this runbook (since #2343).** The run's procedure is
> [`teams/02-data-b/pipeline/run/README.md`](../../02-data-b/pipeline/run/README.md), and its finish works per pack:
> `finish_fetch.py` fetches that pack's winning objects (not the whole store, as step 4 says), and `finish_all.sh` runs
> `finish_pack.sh`, which writes the config and runs `finish_data_a.py` (steps 5 to 8) for that one pack, with one receipt
> and one acceptance record per pack. MinHash is off, so the store has no `minhash/` signature files. The run ends with a
> finished store; step 9's hand-over to Team 6 is not part of it.

Data A's steps of a streamed production run, in order: what to run, what it needs, what it writes, and the check before
moving on. Team 2's and the workers' steps are referenced, not repeated. Every value written `$LIKE_THIS` is a variable
TSAI fills in at run time (TSAI's rule: stage values are variables, no defaults in code). Commands run from the
repository root.

**Shard check against the cleaned data (TSAI on #1546, 7 Dec):** the production stages keep one cleaned part per pack,
chosen by a fixed rule (the first part by id), `verify_shards.py --final` runs on that sample, and the choice and the
result are written in the receipt (steps 2, 3 and 8).

## Variables

| Variable | What | Example / where it comes from |
|---|---|---|
| `$RUN` | the run folder `prepare_run.py` writes (holds `cfg/clean.json`, `pipeline_manifest.json`) | `out/pipeline/<run id>` |
| `$QUEUE` | the stream's queue | `queue.jsonl` from step 2 |
| `$S3_STORE` | the store prefix the workers upload to | `s3://<bucket>/<prefix>/corpus/shared/<run>` |
| `$STORE` | a local copy of the store (`out/<part id>/`, `done/`, `queue.jsonl`) | synced down in step 4 |
| `$PINS` | the approved run's pins, JSON `{pin: value}`. To require one code commit for the whole run, name `script_commit` here and start every worker with `--script-commit` that commit | TSAI |
| `$RUN_OF_RECORD` | the run of record (its `cfg/clean.json` gives the cleaner pins) | TSAI |
| `$R2B_CONFIG` | a copy of `teams/01-data-a/jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json` with this run's `store`, `queue`, `out` | step 6 |
| `$R2B_OUT` | R2b's output folder (inside `out/`) | the config's `out` |
| `$TOKENIZER`, `$TOKENIZER_SHA256`, `$VOCAB_SIZE`, `$EOS_ID`, `$SPECIAL_START`, `$SPECIAL_END` | the shard tokenizer's values | p1536 (`--tokenizer`) |
| `$DICT_DIR`, `$ENCODER_BINARY`, `$THREADS`, `$BYTE_TABLE_DIR`, `$BYTE_TABLE_SHA256`, `$DICTIONARY_SHA256` | dictionary mode (#1540, #1566): the top-1M dictionary folder, the `supertok_enc` binary, its threads, the plain byte table folder and its pin; `--tokenizer-sha256` is then the dictionary's sha256 | indic3, as `stages_top1m.json` passes them (V = 1,287,967, EOS 130,822, specials 130,725 to 131,072, 12 forced rows from 1,131,072, placeholders in `$DICT_DIR/MANIFEST.json`) |
| `$FORCED_ROWS`, `$FORCED_START`, `$FORCED_PLACEHOLDERS` | the forced placeholder rows (#1522) | indic3: 12, 1131072, the dictionary's `spec.json` or `MANIFEST.json`; p1536: leave all three out |
| `$PACK_TABLE` | the pack metadata table | the run's `pack_metadata.json` |
| `$SAMPLE` | the verify sample: one part per pack whose cleaned part is kept | a file made in step 2, e.g. `out/<run>/verify_sample.json`; `VERIFY_SAMPLE` for `start_workers.sh` |
| `$FINISH_CONFIG` | `finish_data_a.py`'s config: the values above as JSON | steps 5 to 8 |
| `$LINEAGE_PACKS` | the packs whose shards stage runs the writer with `--require-lineage`, space-separated (their converters write lineage) | `LINEAGE_PACKS=$(grep -l -- --require-lineage teams/02-data-b/pipeline/stages_packs/stages_top1m_*.json \| sed -E 's\|.*/stages_top1m_(.*)\.json$\|\1\|' \| tr '\n' ' ')`: 58 of the 76 on 17 Dec |

## 0. Before the run: everything pinned

- Cleaner: `pins_v1.json` and `clean.json` at the approved version: cleaner v1.5, the pin in `pins_v1.json`. The run of record
  `teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record` keeps its v1.4 folder name and pins v1.5 (#1590).
- Tokenizer, dictionary and encoder: the shards stage's values above (indic3 integration: #1519 part 2).
- Stages file: one per pack, `teams/02-data-b/pipeline/stages_packs/stages_top1m_<pack>.json`, made by `make_pack_stages.py` from the
  converter table and `stages_top1m_v14.json`; `run_second_pack.sh` picks it (#1534: every tokenizer value is a placeholder;
  #1546: its last stage, `keep_sample`, keeps one cleaned part per pack, the first part by id).
- Caps table: `teams/02-data-b/supply/source_list_v1_caps_1t.csv` (#1406).
- R2b config: 21×6, `lanes_file` = the caps table (#1492, #1513).

## 1. Prepare the run folder (Team 1, once)

```bash
python -I teams/01-data-a/pipeline/prepare_run.py --bundle $BUNDLE --input-root $INPUT_ROOT \
    --tokenizer $TOKENIZER --run-id $RUN_ID [--require-url-source] [--text-hash]
```
Writes `$RUN/cfg/clean.json` (pinned cleaner, input manifest) and `$RUN/pipeline_manifest.json` (the tokenizer values).
**Check:** both exist; `prepare_run.py` has already checked the tokenizer file against its values before writing.

## 2. Queue (Team 2)

`stream_v1.py make-queue … --registry teams/02-data-b/registry/source_registry_v1.csv --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv` (#1471).
Since V2-PK-005 `make-queue` needs `--registry` and `--lanes`, and writes the sealed admission sidecar `<queue>.admission.json` next to
the queue: a worker refuses a queue line that is not in it. `teams/02-data-b/pipeline/second_pack_queue.sh` is the supported
one-command way (the queue, the bounded queue and the verify sample together, one pack per call; set `SOURCE_LIST` to the file that
holds the pack): see `stream_v1.md`, "One launch makes queue, admission and sample".
**Check:** every queue line has `lane` and `lane_cap_b` from the caps table (R2b refuses a queue without lanes, and with
`lanes_file` a lane or cap that differs from the table).

Then, once, before the stream (Team 1; `second_pack_queue.sh` already does it): the verify sample.

```bash
python -I teams/01-data-a/pipeline/verify_sample.py plan --queue $QUEUE --out $SAMPLE
```
One part per pack, the first part by id (TSAI on #1546, 7 Dec): the only parts whose cleaned output is kept, for step 8's
`verify_shards.py --final`. Every worker needs the file: `start_workers.sh` takes it as `VERIFY_SAMPLE=$SAMPLE` (required,
no default) and fills the stages file's `<VERIFY_SAMPLE>` with it; `finish_data_a.py` checks that it is still the rule's
choice for the queue. **Check:** one part for every pack of the queue.

## 3. Stream the parts (workers; TSAI / Team 7)

The workers' boot command (`stream_v1.py run --queue $QUEUE --stages $STAGES_FILE --worker-class … --store $S3_STORE …`):
per part, part (the converter), clean (MinHash signatures only if the run of record says `"minhash": true`; off for
the v1.4 run, #1582), then shards (`run_shards.py --no-f2` with the tokenizer values), then `keep_sample`
(`verify_sample.py keep`: the shards output passed on unchanged, plus, for a sampled part only, the Parquet the shards
stage read as `final_sample/`; its `--final` is that stage's input folder, `{in}/../01-clean` in the production stages
files), upload (`*.parquet` and `*.dump.md` included), and the `done/` marker last. Every worker's `run_shards.py` runs
`verify_shards.py` on its part's shards against its cleaned part before the upload. Nothing for Data A to run here.

## 4. Sync the store down (TSAI)

Copy `$S3_STORE` to `$STORE`: every `out/<part id>/` (shards, part manifests under `parts/`, `shards_summary.json`,
signature files under `minhash/`) and `done/`, plus `queue.jsonl`.

## Steps 5 to 9 as one command (Team 1)

```bash
python -I teams/01-data-a/pipeline/finish_data_a.py --config $FINISH_CONFIG --plan   # check the config, print the commands
python -I teams/01-data-a/pipeline/finish_data_a.py --config $FINISH_CONFIG
```
It runs the store check (step 5's `part_invariants.py`), R2b, the reconcile check and stamp, the stamped check,
`verify_shards.py --final` on the sampled parts, and last the sync of the stamped part manifests back up with the S3
read-back of the whole store (`s3_readback.py --sync-stamped`, steps 7 and 8), and last the freeze of the verified store
into the training view (`frozen_store_view.py`, step 9: TSAI's row 28a ruling on #1996), in that order. It stops at the first failure, checks that each step follows
from the one before (the parts count, the queue's sha256, the drop list's sha256 in every report), and writes one receipt,
`<out>/finish_receipt.json`, for the run record (rewritten after every step; `status` `complete` or `failed` with the step
and the reason). Resume: run the same command again (the sync uploads only the stamped manifests, whose bytes differ
from the upload list; a second run uploads the same bytes again). The bucket's credentials come from boto3's own chain. With `"s3": null` the
last step does not run (the receipt records it as `skipped`): then sync `parts/**` up and run step 8's `s3_readback.py` by
hand. Step 5's read-back before dedup is not in it. Run it where Team 6's loader imports: the store
check reads every shard header with Team 6's loader, and the freeze's two loader pins are Team 6's own values (step 9).
Until #2274 merges that is the trainer environment (torch); after it, the loader's pin code imports without torch.
Without it the finish refuses before any step, with exit 2. The config (every key required, no defaults; a relative path is from
the repository root):

```json
{"store": "$STORE", "queue": "$QUEUE", "r2b_config": "$R2B_CONFIG", "run_of_record": "$RUN_OF_RECORD",
 "expect_pins": "$PINS", "pack_table": "$PACK_TABLE", "verify_sample": "$SAMPLE", "out": "$CHECKS", "view": "$RUN/train_view",
 "s3": "$S3_STORE",
 "shards": {"tokenizer": null, "dictionary": "$DICT_DIR", "encoder": "$ENCODER_BINARY", "threads": $THREADS,
            "byte_table": "$BYTE_TABLE_DIR", "byte_table_sha256": "$BYTE_TABLE_SHA256",
            "tokenizer_sha256": "$DICTIONARY_SHA256", "vocab_size": 1287967, "eos_id": 130822,
            "special_start": 130725, "special_end": 131072,
            "forced_rows": 12, "forced_start": 1131072, "forced_placeholders": "$DICT_DIR/MANIFEST.json"}}
```
That is indic3 in dictionary mode, the values `stages_top1m.json` passes to `run_shards.py`. With p1536 instead:
`"tokenizer": "$TOKENIZER"`, `"dictionary"`, `"encoder"`, `"threads"`, `"byte_table"` and `"byte_table_sha256"` `null`, `"tokenizer_sha256": "$TOKENIZER_SHA256"`,
and the three forced values `null`. Exactly one of `tokenizer` and `dictionary` is set. `special_start`, `special_end`
and the three forced values may be `null` (not passed). The steps below say what each step runs and checks.

## 5. Store checks, before dedup (Team 1)

```bash
python -I teams/01-data-a/pipeline/part_invariants.py --store $STORE --queue $QUEUE \
    --run-of-record $RUN_OF_RECORD --expect-pins $PINS --out $CHECKS/invariants_before
python -I teams/01-data-a/pipeline/s3_readback.py --store $STORE --queue $QUEUE --s3 $S3_STORE --out $CHECKS/readback.json
```
**Check:** no problems. `part_invariants.py` checks coverage (every queued part done and uploaded, nothing extra), the
pins (present, one value across the run, the approved ones; `script_commit` is listed, and checked only when `$PINS` names one), the balances and links, and every uploaded file's sha256.
`s3_readback.py` reads every uploaded object back from S3 and compares sha256. Before the stamp, a part manifest may name
no drop list yet, but never another one.

## 6. Global dedup, R2b (Team 1 config; TSAI runs it, once)

```bash
python -I teams/01-data-a/dedup/global_dedup_sharded.py --config $R2B_CONFIG
```
Reads only the signature files; writes `$R2B_OUT/drop_list.csv` and `$R2B_OUT/global_dedup_summary.json`.
- **Machine (estimates, first 1T at 21×6):** 16 GB of memory, about 30 GB of scratch next to the store; 18 to 22 h with
  one worker, 1.2 to 1.4 h with 16 (`workers` in the config) if the store keeps up. The dedup step fits about 5 M
  documents in pairs on 16 GB.
- **Resume:** every job writes a `.done` file; rerun the same command and finished jobs are skipped. Another run's work
  folder is refused.
- **Check:** the summary's `status` is `complete` and every `invariants` value is true; `lanes_file` names the caps table;
  `per_lane` lists the queue's lanes; note `documents_dropped` and the share of documents in pairs (the sample's was
  0.17%: above about 1% at the first 1T, raise the connected-component split, `r2_scale_plan.md` stage 6).

## 7. Reconcile (Team 1)

```bash
python -I teams/01-data-a/shards/reconcile_drop_list.py --parts $STORE/out --drop-list $R2B_OUT/drop_list.csv \
    --global-summary $R2B_OUT/global_dedup_summary.json --out $R2B_OUT/reconcile_check.json
python -I teams/01-data-a/shards/reconcile_drop_list.py --parts $STORE/out --drop-list $R2B_OUT/drop_list.csv \
    --global-summary $R2B_OUT/global_dedup_summary.json --out $R2B_OUT/reconcile.json --stamp
```
The first run only checks; the second writes the drop list's sha256 (and the rows it drops in that part) into every
part manifest. Then the stamped part manifests go back up to `$S3_STORE`, nothing else: `finish_data_a.py`'s last step
does it (`s3_readback.py --sync-stamped` uploads only the manifests whose bytes the stamp changed, then reads everything
back, step 8). Each stamped manifest goes to a new key, `<committed folder>/stamped/<drop list sha256>/parts/...`; the
committed manifest the done marker lists is never overwritten, so the marker stays true and `stream_v1.py` still reuses
the part on a resume. The receipt binds each stamped key to its original manifest key and sha256, the done marker's sha256
and the drop list's sha256 (`stamped_manifests`). By hand, only with `"s3": null`: upload `parts/**` to that `stamped/`
key, never over the original.
**Check:** both exit 0. Exit 1 means the drop list and the parts disagree (a part the drop list did not read, a part
with no shards, a cleaned sha256 the drop list did not sign, another drop list already named): stop and report, do not
stamp.

## 8. Final checks (Team 1)

```bash
python -I teams/01-data-a/pipeline/part_invariants.py --store $STORE --queue $QUEUE --drop-list $R2B_OUT/drop_list.csv \
    --stamped --run-of-record $RUN_OF_RECORD --expect-pins $PINS --out $CHECKS/invariants_after
for p in <the sample's parts>; do
  up=$(python -I -c 'import sys; sys.path.insert(0, "teams/01-data-a/pipeline"); import store_layout; print(store_layout.upload_dir_strict(sys.argv[1], sys.argv[2]))' "$STORE" "$p")
  python -I teams/01-data-a/shards/verify_shards.py --out "$up" --final "$up/final_sample" \
      --dictionary $DICT_DIR --encoder $ENCODER_BINARY --threads $THREADS \
      --byte-table $BYTE_TABLE_DIR --byte-table-sha256 $BYTE_TABLE_SHA256 --tokenizer-sha256 $DICTIONARY_SHA256 \
      --vocab-size 1287967 --eos-id 130822 --special-start 130725 --special-end 131072 \
      --forced-rows 12 --forced-start 1131072 --forced-placeholders $DICT_DIR/MANIFEST.json \
      --pack-table $PACK_TABLE
done
```
(`up` is the part's committed upload folder, `store_layout.upload_dir`: since #1604 a part is published under
`out/<part id>/<attempt>/`, and the done marker names the attempt; a stale attempt's folder next to it is never checked.
indic3, dictionary mode. With p1536: `--tokenizer $TOKENIZER --tokenizer-sha256 $TOKENIZER_SHA256` and its own vocabulary,
EOS and special values, no forced rows.)
Then, after the stamped manifests are synced up (`finish_data_a.py` does both in its last step):
```bash
python -I teams/01-data-a/pipeline/s3_readback.py --store $STORE --queue $QUEUE --s3 $S3_STORE --sync-stamped --out $CHECKS/s3_readback/receipt.json
```
With MinHash off (the run of record's `"minhash": false`, #1582) there is no stamp: steps 6 and 7's dedup commands do not
run, and the read-back is strictly read-only: `finish_data_a.py` does not pass `--sync-stamped`, so nothing is written
to S3, and it expects 0 restamped and 0 synced part manifests. In both modes `s3_readback.py` checks the local store
first (store_plan) and writes nothing to S3 when that check fails.

`s3_readback.py`: `verified` true and every queued part covered, and the stamp's counts for the run's mode:

| MinHash (run of record) | `--sync-stamped` | `counts.synced` | `counts.restamped` |
|---|---|---|---|
| on | passed | the queue's part count | the queue's part count (every stamped part manifest in S3 with its new bytes) |
| off (#1582) | not passed: read-only | 0 | 0 |

**Handover:** the receipt's `completion` is `s3_verified` only when this read-back passed; with `"s3": null` it is
`local_only` (the checks saw the local copy of the store, not S3). Only `s3_verified` is a production handover to Team 6. It reads every object on each done marker's upload list, and the
marker, back from S3. `stream_v1.py`'s read-back checks each object once, at upload; this one catches a later overwrite or
delete.

**Why a sample (TSAI on #1546, 7 Dec).** A streamed shard folder is checked against the data it was made from (`--final`),
and `stream_v1.py` deletes a part's local folders after the upload, so the cleaned parts are not in the store. The full
check is skipped: each worker already verifies its shards before the upload, and #1540 re-encodes the first and last
document of every piece. The cleaned parts are not all kept. One part per pack, the first part by id, is kept
(`final_sample/`, step 3) and checked here. `finish_data_a.py` writes the choice (the rule, the sample file's sha256,
`{pack: part}`) and each sampled part's result in the receipt. **If any sampled part fails, the stage stops: tell the
team channel which part and why** (the receipt's `reason`, `logs/verify_shards.log`).

**The independent audit (Team 1, by hand, after `finish_data_a.py`).** The shard auditor checks the same sampled parts
with code that imports nothing from `shards/` or `pipeline/`: every shard, the part's shard map, and each `.docs.parquet`'s
lineage. `--require-lineage` adds the release profile (every document names its source, with the attributes its source's
schema needs). Pass it for the packs in `$LINEAGE_PACKS` only: the other packs' converters write no lineage, so the
profile would fail them.

```bash
mkdir -p "$CHECKS/audit"
for p in <the sample's parts>; do
  up=$(python -I -c 'import sys; sys.path.insert(0, "teams/01-data-a/pipeline"); import store_layout; print(store_layout.upload_dir_strict(sys.argv[1], sys.argv[2]))' "$STORE" "$p")
  pack=${p%%--*}
  lineage=; case " $LINEAGE_PACKS " in *" $pack "*) lineage=--require-lineage ;; esac
  python -I teams/01-data-a/audit/check_dictionary_shard.py "$up" --dictionary $DICT_DIR $lineage --json "$CHECKS/audit/$p.json"
done
```
(The pack is the part id's text before its first `--`, as in `verify_sample.py`. With p1536, the same command without
`--dictionary`: `check_dictionary_shard.py` gives a tokenizer shard `check_shard.py`'s rows unchanged.)
**Check:** exit 0 for every sampled part. A FAIL row stops the hand-over, as a failed `verify_shards.py` does: tell the
team channel which part and which row (`$CHECKS/audit/<part id>.json`).

## 9. Hand over to Team 6

In both modes: `finish_receipt.json` with `status` `complete` and `completion` `s3_verified` (step 8), and the
`store_check` report.

**The training view (TSAI on #1996, row 28a: "complete release. The finish step freezes the verified store once and writes
the view path and both pins into the finish receipt. Later parts at a stage boundary are not used.").** The finish's last
step freezes the store it has just checked into `view` (`$RUN/train_view`) with `frozen_store_view.py freeze`, then
`check`s it, and links the view to the steps before: `FROZEN.json` names this store, its parts are the queue's, every copied
done marker is the store's byte for byte, and both loader pins are there. The receipt's `training_view` is the hand-over:
`view`, `split`, `shards`, `shard_list_sha256`, `catalog_sha256` (the stage config's `shards:` block: `roots: [<view>]` and
the two pins) and `frozen_sha256`. Team 6 points `shards.roots` at the view, never at the store. On a resume, a view this
store already froze is only checked, never frozen again; parts committed later are not in it.

The step runs for the main run's case, MinHash off and dictionary mode (indic3). Otherwise the receipt lists `freeze` as
`skipped` with the reason, and `training_view` is `null`: with MinHash on, the stamp rewrites the part manifests in place,
so they no longer match their done markers and `frozen_store_view.py` refuses the store; in p1536 tokenizer mode the shards
name no `dictionary_sha256`, and Team 6's loader reads only dictionary shards.

With `"view": null` the step does not run either, and the receipt says why. That is the per-pack finish (#2309's
`finish_pack.sh`): it runs on a local copy of one pack's store, deleted after its receipt, so a view frozen there would link
to a deleted `out/` and would not be the release's view. The key stays required: a config that leaves the choice out is
refused. Where the release-wide view is made after #2309 is TSAI's to decide.

**The training handover is blocked until a valid frozen view with both loader pins exists.** On a complete run the receipt's
`training_handover` is `ready` only when `training_view` is set (step 8 froze or checked a view of this store, with both
pins); otherwise it is `blocked`, with `training_handover_reason`. A blocked receipt can still be a data handover
(`completion`), never a training one: do not point `shards.roots` at a store or a per-pack copy instead.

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
python3 teams/01-data-a/pipeline/frozen_store_view.py freeze --store "$STORE" --view "$RUN/train_view"
python3 teams/01-data-a/pipeline/frozen_store_view.py check --view "$RUN/train_view"    # also after every later sync of the store;
                                                                                         # without torch it says "loader pins not checked"
```

`shards.roots` names `$RUN/train_view`, not the store. With `V5_PRODUCTION=1` (the main run, #1866) the loader also needs a pin of the
shard set (#1939): `freeze` prints the stage config's `shards:` block with the view's two loader pins, `shard_list_sha256` and
`catalog_sha256` (also in `FROZEN.json` under `loader_pins`). Copy those; `store_catalog_sha256` in `FROZEN.json` is the store-level value
that `check` uses, not a loader pin, and the loader refuses it. Computing the pins needs Team 6's loader importable (the trainer
environment, torch, until #2274 merges): where it is missing, `freeze` still makes the view and says so, and `frozen_store_view.py pins --view "$RUN/train_view"` prints the block later.

The same output also gives the tokenizer and dictionary pins, read from the view's manifests (no torch needed): `tokenizer_sha256` and
`dictionary_sha256` in the `shards:` block, and the `TOKENIZER_SHA=` and `DICTIONARY_SHA=` lines for `cluster.env` (the checkpoint pins).
Copy both from this one output, so the stage config and `cluster.env` name the same tokenizer and dictionary. `FROZEN.json` records them
under `vocabulary_pins`; a view whose train shards name more than one value of either has none, and the loader cannot read it.

Freeze once per stage, and let every restart reuse the same view folder. A freeze on restart (for example in a node's start-up script) makes
a new, larger view, and the resume is refused again. A launch script should freeze only when the view folder does not exist yet:
`freeze` refuses a folder that is not empty, so a second freeze into the same path fails instead of making a new view. For the
main run the finish makes this view (step 9, the receipt's `training_view`): use it, do not freeze another. Parts committed
later join only through a new view and a new loader configuration at a planned point (as a drop list does); when is TSAI's and Team 6's
decision.

### The leak check the trainer needs (`--leak-check`)

A main run with `--mixture-config` needs `--leak-check`: `mainrun.sbatch` holds the job without it (#1866), and `train_week2.py` refuses
to start unless the summary covers every shard the loader reads, lists the held-out file the run scores (`--heldout-data`, heldout_v1) with
zero leaking pairs, and says it read dictionary shards with the dictionary's byte table (`mixture_source.check_leak_summary`). Team 5's
`lab5/heldout_guard/heldout_leak_check.py` writes that summary; Data A's `shards/leak_check.py` compares train with validation shards, a
different set, and its summary is refused. `view_leak_check.py` runs Team 5's check on the view's shard folders, listed the way the loader
lists them (the done markers' committed manifests), in one process, so a full run's list of folders does not meet the shell's limit on
the length of a command line:

```bash
python3 -I teams/01-data-a/pipeline/view_leak_check.py --view "$RUN/train_view" \
  --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --tokenizer "$TOKENIZER" \
  --byte-table "$BYTE_TABLE_DIR" --out "$RUN/train_view_leak"
# exit 0: no leak; 1: a leak (leaks.csv names each pair); 2: refused (not a frozen view, the view changed since its freeze,
# or a shard folder holds a manifest, or a JSON file with a manifest's fields under any name, that no done marker lists)
```

Then add `--leak-check=$RUN/train_view_leak/leak_summary.json` to `V5_TRAIN_ARGS_FILE`, next to `--mixture-config`.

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
| 5, `part_invariants` (before) | a part missing, not uploaded, or with other pins | fix the stream (rerun the part); do not dedup a store that fails |
| 5, `s3_readback` | an uploaded object differs from its manifest | re-upload that part |
| 6, R2b refuses at plan | the store or queue is not complete, a lane or cap differs from the caps table, a signature file's sha256 is wrong | fix the input; rerun the same command (finished jobs are kept) |
| 6, `failed_invariants` | the drop list breaks an invariant | report it with the summary; do not reconcile |
| 7, exit 1 | the drop list and the parts disagree | report; do not stamp |
| 8, `part_invariants --stamped` | a stamped manifest not synced up | rerun `finish_data_a.py` (it uploads to the `stamped/` keys) |
| 8, `s3_readback` after the sync | an object in S3 differs from the upload list, is missing, or a stamped manifest is not there with its stamped bytes (`restamped` below the part count with MinHash on; above 0 with MinHash off) | rerun `finish_data_a.py` (the sync uploads the stamped manifests again); an object other than a part manifest that differs: re-upload that part's object from the worker's record, and report |
| 8, `verify_shards` on the sample | a sampled part's shards do not match its kept part, or a sampled part has no `final_sample/` | stop; tell the team channel which part (the receipt's `reason`); do not hand over |
| training, loader refuses at start: `shards.catalog_sha256 pins ...` or `shards.shard_list_sha256 pins ...` | the pin is not this root's: the roots are the live store and another part committed, or the pin was copied from `store_catalog_sha256` | point `shards.roots` at the frozen view and copy the pins from `loader_pins` (`frozen_store_view.py pins --view ...` prints them); do not change a pin to whatever the live store gives |
| training, `mainrun.sbatch` holds: `--mixture-config needs --leak-check` | the job has no leak summary | run `view_leak_check.py` on the view the loader reads (section "The leak check the trainer needs") and add `--leak-check=` to `V5_TRAIN_ARGS_FILE` |
| training, `train_week2.py` refuses `--leak-check: ...` | the summary is for another view or held-out file, was read without the byte table, or has a leak | a new view needs a new check; `--heldout` must be the run's `--heldout-data`; a leak goes to TSAI with `leaks.csv` (#1990) |
| training, loader refuses the resume: `state manifest ... is not this loader's shard list` | the loader read the live store and another part committed since the state was saved, or the view was frozen again on restart | do not change the state; point the run at the frozen view the state was saved on (step 9, "Training while the stream still commits parts"); report which run and when |
| 9, `freeze`: the view has no loader pins | Team 6's loader did not import where the finish ran (no torch, until #2274 merges), or it cannot read the view's train shards (the receipt's `reason` says which) | run the finish where the loader imports (the trainer environment, until #2274 merges); remove the view folder (copies of done markers and a link to `out/`) and run the same command again |
| 9, `freeze` skipped: `view is null`, `training_handover` `blocked` | a per-pack finish (#2309's `finish_pack.sh`), as intended: no view is frozen from a per-pack copy | none for the pack; the release's training view comes from the release-wide freeze (TSAI, #2309). Do not hand a training view over from this receipt |
| 9, `freeze`: exit 2, the view folder is not empty | a freeze stopped before it wrote `FROZEN.json` | remove the view folder and run the same command again |
| 9, `freeze`: the view holds other parts, another store, or a done marker differs from the store's | the view is not the store the steps before checked | do not hand it over; report it with the receipt |
| `finish_data_a.py` refuses the config | the sample is not the rule's choice for the queue (the queue changed after step 2) | make the sample again from this queue only if no part has streamed yet; otherwise report |
