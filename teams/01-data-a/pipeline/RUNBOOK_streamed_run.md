# Data A runbook: the streamed production run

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
| `$PINS` | the approved run's pins, JSON `{pin: value}` | TSAI |
| `$RUN_OF_RECORD` | the run of record (its `cfg/clean.json` gives the cleaner pins) | TSAI |
| `$R2B_CONFIG` | a copy of `teams/01-data-a/jobs/2026-12-05-r2b-global-dedup-sharded/global_dedup_sharded.json` with this run's `store`, `queue`, `out` | step 6 |
| `$R2B_OUT` | R2b's output folder (inside `out/`) | the config's `out` |
| `$TOKENIZER`, `$TOKENIZER_SHA256`, `$VOCAB_SIZE`, `$EOS_ID`, `$SPECIAL_START`, `$SPECIAL_END` | the shard tokenizer's values | p1536 today; indic3 (V = 1,287,967, EOS 130,822) once item 2 lands |
| `$FORCED_ROWS`, `$FORCED_START`, `$FORCED_PLACEHOLDERS` | the forced placeholder rows (#1522) | indic3: 12, 1131072, the dictionary's `spec.json` or `MANIFEST.json`; p1536: leave all three out |
| `$PACK_TABLE` | the pack metadata table | the run's `pack_metadata.json` |
| `$SAMPLE` | the verify sample: one part per pack whose cleaned part is kept | `$RUN/verify_sample.json`, step 2 |
| `$FINISH_CONFIG` | `finish_data_a.py`'s config: the values above as JSON | steps 5 to 8 |

## 0. Before the run: everything pinned

- Cleaner: `pins_v1.json` and `clean.json` at the approved version (v1.4 is in progress: #1450, #1463).
- Tokenizer, dictionary and encoder: the shards stage's values above (indic3 integration: #1519 part 2).
- Stages file: filled from `teams/02-data-b/pipeline/stages_team1_template.json` (#1534: every tokenizer value is a placeholder;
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

`stream_v1.py make-queue … --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv` (#1471).
**Check:** every queue line has `lane` and `lane_cap_b` from the caps table (R2b refuses a queue without lanes, and with
`lanes_file` a lane or cap that differs from the table).

Then, once, before the stream (Team 1): the verify sample.

```bash
python -I teams/01-data-a/pipeline/verify_sample.py plan --queue $QUEUE --out $RUN/verify_sample.json
```
One part per pack, the first part by id (TSAI on #1546, 7 Dec): the only parts whose cleaned output is kept, for step 8's
`verify_shards.py --final`. The stages read it from `$RUN`, and `finish_data_a.py` checks that it is still the rule's
choice for the queue. **Check:** one part for every pack of the queue.

## 3. Stream the parts (workers; TSAI / Team 7)

The workers' boot command (`stream_v1.py run --queue $QUEUE --stages $STAGES_FILE --worker-class … --store $S3_STORE …`):
per part, clean (with MinHash signatures), then shards (`run_shards.py --no-f2` with the tokenizer values), then
`keep_sample` (`verify_sample.py keep`: the shards output passed on unchanged, plus, for a sampled part only, the Parquet
the shards stage read as `final_sample/`; its `--final` is that stage's input folder, `{in}/../00-clean` with no
F2 stage), upload, and the `done/` marker last. Every worker's `run_shards.py` runs
`verify_shards.py` on its part's shards against its cleaned part before the upload. Nothing for Data A to run here.

## 4. Sync the store down (TSAI)

Copy `$S3_STORE` to `$STORE`: every `out/<part id>/` (shards, part manifests under `parts/`, `shards_summary.json`,
signature files under `minhash/`) and `done/`, plus `queue.jsonl`.

## Steps 5 to 8 as one command (Team 1)

```bash
python -I teams/01-data-a/pipeline/finish_data_a.py --config $FINISH_CONFIG --plan   # check the config, print the commands
python -I teams/01-data-a/pipeline/finish_data_a.py --config $FINISH_CONFIG
```
It runs the store check (step 5's `part_invariants.py`), R2b, the reconcile check and stamp, the stamped check,
`verify_shards.py --final` on the sampled parts, and last the sync of the stamped part manifests back up with the S3
read-back of the whole store (`s3_readback.py --sync-stamped`, steps 7 and 8), in that order. It stops at the first failure, checks that each step follows
from the one before (the parts count, the queue's sha256, the drop list's sha256 in every report), and writes one receipt,
`<out>/finish_receipt.json`, for the run record (rewritten after every step; `status` `complete` or `failed` with the step
and the reason). Resume: run the same command again (the sync uploads only the stamped manifests, whose bytes differ
from the upload list; a second run uploads the same bytes again). The bucket's credentials come from boto3's own chain. With `"s3": null` the
last step does not run (the receipt records it as `skipped`): then sync `parts/**` up and run step 8's `s3_readback.py` by
hand. Step 5's read-back before dedup is not in it. The config (every key required, no defaults; a relative path is from
the repository root):

```json
{"store": "$STORE", "queue": "$QUEUE", "r2b_config": "$R2B_CONFIG", "run_of_record": "$RUN_OF_RECORD",
 "expect_pins": "$PINS", "pack_table": "$PACK_TABLE", "verify_sample": "$SAMPLE", "out": "$CHECKS", "s3": "$S3_STORE",
 "shards": {"tokenizer": "$TOKENIZER", "tokenizer_sha256": "$TOKENIZER_SHA256", "vocab_size": $VOCAB_SIZE,
            "eos_id": $EOS_ID, "special_start": $SPECIAL_START, "special_end": $SPECIAL_END,
            "forced_rows": $FORCED_ROWS, "forced_start": $FORCED_START, "forced_placeholders": "$FORCED_PLACEHOLDERS"}}
```
`special_start`, `special_end` and the three forced values may be `null` (not passed; p1536: the forced three are
`null`). The steps below say what each step runs and checks.

## 5. Store checks, before dedup (Team 1)

```bash
python -I teams/01-data-a/pipeline/part_invariants.py --store $STORE --queue $QUEUE \
    --run-of-record $RUN_OF_RECORD --expect-pins $PINS --out $CHECKS/invariants_before
python -I teams/01-data-a/pipeline/s3_readback.py --store $STORE --queue $QUEUE --s3 $S3_STORE --out $CHECKS/readback.json
```
**Check:** no problems. `part_invariants.py` checks coverage (every queued part done and uploaded, nothing extra), the
pins (present, one value across the run, the approved ones), the balances and links, and every uploaded file's sha256.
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
back, step 8). By hand, only with `"s3": null`: sync `parts/**` up.
**Check:** both exit 0. Exit 1 means the drop list and the parts disagree (a part the drop list did not read, a part
with no shards, a cleaned sha256 the drop list did not sign, another drop list already named): stop and report, do not
stamp.

## 8. Final checks (Team 1)

```bash
python -I teams/01-data-a/pipeline/part_invariants.py --store $STORE --queue $QUEUE --drop-list $R2B_OUT/drop_list.csv \
    --stamped --run-of-record $RUN_OF_RECORD --expect-pins $PINS --out $CHECKS/invariants_after
for p in <the sample's parts>; do
  python -I teams/01-data-a/shards/verify_shards.py --out "$STORE/out/$p" --final "$STORE/out/$p/final_sample" \
      --tokenizer $TOKENIZER --tokenizer-sha256 $TOKENIZER_SHA256 \
      --vocab-size $VOCAB_SIZE --eos-id $EOS_ID --special-start $SPECIAL_START --special-end $SPECIAL_END \
      [--forced-rows $FORCED_ROWS --forced-start $FORCED_START --forced-placeholders $FORCED_PLACEHOLDERS] \
      --pack-table $PACK_TABLE
done
```
Then, after the stamped manifests are synced up (`finish_data_a.py` does both in its last step):
```bash
python -I teams/01-data-a/pipeline/s3_readback.py --store $STORE --queue $QUEUE --s3 $S3_STORE --sync-stamped     --out $CHECKS/s3_readback/receipt.json
```
**Check:** `part_invariants.py --stamped`: every part manifest names this drop list, applied, and every listed copy is a
written document of its part (the loader can match every row). `verify_shards.py`, on the sampled parts: 0 problems (files and
their sha256, the `.bin` header with the tokenizer sha256, ids below the vocabulary, the only special id the EOS at each
document's end, the forced rows, the pack fields, the settings recorded in the summary, and each shard's first and last
document against the part's cleaned output).

`s3_readback.py`: `verified` true, every queued part covered, and `counts.restamped` equal to the queue's part count, so
every stamped part manifest is in S3 with its new bytes. It reads every object on each done marker's upload list, and the
marker, back from S3. `stream_v1.py`'s read-back checks each object once, at upload; this one catches a later overwrite or
delete.

**Why a sample (TSAI on #1546, 7 Dec).** A streamed shard folder is checked against the data it was made from (`--final`),
and `stream_v1.py` deletes a part's local folders after the upload, so the cleaned parts are not in the store. The full
check is skipped: each worker already verifies its shards before the upload, and #1540 re-encodes the first and last
document of every piece. The cleaned parts are not all kept. One part per pack, the first part by id, is kept
(`final_sample/`, step 3) and checked here. `finish_data_a.py` writes the choice (the rule, the sample file's sha256,
`{pack: part}`) and each sampled part's result in the receipt. **If any sampled part fails, the stage stops: tell the
team channel which part and why** (the receipt's `reason`, `logs/verify_shards.log`).

## 9. Hand over to Team 6

`drop_list.csv` and its sha256, `global_dedup_summary.json`, `reconcile.json`, and the two `part_invariants` reports.
Team 6's loader applies the drop list at read time by `(pack_id, split, part, doc_id)` (#1322); its `config_sha256`
includes the drop list's sha256, so a resumed run with another list is refused.

## If something fails

| Where | What it means | What to do |
|---|---|---|
| 5, `part_invariants` (before) | a part missing, not uploaded, or with other pins | fix the stream (rerun the part); do not dedup a store that fails |
| 5, `s3_readback` | an uploaded object differs from its manifest | re-upload that part |
| 6, R2b refuses at plan | the store or queue is not complete, a lane or cap differs from the caps table, a signature file's sha256 is wrong | fix the input; rerun the same command (finished jobs are kept) |
| 6, `failed_invariants` | the drop list breaks an invariant | report it with the summary; do not reconcile |
| 7, exit 1 | the drop list and the parts disagree | report; do not stamp |
| 8, `part_invariants --stamped` | a stamped manifest not synced up | sync `parts/**` up again |
| 8, `s3_readback` after the sync | an object in S3 differs from the upload list, is missing, or a stamped manifest is not there with its stamped bytes (`restamped` below the part count) | rerun `finish_data_a.py` (the sync uploads the stamped manifests again); an object other than a part manifest that differs: re-upload that part's object from the worker's record, and report |
| 8, `verify_shards` on the sample | a sampled part's shards do not match its kept part, or a sampled part has no `final_sample/` | stop; tell the team channel which part (the receipt's `reason`); do not hand over |
| `finish_data_a.py` refuses the config | the sample is not the rule's choice for the queue (the queue changed after step 2) | make the sample again from this queue only if no part has streamed yet; otherwise report |
