# T01 R7: streaming provenance for the shards stage (4 Dec 2026)

## The problem

TSAI and KE2 found this on a real part. The shards stage (`run_shards.py` → `shard_writer.py` → `provenance.load`)
requires the whole chain to be recorded in `<run>/pipeline_manifest.json`: clean, overlap, dedup, apply and F2, with
`remove_list.csv`, `dedup_groups.csv`, `overlap_summary.json`, `apply_dedup_summary.json` and
`cleaning_pipeline.json`.

The streaming pipeline (`teams/02-data-b/pipeline/stream_v1.py`) works differently:
- it runs clean, F2 and shards per part, in a worker's own folder;
- the cross-part stages (overlap, dedup) run once over all parts afterwards, and `dedup/global_dedup.py` writes ONE
  drop list, which the loader applies;
- shards are not rewritten.

So a streamed part cannot pass provenance today. `provenance.load` stops with "has no record of stage(s) overlap, dedup,
apply". The test `test_the_full_chain_mode_still_refuses_a_part_without_overlap_dedup_and_apply` shows it.

## TSAI's decision, as built

A streaming provenance mode, `--provenance streaming` on `run_shards.py` and `shard_writer.py`. The full-chain mode is
unchanged and stays the default.

| In streaming mode, provenance requires | Where it is checked (`provenance.load_streamed`) |
|---|---|
| the cleaner pin (`cfg/clean.json`, sha) and the part's clean summary | The clean job's `job_summary.json` must:<br>- name the config's `clean_sha256`;<br>- have `config_sha256` = sha256 of `cfg/clean.json`;<br>- have no errors.<br>The part's entry gives the raw sha256, the cleaned sha256, rows, actions and drop reasons. |
| the F2 result for the part (`.f2.json`, set `6d579bdf`) | `<part>.f2.json` must have:<br>- `output_sha256` = the part as it is now;<br>- `input_sha256` = the clean job's `output_sha256`, since F2 reads the cleaned part directly in a stream;<br>- `set_sha256` = `f2_part.SET_SHA256` (`6d579bdf…`, v3.2);<br>- no errors;<br>- rows and kept that match the part. |
| the tokenizer (or dictionary) sha | `shard_writer.py` checks the tokenizer file against `--tokenizer-sha256`, as before. The part manifest records it. |
| overlap, dedup and apply "deferred to the global drop list", with the drop-list version empty | `cleaning_pipeline.json` is `provenance.streaming_record()`: the same bytes for every part of one cleaner config and F2 set. Its dedup block is `deferred` with `drop_list_sha256: ""`. The part manifest has `drop_list: {"sha256": "", "status": "deferred…"}`. |
| a final reconcile step, once after the global dedup job | `shards/reconcile_drop_list.py` names the applied `drop_list.csv` in every part manifest and refuses a mismatch (below). |

**The part manifest.** `shard_writer.py` writes `<shards out>/parts/<split>/<pack>/<part>.json`
(`part-provenance-v1`) for every part that passes provenance, with or without a shard (an emptied part too). It holds
counts, IDs and hashes, never text:
- the raw part's sha256;
- the clean and F2 records;
- the final part's sha256 and rows;
- the tokenizer sha256 and `cleaning_pipeline_sha256`;
- the deferred stages and the drop-list slot.

The shard manifests keep the shard-v1 template exactly. `inputs_sha256`, `cleaning_pipeline_sha256` and
`decontam_set_sha256` are filled the same way as in full mode.

**The reconcile step** (`reconcile_drop_list.py --parts <folder> --drop-list drop_list.csv --global-summary
global_dedup_summary.json --out reconcile.json [--stamp]`). It refuses (exit 1, and nothing is stamped) when:
- the summary is not complete, or does not name this `drop_list.csv` (its sha256);
- a part manifest is not a streamed one, or already names another drop list (a mismatch);
- a part manifest is listed twice;
- the global job read a part that has no part manifest (its shards are missing);
- a part manifest is for a part the global job did not read;
- a part's cleaned sha256 is not the one the global job signed;
- a drop-list row names a part with no manifest.

With `--stamp`, every part manifest whose slot is empty gets the drop list's sha256 (the loader's own identity of the
list, `dataio/mixture/droplist.py`), the summary's sha256 and the rows it drops in that part. A second run changes
nothing.

## The four questions (TSAI's reviewer)

1. **Where is the raw file's sha256 kept once the raw file is deleted?** In the part manifest:
   `parts/<split>/<pack>/<part>.json`, `raw_input.sha256` and `raw_input.part`. It comes from the clean job's
   `job_summary.json`. `stream_v1` uploads only the last stage's folder, which is the shards output, and deletes the
   part's whole work folder after a verified upload. So the part manifest sits in that folder and goes up with the
   shards.

   Each shard manifest also keeps `inputs_sha256` = sha256("<raw sha256> <part>\n"), as in full mode. A part with no
   shard has its part manifest too. Tests:
   - `test_the_shards_stage_writes_a_streamed_part_with_its_part_manifest`;
   - `test_a_part_that_f2_emptied_still_gets_its_part_manifest`.

2. **Does a streamed part produce a `.f2.json`, and what does provenance read from it?** Yes. `f2_part.py` writes
   `<part>.parquet.f2.json` next to the part. Provenance reads:
   - `output_sha256`: must be the part on disk;
   - `input_sha256`: must be the clean job's `output_sha256` for the part;
   - `set_sha256`: must be the pin `6d579bdf…`;
   - `errors`: must be empty;
   - `rows`, `kept` and `dropped_by_f2`: must match the part;
   - `dropped` (doc_ids, benchmark items, offsets): goes into each shard's quality report.

   The part manifest records these fields and the report's own sha256. A missing `.f2.json` stops the part.

   Note: `stages_team1_template.json` names `run_f2_v3.py`, which also writes `.f2.json` but with set v3
   (`db85c9a0…`). Streaming provenance refuses that set, so the F2 stage must be `f2_part.py` (v3.2). Tests:
   - `test_a_streamed_part_passes_with_dedup_deferred`;
   - `test_a_streamed_part_needs_its_f2_report`;
   - `test_a_broken_f2_link_stops_the_part`, 4 cases.

3. **Does the part need the global dedup list before the shards stage?** No. It is named only afterwards, in the
   reconcile step. At part time the shards stage reads no drop list: `dedup.status` is deferred, and
   `drop_list.sha256` is `""` in both the part manifest and `cleaning_pipeline.json`. After `global_dedup.py`,
   `reconcile_drop_list.py --stamp` names the list. A part manifest that already names another list is refused. Tests:
   - `test_reconcile_names_the_applied_drop_list_in_every_part_manifest`;
   - `test_reconcile_refuses_a_part_manifest_that_names_another_drop_list`;
   - `test_reconcile_refuses_parts_that_do_not_match_the_global_job`.

4. **Does `run_shards` handle a part with no local `final/` file?** It needs the part on local disk while it runs. It
   tokenizes the part, and `verify_shards` re-reads each shard's first and last document from it.
   - The stream worker guarantees this: the stages run before the upload, and raw data and local outputs are deleted
     only after a verified upload.
   - A part without a done marker starts again from its download.
   - If the folder holds no part, `run_shards` stops: "no <split>/<pack>/<part>.parquet in …", exit 1, and nothing is
     written. A part whose file is gone is therefore never recorded as done.
   - After the upload nothing needs the local file: the reconcile step reads only the uploaded part manifests.

   Test: `test_no_local_final_part_is_an_error_and_writes_nothing`.

## The shards stage command for a streaming worker (for KE2's `stages_top1m.json`)

`ke2/tokenize-stage-top1m` is not on `theschoolofai/era-v5-lab` (`git ls-remote`), so its `stages_top1m.json` was not
read here. With `stream_v1`'s placeholders, and `00-clean`/`01-f2` being the worker's folders for stages 0 and 1, the
stages are:

```json
{"name": "clean",  "cmd": ["{python}", "-I", "teams/01-data-a/pipeline/clean_job.py", "--config", "<RUN>/cfg/clean.json", "--input-root", "{in}", "--out", "{out}"]},
{"name": "f2",     "cmd": ["{python}", "-I", "teams/01-data-a/pipeline/f2_part.py", "--inputs", "{in}", "--out", "{out}"]},
{"name": "shards", "cmd": ["{python}", "-I", "teams/01-data-a/shards/run_shards.py", "--input", "{in}", "--provenance", "streaming",
                           "--clean", "{in}/../00-clean", "--clean-config", "<RUN>/cfg/clean.json",
                           "--tokenizer", "<p1536 tokenizer.json>", "--vocab-size", "<N>", "--eos-id", "<ID>", "--tokenizer-sha256", "<SHA>",
                           "--dataset-version", "<corpus version>", "--out", "{out}"]}
```

Once the global job has run, over the uploaded parts' manifests:

```
python -I teams/01-data-a/shards/reconcile_drop_list.py --parts <synced parts/ folders> \
    --drop-list <global_dedup out>/drop_list.csv --global-summary <global_dedup out>/global_dedup_summary.json \
    --out reconcile.json --stamp
```

## Evidence

The runs were on one Windows laptop, CPU only: Python 3.12.7, pyarrow 23.0.1, numpy 2.4.3, tokenizers with G6's
baseline tokenizer.

**R7 tests:** `shards/tests/test_streaming_provenance.py`, 24 passed.

**One real part, end to end, as a worker runs it.** The part is `train/code-go/part-00000` of the local sample v0
subset. All the stages are real: the clean job with `pipeline/clean.json`'s pin and MinHash on, `f2_part.py` with the
v3.2 set, the shards stage in streaming mode, `global_dedup.py`, then the reconcile.

| Stage | Result |
|---|---|
| clean (`clean_job.py`, cleaner `d2fc1ee5…`) | 300 rows in, 276 out (24 dropped), 0 errors, 10.4 s |
| F2 (`f2_part.py`, set `6d579bdf…`) | 276 rows, 276 kept, 0 errors; 20.6 s, 16.8 s of it loading the set |
| shards (`--provenance streaming`) | 1 shard, 275 docs (1 left out as secret), 246,266 tokens; `verified: true`; run_id `streaming-f53fc6078c36` |
| part manifest | raw sha256 `c165f0ed…`, cleaned `1980f3fd…`, F2 set `6d579bdf…`, tokenizer `01d968a7…`, drop list `""` |
| `global_dedup.py` (signatures of this one part, `allow_no_manifest`) | complete: 276 documents, 0 dropped |
| reconcile, check only | ok, 1 part "to name" |
| reconcile `--stamp` | ok: the part manifest now names drop list `11360cc5…` (status applied, 0 rows dropped in the part) |

**Full pipeline and shards suites:** see the PR text. They were run on this branch and on main `74db14e0`, on the
same machine.

## Observations for TSAI and KE2 (not changed here)

- **`stream_v1` uploads only the last stage's folder.** The clean stage's MinHash signature files (`00-clean/minhash`,
  R2's input to `global_dedup.py`) are deleted with the work folder unless they are uploaded too. The part manifest
  keeps the clean summary, not the signatures.
- **`stages_team1_template.json` names `run_f2_v3.py`.** It runs set v3, which streaming provenance refuses; use
  `f2_part.py`.
- **The shard folder must be new per part.** A worker's `{out}` is, so one `shards_summary.json` holds one part. The
  reconcile reads the part manifests, not the summaries.
