# T01: the shard auditor checks each document's lineage, and the release profile with --require-lineage (17 Dec 2026)

Every streamed pack stage whose converter writes lineage (`general_to_part_v1`: 58 of the 76 in
`teams/02-data-b/pipeline/stages_packs/`) runs the writer with `--require-lineage`, so `shards/verify_shards.py` checks each
sidecar's lineage: the columns (audit V2, PA-003) and the attributes each source's schema needs (V3-PA-001, `REQUIRED_ATTRS`).
`audit/check_shard.py`, the auditor that checks shards independently of the pipeline, read none of it, and neither did
`audit/check_dictionary_shard.py`, which runs its checks on dictionary shards. A shard whose `.docs.parquet` had a malformed
lineage column, or a document without its source or its source's required attributes, passed the audit.

## What changed

- **`audit/check_shard.py`:** `lineage_rows()`, called on each `.docs.parquet`, with `verify_shards.lineage_problems`' rules:
  - a `.docs.parquet` with a `lineage_version` column must have every lineage column, well formed: the version, a non-empty
    `source_file`, `source_row` and `source_element` null or 0 or more, `source_id` and `source_family` null or text,
    `source_attrs` null or the JSON of an object. A legacy one (no `lineage_version`) passes, and gets no lineage row;
  - `--require-lineage` (`run_checks(require_lineage=True)`) also needs a `source_row` and a `source_family` in every document,
    and in `source_attrs` every attribute `REQUIRED_ATTRS` names for the document's `source_family`; a legacy one fails.
  - The profile (`LINEAGE_VERSION`, `LINEAGE_COLUMNS`, `REQUIRED_ATTRS`) is read from `shards/verify_shards.py`'s literals with
    `ast` (`release_profile()`). Every shard whose sidecar has lineage columns (the writer always writes them) now has one
    more row in its audit. The two checks share one definition, so a source added to the profile (as #2169 adds
    starcoderdata and commitpackft) is checked by both; and the auditor still imports and runs nothing of `shards/`. A profile
    that cannot be read fails the row and says why.
- **`audit/check_dictionary_shard.py`:** `--require-lineage`, passed to `check_shard.run_checks` (production's streamed shards
  are dictionary shards).
- **`pipeline/RUNBOOK_streamed_run.md`**, step 8 (asked in the Team 1 review): the independent audit, `check_dictionary_shard.py`
  on each sampled part's committed upload folder, with `--require-lineage` for the packs in a new variable `$LINEAGE_PACKS`
  (the packs whose shards stage runs the writer with it: 58 of the 76 per-pack stage files). On a streamed part's folder the
  audit needs #2137 (a part's block of shards from `--first-shard`) and #2141 (a sliced validation shard's left-out rows).
- **`tests/audit/test_check_shard_lineage.py`** (a new file: #2090, #2137 and #2141 edit `test_check_shard.py`), 49 tests:
  good and legacy sidecars with and without the profile; each malformed column; a document without its source, without
  its source's attribute, or without `source_attrs`; a source the profile does not list; an unreadable profile; both command
  lines; the auditor against `verify_shards.lineage_problems` on the same 13 sidecars, with and without the profile (they
  must agree); and shards the real writer wrote from stack-v3 rows of the real converter (`test_streaming_provenance`): with
  `license_type` dropped, the auditor fails the shard that the writer's own `--require-lineage` refuses.

## Results

One laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1), in exports of main `5f5e5d46` and of main with this change.

| Run | main | this branch |
|---|---|---|
| the new test file ([`tests.txt`](tests.txt), section 1) | stops at collection: `check_shard` has no lineage rows | 49 passed |
| the real writer's stack-v3 shard, whole and with `license_type` dropped (section 4) | the same 54 rows for both: no lineage row | fails the second with `--require-lineage`, as the writer's own `--require-lineage` refuses it |
| `teams/01-data-a/tests/audit` (section 2) | 287 passed, 2 failed | 336 passed, the same 2 failed |
| the same on main with 17 open PRs merged, this branch applied (section 3) | | 414 passed |
| the runbook's audit step, as written, on the 2 parts of the 4 Dec stream-v13 store, with #2137 and #2141 ([`runbook_step_trial.txt`](runbook_step_trial.txt)) | `--require-lineage`: exit 2 (no such flag) | runs on both parts, one JSON each; the map passes; the flag adds the lineage FAIL of a legacy sidecar; the other 4 FAILs are that run's age, the same on main |
| the shards of a real shard stage run ([`real_shards.txt`](real_shards.txt)) | no lineage row | well formed in 4 of 4; with `--require-lineage`, 15 documents without a source, as `verify_shards.py --require-lineage` finds |

The 2 failures in both are `test_check_shard.py::test_a_real_rollover_run_passes` (an export has no `.git`, so the writer
records an empty `created_by`; on the git merge of section 3 it passes) and the medicine test that #2109 fixes.

## Speed

| `run_checks` on one shard of 100,000 documents of 8 tokens, full lineage, best of 3 ([`timing.txt`](timing.txt)) | main | this branch |
|---|---:|---:|
| without `--require-lineage` | 0.20 s, 0.20 s | 0.43 s, 0.45 s |
| with `--require-lineage` | | 0.45 s, 0.45 s |

The lineage rows take about 0.23 s per 100,000 documents (2.3 microseconds a document): `json.loads` of each document's
`source_attrs` (0.12 s), the parse `verify_shards.lineage_problems` also makes, and reading that column out of Arrow (0.05 s).
Every other lineage check is pyarrow compute over whole columns. The added time grows with the documents, not the tokens: on
a shard of up to 2^26 tokens, reading the `.bin` takes longer than here, and the lineage rows' share is smaller.

- **No Python loops over rows, documents, tokens or pairs, but one:** the pass that reads each document's `source_attrs`, which
  is JSON text. The others are over the profile's names, the lineage columns and the profile's sources.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): every hit explained.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider --tb=line teams/01-data-a/tests/audit/test_check_shard_lineage.py
    python3 -m pytest -q -p no:cacheprovider --tb=line teams/01-data-a/tests/audit
    python3 -I -B teams/01-data-a/jobs/logs/2026-12-17-check-shard-lineage/timing_lineage.py
    python3 -I teams/01-data-a/audit/check_shard.py <shard folder> --require-lineage
    python3 -I teams/01-data-a/audit/check_dictionary_shard.py <shard folder> --dictionary <dictionary folder> --require-lineage

## Not covered

- **Real streamed shards:** TSAI's hold of 8 Dec stops shard runs. The writer's shards here come from the real converter and
  writer on made-up rows (stack-v3's shape), and from the real shard stage on made-up parts.
- **Which audits pass `--require-lineage`:** the auditor does not know which profile a shard was written under (the shard does
  not record it), so the flag is the auditor's call, as it is the writer's. The runbook passes it for the packs in
  `$LINEAGE_PACKS`, taken from the stage files.
- **The runbook step in dictionary mode:** the trial's store holds p1536 shards; `--dictionary $DICT_DIR` was not run there.
- **The runbook step on a part whose shards start past `000000`, or with a sliced validation shard:** both trial parts start at
  `000000` and have no validation shard, so #2137's and #2141's cases were not exercised there; their own tests cover them.
