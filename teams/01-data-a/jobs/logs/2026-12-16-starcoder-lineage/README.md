# T01: shard sidecars keep the repository and file of starcoderdata and commitpackft documents (16 Dec 2026)

The six `code-*` packs read `bigcode/starcoderdata` (Team 02's converter rows and stage files, `e7aa14d7`). That dataset
names a document's repository and file `max_stars_repo_name` and `max_stars_repo_path`.

`shards/shard_writer.py`'s `source_lineage` keeps only the meta fields in `ATTR_KEYS`, and neither name was in it. So:
- every starcoderdata document got `source_attrs` null and no `source_parent`;
- `verify_shards.py` had no `REQUIRED_ATTRS` row for the dataset, so `--require-lineage` still passed, and the six stage
  files run with it.

Each pack's licence in `shards/pack_table.json` says "attribution required", yet the shards kept no attribution.
`bigcode/commitpackft` (`cadj-commits`) kept `license` and `lang`, but lost `repos`, `old_file` and `new_file`.

## What changed

- **`teams/01-data-a/shards/shard_writer.py`:**
  - `ATTR_KEYS` adds `max_stars_repo_name`, `max_stars_repo_path`, `repos`, `old_file`, `new_file` and `commit`.
    `max_stars_count` (a star count) is not kept.
  - For starcoderdata, `source_parent` is `repo_name:<max_stars_repo_name>`. `repo_id`, then `repo_name`, still come
    first, with main's rule (the key is present).
  - For commitpackft, `source_parent` is `repo_name:<owner/name>` when `repos` holds one distinct name. With several
    names, or a value cut inside a name, there is no parent.
- **`teams/01-data-a/shards/verify_shards.py`:** two `REQUIRED_ATTRS` rows for the release profile (`--require-lineage`):
  - `bigcode/starcoderdata`: `max_stars_repo_name`, `max_stars_repo_path` and `source_parent`;
  - `bigcode/commitpackft`: `license`, `repos`, `new_file` and `commit`.

  The existing test `test_v3_pa001_required_attributes_are_columns_of_the_converter_evidence` checks both rows against the
  converter evidence.
- **`teams/01-data-a/shards/tests/test_streaming_provenance.py`:** 12 new tests. Most run the real `general_to_part_v1`
  on rows shaped like the converter evidence, then the real `run_shards.py --require-lineage`:
  - starcoderdata keeps the repository, the file and `source_parent`;
  - a starcoderdata shard without either field is refused (2 cases);
  - commitpackft keeps `repos`, `old_file`, `new_file`, `license` and `lang`;
  - a commit in one repository, named once or repeated, has it as `source_parent` and keeps its sha (2 cases);
  - a commit in several repositories, or with a value cut inside a name, has no parent (3 cases);
  - a part without `_id` keeps the sha in `source_attrs`;
  - a commitpackft shard without `commit` is refused;
  - the release profile lists both datasets.
- **Job log:** [`real_commitpackft_sample.py`](real_commitpackft_sample.py) counts what the sidecar keeps on a
  `cadj-commits` part.

The commitpackft rules come from a 500-row sample of the `cadj-commits` pack (real rows), sha256 `ce7aba1b…`
([`real_commitpackft.log`](real_commitpackft.log)).
- `repos` names every repository that holds the commit. 112 rows name one, 214 repeat one name with commas
  (`a/b,a/b,a/b`) and 174 name several. The longest value is 300 characters, so longer values were probably cut.
- The part has no `_id`, so its documents have no `source_id`. A part made by today's `general_to_part_v1` has the sha
  as `source_id` (the `cadj-commits` converter row's `id_column` is `commit`); this part has the sha only in `commit`.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1, tokenizers 0.23.1, numpy 2.4.3), on
main at `33f1b039`, on the first commit `2cbb83e7` and on this branch. The copies of main and `2cbb83e7` have no `.git`.

| Run | main | this branch |
|---|---|---|
| the 12 new tests ([`tests.txt`](tests.txt), sections 1 to 3) | 12 failed | 12 passed (on the first commit, `2cbb83e7`: 5 failed, the review's two points) |
| suites that load the writer or the verifier ([`tests.txt`](tests.txt), section 4) | 11 groups: 2,557 passed, 30 skipped | 2,569 passed (the 12 new), 30 skipped; nothing else changes |
| end to end: 20,000 starcoderdata documents ([`e2e_main.log`](e2e_main.log), [`e2e_branch.log`](e2e_branch.log)) | exit 0; none of the 20,000 carries a repository or file, all 20,000 have null `source_attrs` | exit 0; all 20,000 carry both and `source_parent` |
| the same documents without `max_stars_repo_path` | exit 0 | exit 1: "source_attrs of bigcode/starcoderdata lacks max_stars_repo_path" |
| 2,000 commitpackft commits: 1,600 in one repository (400 of them named three times), 400 in two | exit 0; none carries `repos`, `old_file`, `new_file` and `commit` | exit 0; all 2,000 do; the 1,600 have `source_parent`, the 400 have none |
| the 500 real commitpackft rows ([`real_commitpackft.log`](real_commitpackft.log)) | none keeps `repos`, the files or `commit`; no `source_id` | all 500 keep them and `commit`; 326 have `source_parent`; no `source_id` |

## Speed

`source_lineage` runs once per document in the writer, as on main. This change adds 6 names to its key list, one
conditional expression and, for a meta with `repos` and no other repository field, one split of that value.

| Stage | main | this branch |
|---|---:|---:|
| `source_lineage`, 1,000,000 documents, best of 3, two alternating runs ([`timing.txt`](timing.txt)): starcoderdata | 5.25 s, 5.08 s (keeps nothing) | 8.52 s, 8.57 s (keeps the attribution) |
| the same, stack-v3-train | 12.13 s, 12.00 s | 12.36 s, 12.34 s |
| the same, swallow-code-v2 | 10.56 s, 10.35 s | 10.89 s, 10.88 s |
| the same, commitpackft | 8.28 s, 8.26 s (keeps `license` and `lang`) | 11.66 s, 11.37 s (keeps the repositories, files and sha; 800,000 parents) |
| `run_shards.py --require-lineage` on the 20,000 starcoderdata documents, end to end, one run each | 1.20 s | 1.37 s |

- **No Python loops over rows, documents, tokens or pairs:** yes. The writer's per-document call is unchanged in shape.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): no hits.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider --tb=line teams/01-data-a/shards/tests/test_streaming_provenance.py -k 'starcoderdata or commitpackft'
    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests
    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-starcoder-lineage/e2e_starcoder_lineage.py
    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-starcoder-lineage/timing_source_lineage.py
    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-starcoder-lineage/real_commitpackft_sample.py PART.parquet

`PART.parquet` is a `cadj-commits` part with `meta` and `source` columns (the log above used the 500-row sample).

## Not covered

- **No real starcoderdata file and no full commitpackft file:** TSAI's hold of 8 Dec stops downloads and shard runs.
  The starcoderdata rows are shaped like the converter evidence, which names the columns. For commitpackft, only the
  500-row sample was read, through `source_lineage`, not through `run_shards.py`.
- **Shards written before this change:** a starcoderdata or commitpackft shard written before it lacks these attributes,
  so `verify_shards.py --require-lineage` now refuses it. Such a shard has to be written again.
