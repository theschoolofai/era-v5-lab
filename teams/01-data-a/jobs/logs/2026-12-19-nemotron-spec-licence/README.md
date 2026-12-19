# The release check requires the licence of the three Nemotron Specialized packs (audit of 17 Dec, R5)

`code-nemotron-spec-v1-1`, `en-nemotron-spec-v1-2` and `stem-nemotron-spec-v1` run the release profile (`--require-lineage`), and
every row of their sources carries its own licence. `verify_shards.REQUIRED_ATTRS` had no row for them, so the release check passed
a document whose licence was not kept. The commit adds one row per source, requiring `license` in `source_attrs`, and a test that
every source with a licence column in its converter evidence and the release profile in its stages file requires that column.

## Evidence

- **Every subset has the column.** The Hugging Face dataset viewer's schema of the three datasets (19 Dec): 6 subsets of
  `Nemotron-Pretraining-Specialized-v1`, 5 of `-v1.1`, 4 of `-v1.2`, all with `text`, `license`, `metadata`, `uuid`.
- **The licence differs by subset and is never empty.** The first rows of each subset (717 rows, `first_rows_licence.json`):
  `cc-by-4.0` in most, `cc-by-sa-4.0,gfdl` (share-alike) in Wiki-Rewrite and Scientific-Coding, and
  `cc-by-4.0, additional information: MIT` in Moral-Scenarios.
- **The check, on real rows.** `e2e_lineage_real_rows.py` takes 5 real rows of one subset of each dataset through the meta that
  `general_to_part_v1.py` writes and `shard_writer.source_lineage`, then `verify_shards.lineage_problems` under the release profile:

| | With the licence | With the licence removed |
|---|---|---|
| Before (`e2e_before.log`) | no problem | no problem: the gap |
| After (`e2e_after.log`) | no problem | `source_attrs of nvidia/Nemotron-Pretraining-Specialized-v1 lacks license` |

## Tests

On main `962d5bbc` with this branch's files (one laptop, CPU): `test_streaming_provenance.py` and `test_verify_shards.py`,
152 passed in 474.9 s (`tests.txt`). The new test fails on main with #2169 as it was: `('stem-nemotron-spec-v1', ['license'])`.

```
python3 -m pytest teams/01-data-a/shards/tests/test_streaming_provenance.py teams/01-data-a/shards/tests/test_verify_shards.py -q
python3 -I teams/01-data-a/jobs/logs/2026-12-19-nemotron-spec-licence/e2e_lineage_real_rows.py .
```

Speed: the check already looks up `REQUIRED_ATTRS` for every row; three more keys change nothing. The grep audit has no hits in the
added lines (`grep_audit.txt`).
