# T01: a resume past the shard stage checks its recorded shard count against the shard summary (21 Dec 2026)

The Data A lead's re-review of `ec64f11b` on this PR: a resume past the shard stage checked the recorded `counts.shards`
only for being a whole number, not against the saved shard summary. A recorded 0, a negative number or another number
was accepted, and the run then published that number as `totals.shards_written`.

## What changed

- `teams/01-data-a/pipeline/run_pipeline.py`:
  - `Run.check_resumed_shard_count(out, record)`. A resume past the shard stage checks the shard folder against its
    recorded digest first, as before. It then reads that folder's `shards_summary.json` and requires the recorded
    `counts.shards` to be a whole number equal to the shards its written parts list (`listed_shards()`). A recorded
    count that is missing keeps its message ("has no counts.shards"). Any other count stops with "the manifest's shard
    record has counts.shards N, but its shards_summary.json lists M shard(s); rerun from shards".
  - the docstring's CHECKS section.
- `teams/01-data-a/pipeline/tests/test_run_pipeline.py`: one new test with 5 cases (a recorded 0, -1, 3, 2.0 and
  `true`). The same test first resumes once with the count as written, which goes on.
- `teams/01-data-a/pipeline/README.md`: the troubleshooting row of the shard count names the new message.

The digest of a folder leaves out only the fields that change between identical runs (timings, paths, `skipped`). Each
part's `status` and `shards` list are in it, and they are all that `listed_shards()` reads. So the summary a resume
reads is the one the shard stage checked when it recorded the count.

| A resume past the shard stage, with a recorded `counts.shards` | `ec64f11b` | this commit |
|---|---|---|
| equal to the shards its `shards_summary.json` lists | goes on | goes on |
| missing | stops: has no counts.shards | the same |
| 0, -1 or 3 (the summary lists 2) | goes on, and publishes 0, -1 or 3 | stops: rerun from shards |
| 2.0 or `true` | stops, with the message "has no counts.shards" | stops, naming the count |

## The check on real recorded runs (`real_resumes.txt`)

No shard is written for this commit. `scripts/check_real_resumes.py` reads every `pipeline_manifest.json` of the
earlier batch runs kept with the Data A work that records a shard stage. It does what a resume past that stage now does:
the digest check, then `check_resumed_shard_count`.

```text
python3 -I teams/01-data-a/jobs/logs/2026-12-21-shards-count-resume/scripts/check_real_resumes.py <this PR with the commit> <runs folder>
12 recorded shard stages, 12 resume past the count check; 1.9 s
```

Each folder matches its recorded digest, and each recorded count equals what its summary lists: 48 shards in 11 runs of
the 1% sample, 86 in one.

## Speed

- Hardware: one laptop, CPU.
- The check reads one `shards_summary.json` per resume. `listed_shards` is one pass over its parts (86 in the 1% sample
  run). No Python loops over rows, documents, tokens or pairs: yes (`grep_audit.txt`).
- CUDA sync check: not applicable (no GPU code).
- The 12 real resumes, digest checks included: 1.9 s.

## Tests (`tests.txt`, `new_tests_on_pr.txt`)

```text
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests teams/01-data-a/dedup/tests --ignore=teams/01-data-a/pipeline/tests/test_finish_data_a.py -k "not leak"
```

- With this commit: 1655 passed, 9 skipped, 9 deselected (574 s). `test_run_pipeline.py` alone: 306 passed, 2 skipped.
- On `ec64f11b` with this commit's test file: the 5 new cases fail. 0, -1 and 3 do not stop (`DID NOT RAISE`); 2.0 and
  `true` stop, but with the message "has no counts.shards", as the old check refuses any count that is not an `int`.
- Weakened versions of the check: without the comparison with the summary, 0, -1 and 3 fail the test; without the
  whole-number check, 2.0 fails it.
- On main `ef53ff1e` with #2143 and #2168 merged, each with its latest commit (they merge without a conflict). The
  four commits since, up to `11cf1c2f`, change no file these tests read or import:
  `test_run_pipeline.py` 321 passed, 2 skipped.
- The shard tests that run `run_pipeline.py` (`test_pipeline_shards.py`, `test_shard_provenance.py`,
  `test_streaming_provenance.py`, `test_shard_writer.py`): 210 passed with this commit, 210 on `ec64f11b`.
- `test_finish_data_a.py` and the leak tests are left out while #1990 is on hold.

## Not done

- No run reaches the shard stage for this commit. The unit tests cover a resume with the stand-in shard writer, and the
  12 real recorded runs above pass the new check.
