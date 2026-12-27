# DA-C7-005 and DA-C7-004 rebuilt on main after #1849 and #1974 (#1779)

#1849 and #1974 moved main's cleaner pin to `9d9e5b2e…`. This PR is rebased onto main `e4eb028a`, and its pin moves once, to the
combined file:

| | |
|---|---|
| Cleaner | `spec_v1_5/clean.py`, SHA-256 `3ca19182906fc996d5ca86638ad68f4a6fce2c8367539bdc7125a627469c4eff`; main: `9d9e5b2e67ad8f2e43e134cc94c35bd3f7359e77bb3d53ddfe9e55750559cb1b`. `CLEANER_VERSION` stays `"1.5"`. |
| Rule changes | the same two as in [`../2026-12-11-c7-005-narrowed/`](../2026-12-11-c7-005-narrowed/README.md), which ran them at pin `5bd81fdd…` on the main of 12 Dec |
| Environment | one laptop, CPU only, Python 3.12.10 |

IDs, hashes and counts only; no document text.

## Packs that change: `sci-finepdfs` only

- Against main's `clean.py`, this PR changes only the bodies of `DA-C7-005` and `DA-C7-004` (9 lines in, 2 out). Both rules
  are scoped to `sci-finepdfs` only, and `SCOPE` is unchanged.
- [`pack_check.py`](pack_check.py) runs both versions of the two rules on every document of tokenizer sample v0: 1,444,766 documents
  in 38 packs. Only `sci-finepdfs` gives a different result (53 documents for `DA-C7-005`, 47 for `DA-C7-004`, on the raw text,
  outside the pipeline); the other 37 packs give none ([`pack_check.txt`](pack_check.txt)).
- So a run cleaned with main's pin needs `sci-finepdfs` cleaned again after this pin move, and no other pack.

## Results

| Check | main (`9d9e5b2e`) | This PR (`3ca19182`) |
|---|---:|---:|
| `clean_job.py --claim` on `sample-v0/Part_1` (6,011 documents), job wall | 59.39 s (`real` 59.72 s) | 56.21 s (`real` 56.57 s) |
| `clean_job.py --claim`, rows out (dropped; by `DA-C7-005`) | 5,845 (166; 97) | 5,897 (114; 45) |
| `clean_job.py --claim`, `DA-C7-004` fixes | 139 | 162 |
| `clean_job.py --claim`, peak memory | 501 MiB | 514 MiB |
| `DA-C7-005` drops, 6,574 documents (`scan_c7e.py`) | 100 | 45 |
| `scan_c7e.py` wall time (`real`) | 64.29 s | 64.02 s |
| Documents with an `(image-url)` link: fixed, kept (`scan_imgurl.py`) | 31, 25 | 56, 0 |
| `scan_imgurl.py` wall time (`real`) | 62.10 s | 69.86 s |
| Gold harm, C7, 202 gold documents | 3 changed, 1 dropped: FAIL | 3 changed, 0 dropped: FAIL |

- **The same as on 11 Dec:** main's 100 `DA-C7-005` drops and this PR's 45 are the same documents as in
  [`drops_read.csv`](../2026-12-11-c7-005-narrowed/drops_read.csv), and all 45 are labelled body gone. The 56 documents with an
  `(image-url)` link are the 56 of [`imgurl_read.csv`](../2026-12-11-c7-005-narrowed/imgurl_read.csv). The other rules' drops are the
  same on main and in this PR. The gold harm output is the same as at `5bd81fdd` apart from the hash: the 3 changes are `DA-C7-004`'s
  3 gold contradictions.
- **Times:** each run once, in a fresh process, one after the other; the differences are single runs, not a measured cost.

## Tests

From [`tests.txt`](tests.txt): the rule tests, 53 passed; with the pin tests of `test_stream_v1.py`, 87 passed; the cleaner, stream,
onboarding and pipeline tests, 2,283 passed and 11 skipped.

## Files

| File | What |
|---|---|
| [`pack_check.py`](pack_check.py), [`pack_check.txt`](pack_check.txt) | both versions of `DA-C7-005` and `DA-C7-004` on every part of tokenizer sample v0: documents per pack, and per rule the documents whose result differs |
| [`clean_job_main.log`](clean_job_main.log), [`clean_job_pr.log`](clean_job_pr.log) | `clean_job.py --claim` with main's pin and with this PR's, with the claim of [`claim_part1.json`](../2026-12-11-c7-005-narrowed/claim_part1.json) (command line, checkout and the two rows of `rule_counts.csv` added) |
| [`scan_main.log`](scan_main.log), [`scan_pr.log`](scan_pr.log) | the timed drop scans (`scan_c7e.py` of the 11 Dec folder; command line, checkout and cleaner hash added, paths shortened to pack names) |
| [`scan_imgurl_main.log`](scan_imgurl_main.log), [`scan_imgurl_pr.log`](scan_imgurl_pr.log) | the timed image-link scans (`scan_imgurl.py` of the 11 Dec folder; the same additions, and the line of other bare targets replaced by a count, because the targets are pack text) |
| [`harm.txt`](harm.txt) | the gold harm test, `--rule C7`, on main and on this PR (main's run used a copy of main's `clean.py`; its file name is shortened) |
| [`tests.txt`](tests.txt) | the three test runs |

SHA-256 of the original logs: `clean_job_main.log` `55cf441a…`, `clean_job_pr.log` `0392cc1f…`, `scan_main.log` `25340949…`,
`scan_pr.log` `3cf60275…`, `scan_imgurl_main.log` `a9ed0f5d…`, `scan_imgurl_pr.log` `88c34002…`.

## Commands

From the repository root. `DIAG` is the 500-document sci-finepdfs diagnosis pack; `PART1` and `HELDOUT` are the two sci-finepdfs
parts of tokenizer sample v0; `PART1_DIR` is a folder that holds `PART1` as `train/sci-finepdfs/part-00000.parquet`; `SAMPLE_V0` is
the folder of tokenizer sample v0; `MAIN_CLEAN_PY` is a copy of main's `spec_v1_5/clean.py`.

```bash
python3 -I -B teams/01-data-a/jobs/logs/2026-12-15-c7-005-repin/pack_check.py "$MAIN_CLEAN_PY" teams/01-data-a/spec_v1_5/clean.py $(find "$SAMPLE_V0" -name "*.parquet" | sort)
```

```bash
/usr/bin/time -p python3 -I teams/01-data-a/pipeline/clean_job.py --config teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json --claim teams/01-data-a/jobs/logs/2026-12-11-c7-005-narrowed/claim_part1.json --input-root "$PART1_DIR" --out out/claim_pr
```

```bash
/usr/bin/time -p python3 -I -B teams/01-data-a/jobs/logs/2026-12-11-c7-005-narrowed/scan_c7e.py teams/01-data-a/spec_v1_5/clean.py out/c7e_drops_pr.csv "$DIAG" "$PART1" "$HELDOUT"
```

```bash
time python3 -I teams/01-data-a/jobs/logs/2026-12-11-c7-005-narrowed/scan_imgurl.py teams/01-data-a/spec_v1_5/clean.py out/imgurl_docs_pr.csv "$DIAG" "$PART1" "$HELDOUT"
```

```bash
python3 -I -B teams/01-data-a/harmtest/harm_test.py --pack "$DIAG" --gold teams/01-data-a/gold/sci-finepdfs_gold.csv --rules teams/01-data-a/spec_v1_5/clean.py --rule C7 --show 5
```

`out/c7e_drops_pr.csv` and `out/imgurl_docs_pr.csv` hold pack text: keep them out of the repo.
