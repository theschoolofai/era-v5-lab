# DA-C7-005 and DA-C7-004 rebuilt on main after #2209 (#1779)

#2209 moved main's cleaner pin to `34b4e63e…` (six new packs in the `DA-E3-005` and `DA-F1-007` scopes and `_FAMILY`). This PR
is rebased onto main `5f5e5d46`, and its pin moves once, to the combined file:

| | |
|---|---|
| Cleaner | `spec_v1_5/clean.py`, SHA-256 `e74d03052be6542a9b3773e8f652a8d69b6bb39004c7a08b379a7e6d80d22d90`; main: `34b4e63e7706eb50741d3be2506e3493db03a3b2864b271125f0f53ae0a707fb`. `CLEANER_VERSION` stays `"1.5"`. |
| Rule changes | the same two as in [`../2026-12-11-c7-005-narrowed/`](../2026-12-11-c7-005-narrowed/README.md) (pin `5bd81fdd…`) and [`../2026-12-15-c7-005-repin/`](../2026-12-15-c7-005-repin/README.md) (pin `3ca19182…`) |
| Environment | one laptop, CPU only, Python 3.12.10 |

IDs, hashes and counts only; no document text.

## Packs that change: `sci-finepdfs` only

- Against main's `clean.py`, this PR changes only the bodies of `DA-C7-005` and `DA-C7-004` (9 lines in, 2 out), as on 15 Dec.
  Both rules are scoped to `sci-finepdfs` only, and `SCOPE` is unchanged; #2209's six packs are not in their scope.
- [`pack_check.py`](../2026-12-15-c7-005-repin/pack_check.py) runs both versions of the two rules on every document of tokenizer
  sample v0: 1,444,766 documents in 38 packs. Only `sci-finepdfs` gives a different result; the other 37 packs give none
  ([`pack_check.txt`](pack_check.txt)). The result is the same as on 15 Dec, apart from the run time.
- So a run cleaned with main's pin needs `sci-finepdfs` cleaned again after this pin move, and no other pack.

## Results

| Check | main (`34b4e63e`) | This PR (`e74d0305`) |
|---|---:|---:|
| `clean_job.py --claim` on `sample-v0/Part_1` (6,011 documents), job wall | 54.79 s (`real` 55.16 s) | 54.60 s (`real` 54.96 s) |
| `clean_job.py --claim`, rows out (dropped; by `DA-C7-005`) | 5,845 (166; 97) | 5,897 (114; 45) |
| `clean_job.py --claim`, `DA-C7-004` fixes | 139 | 162 |
| `clean_job.py --claim`, peak memory | 470 MiB | 555 MiB |
| `DA-C7-005` drops, 6,574 documents (`scan_c7e.py`) | 100 | 45 |
| `scan_c7e.py` wall time (`real`) | 60.82 s | 59.79 s |
| Documents with an `(image-url)` link: fixed, kept (`scan_imgurl.py`) | 31, 25 | 56, 0 |
| `scan_imgurl.py` wall time (`real`) | 61.92 s | 66.33 s |
| `DA-C7-004` alone, 6,574 documents, median of 5 alternating runs (`c7_004_timing.py`) | 0.764 s | 0.772 s |
| Gold harm, C7, 202 gold documents | 3 changed, 1 dropped: FAIL | 3 changed, 0 dropped: FAIL |

- **The same as on 11 and 15 Dec:** main's 100 `DA-C7-005` drops and this PR's 45 are documents of
  [`drops_read.csv`](../2026-12-11-c7-005-narrowed/drops_read.csv), and all 45 are labelled body gone. The 56 documents with an
  `(image-url)` link are the 56 of [`imgurl_read.csv`](../2026-12-11-c7-005-narrowed/imgurl_read.csv). The other rules' drops are the
  same on main and in this PR. The gold harm output is the same as at `3ca19182` apart from the hash: the 3 changes are `DA-C7-004`'s
  3 gold contradictions.
- **Times:** each run once, in a fresh process, one after the other; the differences are single runs, not a measured cost. The image-link
  scan was slower with this PR on 15 and 16 Dec; the rule itself is not ([`c7_004_timing.txt`](c7_004_timing.txt): 5 alternating runs
  each, the 56 image-link documents are the only results that differ).

## Speed rule

- **No Python loops over rows, documents, tokens or pairs:** yes. `DA-C7-005` counts the lowercase words of a document under 250
  characters with a built-in `map`, after the length test; `DA-C7-004` gains one alternative in a compiled pattern
  ([`grep_audit.txt`](grep_audit.txt): no loop added to `clean.py`).
- **Static audit:** no sync or slow-call patterns in `clean.py` or the evidence scripts.
- **Sync check:** not applicable, no GPU code. TODO on CUDA: not run.
- **End to end:** the clean stage itself (`clean_job.py --claim` with the run of record's config), timed in the table above.

## Tests

From [`tests.txt`](tests.txt): the rule tests, 53 passed; with the pin tests of `test_stream_v1.py`, 87 passed; the cleaner, stream,
onboarding and pipeline tests, with `test_pack_stages.py`, `test_pack_batch_16dec.py` and `test_release_contract.py`, 2,340 passed,
11 skipped and 2 failed. The 2 failures are #2209's tests of the longmino `.zst` converter: this laptop has no `zstandard` package,
and the same file fails the same way on main.

## Files

| File | What |
|---|---|
| [`pack_check.txt`](pack_check.txt) | both versions of `DA-C7-005` and `DA-C7-004` on every part of tokenizer sample v0 ([`pack_check.py`](../2026-12-15-c7-005-repin/pack_check.py) of the 15 Dec folder): documents per pack, and per rule the documents whose result differs |
| [`clean_job_main.log`](clean_job_main.log), [`clean_job_pr.log`](clean_job_pr.log) | `clean_job.py --claim` with main's pin and with this PR's, with the claim of [`claim_part1.json`](../2026-12-11-c7-005-narrowed/claim_part1.json) |
| [`scan_main.log`](scan_main.log), [`scan_pr.log`](scan_pr.log) | the timed drop scans (`scan_c7e.py` of the 11 Dec folder) |
| [`scan_imgurl_main.log`](scan_imgurl_main.log), [`scan_imgurl_pr.log`](scan_imgurl_pr.log) | the timed image-link scans (`scan_imgurl.py` of the 11 Dec folder); the other bare targets are not shown (pack text) |
| [`c7_004_timing.py`](c7_004_timing.py), [`c7_004_timing.txt`](c7_004_timing.txt) | `DA-C7-004` alone, main's and this PR's, 5 alternating runs each on the same 6,574 documents |
| [`grep_audit.txt`](grep_audit.txt) | the static audit: sync and slow-call patterns, and the loops this PR adds to `clean.py` (none) |
| [`harm.txt`](harm.txt) | the gold harm test, `--rule C7`, on main and on this PR |
| [`tests.txt`](tests.txt) | the three test runs, and the 2 failing tests on main |

Paths in the logs are shortened to the names below when written.

## Commands

From the repository root. `DIAG` is the 500-document sci-finepdfs diagnosis pack; `PART1` and `HELDOUT` are the two sci-finepdfs
parts of tokenizer sample v0; `PART1_DIR` is a folder that holds `PART1` as `train/sci-finepdfs/part-00000.parquet`; `SAMPLE_V0` is
the folder of tokenizer sample v0; `MAIN_CLEAN_PY` is a copy of main's `spec_v1_5/clean.py`. Main's runs ran in a copy of main `5f5e5d46`'s files, this PR's in the
same copy with this PR's files (the logs' "checkout" lines).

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
python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-c7-005-repin/c7_004_timing.py "$MAIN_CLEAN_PY" teams/01-data-a/spec_v1_5/clean.py "$DIAG" "$PART1" "$HELDOUT"
```

```bash
python3 -I -B teams/01-data-a/harmtest/harm_test.py --pack "$DIAG" --gold teams/01-data-a/gold/sci-finepdfs_gold.csv --rules teams/01-data-a/spec_v1_5/clean.py --rule C7 --show 5
```

`out/c7e_drops_pr.csv` and `out/imgurl_docs_pr.csv` hold pack text: keep them out of the repo.
