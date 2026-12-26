# DA-C7-005 narrowed to its card, DA-C7-004 takes `(image-url)` (#1779)

Two changes to cleaner v1.5, both on `sci-finepdfs` only (item 1 and item 3 of #1779):

- `DA-C7-005` (stage 30, drop) dropped every document under 250 characters. Its card (medicine 91 of
  `spec_v1_3/sheets/specv1_3.md`) names only documents whose body is gone: only a title or a header is left. It now drops a
  document under 250 characters only when it also has fewer than 5 lowercase words.
- `DA-C7-004` (stage 30, fix) turns an image link to a missing file, such as `![caption](image1.png)`, into its caption. It missed the
  target `image-url`. It now takes that target too.

IDs, hashes and counts only; no document text.

| | |
|---|---|
| Commit | upstream main `3d7c3f8f` plus this PR (the scans, reading and harm test ran on main `9d8bd683`; `spec_v1_5/` and `clean_job.py` are the same on both) |
| Cleaner | `spec_v1_5/clean.py`, SHA-256 `5bd81fdda533e3dbbcc0c7d5fe4fef6f3a8b81b204dc46472575dfe4281de702`; after commit 1 alone: `685c2ea0…`; main: `caabce25…`. `CLEANER_VERSION` stays `"1.5"`. Rebuilt on main `e4eb028a` after #1849 and #1974: `3ca19182…`, see [`../2026-12-15-c7-005-repin/`](../2026-12-15-c7-005-repin/README.md). |
| Inputs | 6,574 sci-finepdfs documents: the 500-document diagnosis pack, and tokenizer sample v0 (`Part_1` 6,011, `Heldout` 63) |
| Environment | one laptop, CPU only, Python 3.12.10 |

## The changes

`DA-C7-005`:

- A lowercase word is a token between spaces whose letters, after outer punctuation is removed, are all lowercase. A token with a digit,
  an underscore or an inner mark (`7am`, `don't`, `c-d`) is not counted.
- The card's two examples have 0 and 2 lowercase words. The gold document the rule dropped (`b6fd81dbf90b0d17`, a whole short
  certificate) has 13.
- Side effect: a script without case (Chinese, Japanese) has no lowercase words, so a short document in it is still dropped, as before.

`DA-C7-004`:

- The link target `image-url` now counts, in both branches of the rule: a link becomes its caption, and a line of links with no
  caption goes. Case is ignored, as for the old targets.
- A URL, a folder, a plain link and the word in prose are not links to a missing file, so they stay.
- Side effect, as for the old targets: a caption that is only a figure number or a generic word (`Fig. 2`, `Image`) stays as a short
  line of its own.
- Not covered: 3 other bare file names in 2 documents. The 17 links with a full URL are real links and stay.

`SCOPE` is unchanged: both rules run on `sci-finepdfs` only.

## Results

| Check | main (v1.5) | This PR |
|---|---:|---:|
| `DA-C7-005` drops, 6,574 documents | 100 | 45 |
| `(image-url)` links left after cleaning, 6,574 documents | 72 in 56 documents | 0 |
| Documents with an `(image-url)` link: fixed, kept, dropped | 31, 25, 0 | 56, 0, 0 |
| Gold harm, `DA-C7-005` alone, 202 gold documents | 1 dropped (`b6fd81dbf90b0d17`) | 0 |
| Gold harm, C7 family | 3 changed, 1 dropped: FAIL | 3 changed: FAIL |
| `scan_c7e.py` wall time (`real`) | 66.07 s | 62.29 s |
| `scan_imgurl.py` wall time (`total`) | 69.88 s | 62.06 s |
| `clean_job.py --claim` on `sample-v0/Part_1` (6,011 documents), job wall | 63.12 s | 64.14 s |
| `clean_job.py --claim`, rows out (dropped; by `DA-C7-005`) | 5,845 (166; 97) | 5,897 (114; 45) |
| `clean_job.py --claim`, peak memory | 397 MiB | 428 MiB |

- **Other rules:** their drop counts are the same on main and in this PR: `DA-F1-006` 9, `DA-C4-003` 2, `DA-C3-006` 1, the F1 rule 1,
  `DA-C9-002` 29 and `DA-B6-001` 42. No document the change keeps is dropped by a later rule.
- **Commit 2 drops nothing:** it only turns `(image-url)` links into their captions, and none of the 56 documents is dropped.
- **The C7 family's 3 changes** come from `DA-C7-004` on main and in this PR (`4b958ac1f45443b5`, `d0a0a41263e845f5`,
  `eb6ad9726f2d7ddd`). They are gold contradictions, listed in `specv1_3.md`. Commit 2 changes `4b958ac1f45443b5` further (its 3
  `(image-url)` links become captions) and adds no gold document.
  They are followed up as item 2 of #1779: the gold refresh #1847 (open) takes `4b958ac1f45443b5` and `d0a0a41263e845f5`
  out of the sci-finepdfs gold set. Until it merges, the harm test here runs on main's 202-row gold.
- **Near misses:** for `DA-C7-005`, one gold document reaches the rule with fewer than 250 characters, `b6fd81dbf90b0d17`; the narrowed
  rule keeps it. For the new `DA-C7-004` target there are none: the only gold document with an `(image-url)` link is
  `4b958ac1f45443b5`, which the rule changed already.

## The reading

`DA-C7-005`:

- Team 1 read the 49 documents that a limit of 6 would drop, as whole texts: 48 body gone, 1 complete (a short staff table with
  5 lowercase words).
- At the limit of 5, the 45 drops are the 45 read documents with 0 to 4 lowercase words, all labelled body gone
  ([`drops_read.csv`](drops_read.csv)). The 4 read documents with 5 lowercase words are kept: 3 body gone, 1 complete.
- The 51 documents with 6 or more lowercase words are now kept. They were not read.

`DA-C7-004`:

- Team 1 read every line with an `(image-url)` link, 72 lines in the 56 documents, each as v1.5 leaves it and after the change, with
  the lines around it: 72 right, none harm or unsure ([`imgurl_read.csv`](imgurl_read.csv)).
- By what the caption holds: a full figure caption 39, a caption with text after the link 3, a figure number only 9, a short
  description 11, a generic word 10.

The reading sheets hold pack text, so they stay outside the repo.

## Files

| File | What |
|---|---|
| [`scan_c7e.py`](scan_c7e.py) | runs the sci pipeline of a `clean.py` in `_run` order on the inputs, stops at the first drop, counts drops per rule |
| [`scan_main.log`](scan_main.log), [`scan_branch.log`](scan_branch.log), [`scan_commit1.log`](scan_commit1.log) | the timed scans on main, on this PR and at commit 1 alone (paths shortened to pack names; the cleaner's SHA-256 added to this PR's log; SHA-256 of the original logs: `aa3c1d4b…`, `92ab2c52…`, `59c3103c…`). Commit 1 alone and this PR drop the same 45 documents: the two drop lists are byte-identical. |
| [`scan_imgurl.py`](scan_imgurl.py) | counts image links by target form, in the raw text and after the same pipeline, and lists the documents with an `(image-url)` link |
| [`scan_imgurl_main.log`](scan_imgurl_main.log), [`scan_imgurl_branch.log`](scan_imgurl_branch.log) | the two timed image-link scans, main and this PR (header and command line added; the line of other bare targets replaced by a count, because the targets are pack text; SHA-256 of the original logs: `7108192b…`, `edae1f37…`). The `documents read` line names two files only, because two inputs share a file name; the total is right. |
| [`harm.txt`](harm.txt) | the gold harm test, `--rule C7`, on main, at commit 1 and on this PR |
| [`tests.txt`](tests.txt), [`tests_pin_move.txt`](tests_pin_move.txt) | the tests of this PR, before the pin move and after it (the second adds `test_audit_v2_c.py`, which loads the pinned file, and the pin tests of `test_stream_v1.py`) |
| [`claim_part1.json`](claim_part1.json) | the part claim for `sample-v0/Part_1` (`part-claim-v1`: part, SHA-256, bytes, rows) |
| [`clean_job_main.log`](clean_job_main.log), [`clean_job_branch.log`](clean_job_branch.log) | `clean_job.py --claim` on that part with main's pin and with this PR's (the command line and `DA-C7-005`'s row of `rule_counts.csv` added, and `DA-C7-004`'s for this PR; SHA-256 of the original logs: main `670f4874…`, this PR `981571a8…`) |
| [`drops_read.csv`](drops_read.csv) | the 100 documents main drops by `DA-C7-005`: `doc_id`, source (`diagnosis`, `sample-v0/Part_1`, `sample-v0/Heldout`), characters, lowercase words, action on main and in this PR, reader label (blank: not read); no text |
| [`imgurl_read.csv`](imgurl_read.csv) | the 72 lines with an `(image-url)` link: row, source, `doc_id`, line number in the cleaned document, links on the line, reader label; no text |

## Commands

From the repository root. `DIAG` is the 500-document sci-finepdfs diagnosis pack (it holds the gold documents); `PART1` and `HELDOUT`
are the two sci-finepdfs parts of tokenizer sample v0; `PART1_DIR` is the folder that holds `PART1` alone.

```bash
/usr/bin/time -p python3 -I teams/01-data-a/pipeline/clean_job.py --config teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json --claim teams/01-data-a/jobs/logs/2026-12-11-c7-005-narrowed/claim_part1.json --input-root "$PART1_DIR" --out out/c7e-claim/branch 2>&1 | tee out/clean_job_branch.log
```

```bash
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/spec_v1_5/tests/test_clean_v1_5.py teams/01-data-a/spec_v1_5/tests/test_c7_005_narrowed.py teams/01-data-a/spec_v1_5/tests/test_c7_004_image_url.py
```

```bash
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/spec_v1_5/tests teams/02-data-b/pipeline/test_stream_v1.py -k "c7 or clean_v1_5 or audit or pin or Pin"
```

```bash
/usr/bin/time -p python3 -I -B teams/01-data-a/jobs/logs/2026-12-11-c7-005-narrowed/scan_c7e.py teams/01-data-a/spec_v1_5/clean.py out/c7e_drops.csv "$DIAG" "$PART1" "$HELDOUT" 2>&1 | tee out/scan_branch.log
```

```bash
time python3 -I teams/01-data-a/jobs/logs/2026-12-11-c7-005-narrowed/scan_imgurl.py teams/01-data-a/spec_v1_5/clean.py out/imgurl_docs_branch.csv "$DIAG" "$PART1" "$HELDOUT" 2>&1 | tee out/scan_imgurl_branch.log
```

```bash
python3 -I -B teams/01-data-a/harmtest/harm_test.py --pack "$DIAG" --gold teams/01-data-a/gold/sci-finepdfs_gold.csv --rules teams/01-data-a/spec_v1_5/clean.py --rule C7 --show 5
```

`out/c7e_drops.csv` and `out/imgurl_docs_branch.csv` hold pack text: keep them out of the repo.

## Not done

- The full FinePDFs supply (the route of #1796): after TSAI's pipeline hold.
- `DA-C7-004` is still `CANDIDATE`, and its card is unchanged: it names the targets `image` and `image1.png` "or the like".
