# T01: a trial on the parts of one split runs past overlap, and --plan checks the only parts (16 Dec 2026)

`stages.clean.only` runs the clean job on some sample parts, for trials. The clean job writes only those parts, so the clean
folder has only their split folders. Overlap's generated config kept the settings' `splits` (`train` and `heldout`), and
`overlap.py` stopped on the missing folder: "missing selected split folder". A trial on train parts alone, or on held-out
parts alone, could not run past overlap. The local trial's configs (`pipeline/local_trial/configs/`) work only because their
six parts span both splits; its README tells a job to edit that list.

`--plan` checked the sample manifest without the `only` parts, so a part the manifest does not hold was found only when the
clean job started.

## What changed

- **`teams/01-data-a/pipeline/stage_args.py`:**
  - `partial()`: in a trial, overlap's generated config gets no expected packs (as before) and, as `splits`, only the
    splits its parts are in, in the settings' order. A part's path starts with its split (`clean_manifest.validate`). When
    none of the parts is in a split overlap reads, the plan stops.
  - `check_manifest()` passes the `only` parts to `clean_manifest.validate`, so a run and `--plan` refuse a part the
    manifest does not hold, before anything is written.
- **`run_pipeline.py`** (docstring) and **`README.md`** (two lines): say so.
- **`tests/test_stage_args.py`:** 10 new cases. Two run `overlap.py` in-process on the generated config of a trial on one
  split's parts, with a clean folder as the clean job leaves it. One lists the settings' splits as heldout, train, so that
  overlap's splits must keep the settings' order (Team 1 review).

A run without `stages.clean.only` is not changed: `partial()` returns nothing, as `PARTIAL` did.

## Results

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1, numpy 2.4.3, scipy 1.18.1, pandas 3.0.1), in
copies of main at `8efea321` and of main with this change (no `.git`).

| Run | main | this branch |
|---|---|---|
| the 10 new cases ([`tests.txt`](tests.txt), sections 1 and 2) | 8 failed (the ninth and tenth, parts of both splits, pass on main too) | 10 passed |
| `pipeline/tests` ([`tests.txt`](tests.txt), section 3) | 1,054 passed, 8 failed (the new cases) | 1,062 passed |
| `partial()` with overlap.py's default order in place of the settings' order ([`tests.txt`](tests.txt), section 4) | | the tenth case fails; the other 61 pass |
| trial on 2 train parts, 22,311 documents (21,811 after cleaning) ([`trials_main.log`](trials_main.log), [`trials_branch.log`](trials_branch.log)) | exit 1 after clean: "missing selected split folder: out/pipeline/gap14-train-only/clean/heldout" | exit 0: overlap reads `["train"]`, dedup removes 16 |
| trial on 5 held-out parts, 2,272 documents (2,175 after cleaning) | exit 1: "missing selected split folder: …/clean/train" | exit 0: overlap reads `["heldout"]`, dedup removes 0 |
| trial on the local trial's 6 parts (both splits), 17,817 documents (17,220 after cleaning) ([`compare_both.txt`](compare_both.txt)) | exit 0 | exit 0; 74 of 91 files identical, the 17 others differ only in times, cache keys and digests made from them |
| `--plan` of the 5 held-out parts plus `train/code-rust/part-00009.parquet`, which the manifest does not hold | exit 0 | exit 1: "requested part(s) are not in the manifest: train/code-rust/part-00009.parquet" |

The trials are the local trial's scenario 3a (clean, overlap and dedup) on tokenizer sample v0 parts already on disk, with
that config's settings files (`pipeline/clean.json`, `dedup/overlap.json`, `dedup/dedup.json`).

## Speed

The change runs once, when the runner builds overlap's config, over the settings' splits (at most 2) and the trial's parts.
Nothing per document changes; the 4 s between main and this branch on the six parts is one run each.

| Run, one each, wall time | main | this branch |
|---|---:|---:|
| trial on 2 train parts | 121.4 s, then exit 1 | 239.9 s (clean, overlap, dedup) |
| trial on 5 held-out parts | 9.2 s, then exit 1 | 21.8 s |
| trial on the 6 parts of both splits | 236.8 s | 241.1 s |

- **No Python loops over rows, documents, tokens or pairs:** yes.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): two hits of the loop pattern, neither over rows or documents.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider --tb=line teams/01-data-a/pipeline/tests/test_stage_args.py
    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests --ignore=teams/01-data-a/pipeline/tests/test_finish_data_a.py -k "not leak"
    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-clean-only-one-split/make_trial.py --parts DIR
    python3 -I teams/01-data-a/pipeline/run_pipeline.py --config out/gap14/train-only.json
    python3 -I teams/01-data-a/pipeline/run_pipeline.py --config out/gap14/heldout-only.json
    python3 -I teams/01-data-a/pipeline/run_pipeline.py --config out/gap14/both.json
    python3 -I teams/01-data-a/pipeline/run_pipeline.py --config out/gap14/plan-typo.json --plan

`DIR` is any folder that holds the sample's parts; [`make_trial.py`](make_trial.py) finds each by its size and sha256 in the
pinned manifest and writes the four configs.

## Not covered

- **The whole sample:** TSAI's hold of 8 Dec stops full runs. The trials use 2, 5 and 6 parts, one run each.
- **After dedup:** the trials stop at dedup, as scenario 3a does; apply, F2 and shards were not run.
- **Dedup's harm check:** `not_testable` in every trial (no gold document is in these parts), so it tested nothing here.
- **`test_finish_data_a.py` and the leak tests:** left out, as they belong to #1990.
