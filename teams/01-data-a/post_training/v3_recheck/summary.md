# v3 recheck after #909 merged (#914 follow-up)

Run on 1 Dec 2026. Team 9 asked on #909 (29 Nov) for #914's v3 check to be repeated on the merged set before Team 10
trains, and #914's review tracked it as a follow-up. Taken over from Sourav, whose eval access (#895) bars him from
Data A F2 and fingerprint work this week.

**Result: no change.** Merged v3 flags the same doc_ids, with the same benchmark items, in every input #914 checked.
No drop list changes, and nothing changes for Team 10.

## What changed in v3 at the merge

| | Checked in #914 | Merged |
|---|---|---|
| Commit | `c2b8e4e7` (#909 in review) | `b9419514` (#909 merge) |
| set_sha256 | `3f14c40a…` | `db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150` |
| Benchmarks | 32 | 35: adds INCLUDE, IndicSentiment, IndicXParaphrase |

The other 32 benchmark folders and `decontam_check.py` (`fd5b31e4…`) are byte-identical between the two commits; the
20 v2 benchmarks are byte-identical in v2 and v3. So any change in results could only come from the 3 new Indic sets.

## Inputs (each rebuilt and byte-identical to the one #914 checked)

| Input | Rows | sha256 | Built by |
|---|---:|---|---|
| RL math pool without the v3 drop list | 109,246 | `bf562d28…` (parquet `56394b30…`) | `build_rl_math_pool.py` at `ba707256` |
| RL math pool v1, as built | 108,638 | `53bc8401…` (parquet `43a7fc0e…`) | `build_rl_math_pool.py` on main |
| oasst2 conversations | 13,851 | `b25003c2…` | `tools/oasst2_profile.py` |
| xlam-function-calling-60k rows | 60,000 | `5fe50e94…` | `tools/xlam_profile.py` (the full xLAM audit, #1068) |

Use pyarrow 23.0.1, the lab pin. With pyarrow 26 the rows are the same, but the parquet bytes and sha256s are not.

## Results

| Input | v3 flagged, #914 | v3 flagged, merged | Same doc_ids and items | Evidence |
|---|---:|---:|---|---|
| Pool without the v3 drop list | 608 (584 MATH, 24 MMLU-Pro) | 608 | yes | `evidence/rl_math_pool_v1_v3_drop_list_recheck.json` (vs `rl_math_pool_v1_v3_drop_list.json`) |
| RL math pool v1 | 0 | 0 | yes | `evidence/rl_math_pool_v1_v3_check.json` |
| oasst2 | 11 | 11 | yes | `evidence/oasst2_v3_check.json` |
| xlam (audit: #1068) | 184 | 184 | yes | `evidence/xlam_v3_check.json` |

In each evidence file only `fingerprints.commit`, `fingerprints.set_sha256` and `what` differ from #914's version.
The 3 new Indic sets flag nothing in any input.

## What this PR changes

- `tools/v3_check.py`: pins the merged set `db85c9a0…`. Without that it refuses the merged set and §7's commands fail.
  The wording changes from "in review" to "merged".
- The three `evidence/*_v3_check.json` files, rerun at `b9419514`.
- `evidence/rl_math_pool_v1_v3_drop_list_recheck.json` (new): the merged set on the pool built without the v3 drop
  list. It shows that the committed drop list is still exact.
- `data_request_reply_v1.md`: "in review" → "merged"; a "Recheck with v3 as merged" paragraph in §1.2; §7's commands
  use the merge commit; the builder reference `d75b6a20`, which isn't on main, is now `ba707256`.
- `tests/test_tools.py`: the sample stderr line uses the merged hash.
- From the review of `af5f787c`: `v3_check.py`'s refusal (wrong set_sha256, partial set, incomplete document
  coverage) is now `check_result()`, with a regression test for each case. Paths are resolved before the checker
  runs with `cwd=export` (a relative path used to point inside the export), with a test that runs `main()` on
  relative paths. The evidence above was made with absolute paths, so it is unaffected. 75 tests pass.

## What it does not change

- `rl_math_pool_v1_v3_drop_list.json` and `build_rl_math_pool.py`'s pin on it (`d164efa2…`, made with `3f14c40a…`).
  The merged set gives the same 608 doc_ids, so a regenerated list would only change its metadata.
- F2's pin in `spec_v1/f2_rule.py` stays on v2. v3 remains a supplementary check.
- No drops in oasst2 or xlam here. The 11 and 184 doc_ids are for whoever stages them (Team 10's SFT freeze).

## Reproduce

From the repo root, with the lab venv and pyarrow 23.0.1:

```bash
P=teams/01-data-a/post_training; T=$P/tools
M=b9419514d9dbf093cdd324cffa753ba97b99c652
git archive $M teams/09-evaluation | tar -x -C <export>
git archive ba707256 teams/01-data-a teams/09-evaluation teams/10-post-training/rl/math | tar -x -C <old>
(cd <old> && python -s $P/build_rl_math_pool.py --out <out_old>)        # pool without the v3 drop list
python -s $P/build_rl_math_pool.py --out <out>                          # pool v1
python -s $T/oasst2_profile.py <work dir> <tmp>/oasst2_profile.json
python -s $T/xlam_profile.py <work dir> <tmp>/xlam_profile.json         # gated: needs accepted terms
python -s $T/v3_check.py <export> $M <out_old>/rl_math_pool_v1_text.parquet $P/evidence/rl_math_pool_v1_v3_drop_list_recheck.json
python -s $T/v3_check.py <export> $M <out>/rl_math_pool_v1_text.parquet $P/evidence/rl_math_pool_v1_v3_check.json
python -s $T/v3_check.py <export> $M <work dir>/oasst2_conversations_text.parquet $P/evidence/oasst2_v3_check.json
python -s $T/v3_check.py <export> $M <work dir>/xlam_rows_text.parquet $P/evidence/xlam_v3_check.json
python -m pytest $P/tests -q                                            # 75 passed
```

The regenerated `evidence/oasst2_profile_v1.json` and `evidence/xlam_profile_v1.json` were byte-identical to the
committed ones (8 and 182 F2 v2 hits; xlam's from #1068), so they are not in this PR.
