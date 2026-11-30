# RL code pool top-up (proposed): 1,000 verified Codeforces tasks

29 November 2026, rebuilt 30 November. Team 10. Local CPU and Docker (8 workers).

**Status: proposed / NOT for training.** RL data v1 leaves out the Codeforces rows of `code_contests`
(`../rl-data/rebuild_v1/build_v1.py`: "hard limit: Team 9 pool confirmation open"). Using these tasks needs TSAI's four
`#985` conditions, in this order:
1. **Rebuilt 30 November:** the written broken-exponent rule (`broken_exponent`: **871** rows removed) and Team 9's
   477-ID benchmark list (sha256 `e2c5720b...`, **0** rows matched in contests 1–1550).
2. **TSAI storage:** `../jobs/2026-11-29-rl-code-topup-cf-v1.md` is lead-approved (`saitej123`, 30 Nov) for Step 2 storage of this
   rebuilt pool (`402956d1...`, tasks `65f3a345...`, ids `d84acf08...`). **Do not store the 29 November pool
   (`ee7140b0...`): it is replaced.**
3. **Team 9 check on the stored file:** `0 flagged` on the stored `rl-code-topup-cf-v1.pool.jsonl`
   (`402956d1...`).
4. **Training:** the rows stay out of training until (1)–(3) are complete. No v1 file or pin changes here.

## Changes from the 29 November build

- **Bounds written in words** ("does not exceed 105", "from 1 to 106", "less than 230") had passed the rule, which looked
  for operators. Before the examples, a standalone power of ten from 103 to 109 or 1010 to 1018, the large forms
  (`10100000`) and the 2^30 to 2^64 word forms now count as broken. A few literal numbers are dropped with them.
- **Read exclusions:** 26 to 56 ids. Of the 30 added, 21 accept several right answers, 8 do not state what
  decides the answer (puzzle statements, or one that points to another problem) and 1 writes 2^k as `2k`.
- **`build` refuses a manifest without `ids_file_sha256`** (TSAI on `#985`).
- 60 of the 1,059 candidates the 29 November build checked are now screened out.

## Why

| | Tasks |
|---|---:|
| v1 code training pool file (#564) | 3,251 |
| Trained pool after the 66-id free-reward list (`../jobs/2026-11-19-g10-rl-dryrun1.md`, amendment of 23 Nov) | 3,199 |
| ...of which can score (14 have an expected output over 65,536 characters, `../jobs/2026-11-17-dt-then-rl-code.md`) | 3,185 |
| Minimum in Team 10's request (`../docs/data_request_teams1_2_v1.md`, section 3, row 1) | 3,500 |
| Trained pool with this top-up, if approved | 4,199 (4,185 can score) |

## Result

| Step (`../rl-data/build_code_topup.py`) | Tasks |
|---|---:|
| Codeforces rows in the 39 pinned code_contests train files | 7,819 |
| Accepted by the v1 record builder (stdin/stdout, with a statement, 3 tests or more) | 7,631 |
| After the screen (below) | 1,562 |
| After removing copies of non-Codeforces rows (1 `shared_tests`, `hackerearth`) | 1,561 |
| After Team 9's decontamination, full set v2 (283 flagged, 0 canary) | 1,278 |
| Checked in Docker, easiest rating first | 1,042 |
| **Kept** (21 disagreeing references, 12 wrong answer, 6 error, 3 timeout) | **1,000** |

The other 236 clean candidates were not run.

Flagged documents by benchmark (one document can count for more than one): Codeforces 259, LiveCodeBench 152, HLE 8,
GAIA 1.

### Screen removals (first matching rule)

| Reason | Rows |
|---|---:|
| Wording that allows several right answers, or the word "any" where the output or a note is described | 1,559 |
| No Python 3 solution in the source | 1,525 |
| Picture in the problem text before the examples | 1,481 |
| Broken exponent in a bound or formula (`10^5` -> `105`, `2*105`, `-109`, `1018`, `10-6`, `231 - 1`) | 871 |
| Same statement or same tests as an earlier candidate | 145 |
| Interactive | 109 |
| An expected output over 65,536 characters, or all outputs empty | 91 |
| Damaged formula: `109 + 7` where the problem means 10^9 + 7 | 82 |
| Needs a numeric tolerance | 57 |
| Excluded by id after reading (`../rl-data/code_topup_read_exclusions.txt`) | 47 |
| Any letter case accepted (the scorer compares exactly) | 33 |
| In the 2% SFT held-out split by the pack's rule on this statement | 31 |
| Statement without a description | 25 |
| Fewer than 5 tests | 6 |
| Free reward: one fixed output, or the shown examples plus one output passes | 7 |
| On Team 9's 477-ID benchmark list | 0 |

## The 1,000 tasks

| Codeforces rating | 800 | 900 | 1000 | 1100 | 1200 | 1300 | 1400 | 1500 | 1600 | 1700 | 1800 | 1900 | 2000 | 2100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tasks | 145 | 84 | 92 | 56 | 80 | 75 | 66 | 73 | 75 | 64 | 62 | 68 | 51 | 9 |

8 to 20 tests per task (19,919 in all). Statement characters: median 1,639, 95th percentile 2,771, maximum 4,986. Longest
expected output: 28,913 characters. 69 tasks answer only yes or no. Eight pairs are the easy and hard version of one
problem. Same record format and 4 s time limit as v1; `judge` is `codeforces`.
Licence: `rl-code-code-contests` (CC-BY-4.0 tag, allowed by TSAI on 6 November; the problem sites keep their own rights).
Generator: none; problems and solutions are human-written, extra tests are programmatic mutations.

## Checks

- **References and control:** one published Python 3 solution passes twice within 2 s per test (half the limit), no other
  of the task's solutions gives a wrong answer, and the empty program scores 0 with "wrong answer on a test".
  Image: `python@sha256:78387bc3881b8273120a12ebe6c1ab22b018ccc2c9adf565ae1ac9b536e184ea`.
- **Two full runs** (screen to rebuild) gave the same candidate, deduplicated and clean files byte for byte, but **not the
  same 1,000**: 997 tasks are shared, with identical records, and 3 differ. The second run had 6 timeouts against 3
  (1,045 checked, 832 s). The recorded files are the first run's.
- **Rebuild:** `build` from the 39 pinned parquets and `rl-code-topup-cf-v1.ids.txt` (file sha256 `d84acf08...`, sorted
  `ids_sha256` `76272e8f...`) gave the same bytes as `verify` (`"ok": true`, tasks `65f3a345...`, pool `402956d1...`).
- **Decontamination of the final pool file (v2, pinned):** 1,000 rows, 0 flagged, 0 canary.
- **Also with v3** (`#909` at `689c1d01`, not merged; set `3f14c40a...`, 32 benchmarks): 1,000 rows, 0 flagged. This does
  not replace Team 9's check on the stored file.
- **Free-reward audit** (`../rl-data/free_reward_ids.py`): 0 free-reward. **Statement check** (`../rl-data/statement_check.py`): 0 flagged.
- **Overlap**, separate from the builder, against the 5,092 non-Codeforces rows v1 starts from: no shared id, equal
  statement, 20% text overlap or shared test set.
- **Reading:** the output rules of the 328 tasks that were not in the first set of 29 November (`#194`) were read, and
  again those of carried tasks with several values per line, or one value whose rule names no count, extremum or fixed word.
- **Contest ids** run from 2 to 1,550 (Team 9's `open-r1/codeforces` contests are 1993–2067).

## DeepCoder does not fill the gap

`rl-code-deepcoder` is allowed (6 Nov), so it was tried first. `build_deepcoder.py prepare` over all 3,251 rows of the
first PrimeIntellect shard gives 1,349 candidates (Python, 20 tests or fewer). `build_code_topup.py dedup` against all
13,328 code_contests train rows ties **1,330** of them to a row (1,121 to Codeforces rows only, 201 to AtCoder rows only,
8 to other judges or to two judges) and leaves 19. The other four shards were not measured.

```bash
python rl-data/build_deepcoder.py prepare --shard SHARD --scan-rows 3251 --out W/candidates.jsonl
python rl-data/build_code_topup.py dedup --candidates W/candidates.jsonl --code-contests CC --out W/deduped.jsonl \
    --report W/dedup.json
```

## Rebuild

From `teams/10-post-training/`, with CC the folder of the 39 train parquets of `deepmind/code_contests@802411c3` (7.5 GB,
pins in `../rl-data/rebuild_v1/pins_v1.json`) and W a folder outside Git. Python with PyArrow; Docker for `verify`.

```bash
# Team 9's benchmark problem ids (477 lines, sha256 e2c5720b...), from their fingerprint tables:
cat ../09-evaluation/fingerprints/v2/{codeforces,livecodebench}/*.tsv | cut -f1 \
    | grep -oE '[0-9]+[_/][A-Z][0-9]?$' | tr -d '_/' | LC_ALL=C sort -u > W/cf_benchmark_ids.txt
python rl-data/build_code_topup.py screen --code-contests CC --exclude-problem-ids W/cf_benchmark_ids.txt \
    --out W/candidates.jsonl --report W/screen.json
python rl-data/build_code_topup.py dedup --candidates W/candidates.jsonl --code-contests CC --skip-judge codeforces \
    --out W/deduped.jsonl --report W/dedup.json
python sft/decontam_run.py --set rl-code-code-contests --input W/deduped.jsonl --text-field statement --out-dir W/audit
G10_STDIO_RUNNER=docker G10_RL_IMAGE=python@sha256:78387bc3881b8273120a12ebe6c1ab22b018ccc2c9adf565ae1ac9b536e184ea \
python rl-data/build_code_topup.py verify --record W/audit/rl-code-code-contests.record.json --target 1000 --workers 8 \
    --screen-report W/screen.json --dedup-report W/dedup.json --out-dir W/out \
    --manifest rl-data/manifests/rl_code_topup_cf_v1.json
# Without Docker, from the id list:
python rl-data/build_code_topup.py build --code-contests CC --ids W/out/rl-code-topup-cf-v1.ids.txt \
    --manifest rl-data/manifests/rl_code_topup_cf_v1.json --out-dir W/rebuilt
```

Last lines of `verify` and `build` (verify 759.5 s, build 28 s):

```
checked 1042, kept 1000
{"kept": 1000, "checked": 1042, "skipped": {"references disagree": 21, "wrong answer on a test": 12, "error on a test": 6, "timeout on a test": 3}, "target": 1000, "workers": 8, "image": "python@sha256:78387bc3881b8273120a12ebe6c1ab22b018ccc2c9adf565ae1ac9b536e184ea", "max_tests": 20, "reference_time_margin": 0.5, "seconds": 759.5, "outputs": {"rl-code-topup-cf-v1.tasks.jsonl": "65f3a3451ddd2b27497bd59f52167d707d4a8e1bcdd332808c9b1a659dd1cea9", "rl-code-topup-cf-v1.pool.jsonl": "402956d183adc24f6a845f043bf786f71edbff3c416b678bcf529420ad7f150a"}}
{"tasks": 1000, "outputs": {"rl-code-topup-cf-v1.tasks.jsonl": "65f3a3451ddd2b27497bd59f52167d707d4a8e1bcdd332808c9b1a659dd1cea9", "rl-code-topup-cf-v1.pool.jsonl": "402956d183adc24f6a845f043bf786f71edbff3c416b678bcf529420ad7f150a"}, "ok": true}
```

Task, pool and id files stay out of Git, as for v1. `../rl-data/manifests/rl_code_topup_cf_v1.json` holds the counts, tool
hashes and the sha256 of the id list, the task file and the pool file (`{id, text}`, Team 9's format).

## Limits

- Codeforces is also a benchmark source. The fingerprint check finds copied runs of words, not reworded problems. The 444
  numeric LiveCodeBench ids are LeetCode, not Codeforces (Team 9, `#909`); its 9 Codeforces items are on the id list.
- The SFT held-out screen finds a problem only where the statement equals the source text. Overlap with the SFT training
  pack was not measured.
- Most statements were not read in full. The exponent rule matches written forms; a lost exponent in another form (a
  variable's power, for example) may remain, and so may a task with several right answers whose published solutions agree.
- `verify` depends on timing: a solution close to half the time limit can pass in one run and time out in the next. `build`
  from the id list does not rerun the tests, so it reproduces the recorded files exactly.
- Wiring into the training job (`capstone/rl_job_v1.py`, held-out slice) is not done and stays gated on TSAI's 4-step order.
