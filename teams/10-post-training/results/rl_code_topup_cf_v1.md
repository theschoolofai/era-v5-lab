# RL code pool top-up (proposed): 1,000 verified Codeforces tasks

29 November 2026. Team 10. Local WSL2 CPU and Docker (8 workers).

**Status: Step 1 complete (`BROKEN_EXPONENT` + 477-ID benchmark exclusion rebuild); proposed / NOT for training yet.** RL data v1 leaves out the Codeforces rows of `code_contests` (`../rl-data/rebuild_v1/build_v1.py`: "hard limit: Team 9 pool confirmation open"). Using these tasks requires all four TSAI `#985` conditions in strict order:
1. **Done (this rebuild):** `BROKEN_EXPONENT` written filter rule (`broken_exponent`: **824** rows removed) + Team 9's 477-ID Codeforces/LiveCodeBench eval exclusion list (`cf_benchmark_ids.txt`, sha256 `e2c5720b...`, `excluded_benchmark_id`: **0** rows matched in `code_contests` contests 1–1550) applied across all 39 pinned parquets, and refreshed manifest hashes recorded (`../rl-data/manifests/rl_code_topup_cf_v1.json`).
2. **Ready for TSAI storage:** `../jobs/2026-11-29-rl-code-topup-cf-v1.md` is lead-approved (`saitej123`) to rebuild and store the pool file and exclusion list on TSAI storage.
3. **Pending Team 9 check on stored file:** once TSAI stores `rl-code-topup-cf-v1.pool.jsonl` (`ee7140b0...`), Team 9 runs its fingerprints (v3) on that stored file and confirms `0 flagged`.
4. **Training gate:** rows stay strictly **out of training** until (1)–(3) are complete. No v1 file or pin changes here.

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
| After the screen (below, incl. `broken_exponent` 824 & 477-ID benchmark list 0) | 1,632 |
| After removing copies of non-Codeforces rows (1 `shared_tests`, `hackerearth`) | 1,631 |
| After Team 9's decontamination, full set v2 (283 flagged, 0 canary) | 1,348 |
| Checked in Docker, easiest rating first | 1,059 |
| **Kept** (29 disagreeing references, 21 wrong answer, 6 error, 3 timeout) | **1,000** |

The other 289 clean candidates were not run.

Flagged documents by benchmark (one document can count for more than one): Codeforces 259, LiveCodeBench 152, HLE 8,
GAIA 1.

### Screen removals (first matching rule)

| Reason | Rows |
|---|---:|
| Wording that allows several right answers, or the word "any" where the output or a note is described | 1,559 |
| No Python 3 solution in the source | 1,525 |
| Picture in the problem text before the examples | 1,481 |
| Broken exponent in bound/formula (`10^5` -> `105`, `2*105`, `-109`, `1018`, `10-6`, `231 - 1`) | **824** |
| Same statement or same tests as an earlier candidate | 149 |
| Interactive | 109 |
| An expected output over 65,536 characters, or all outputs empty | 91 |
| Damaged formula: `109 + 7` where the problem means 10^9 + 7 | 82 |
| Needs a numeric tolerance | 57 |
| Any letter case accepted (the scorer compares exactly) | 33 |
| In the 2% SFT held-out split by the pack's rule on this statement | 32 |
| Statement without a description | 25 |
| Excluded by id after reading (`../rl-data/code_topup_read_exclusions.txt`) | 18 |
| Fewer than 5 tests | 6 |
| Free reward: one fixed output, the shown examples plus one output, or a trivial program passes | 8 |
| Excluded by Team 9 477-ID benchmark list (`cf_benchmark_ids.txt`, `e2c5720b...`) | 0 |

## The 1,000 tasks

| Codeforces rating | 800 | 900 | 1000 | 1100 | 1200 | 1300 | 1400 | 1500 | 1600 | 1700 | 1800 | 1900 | 2000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tasks | 148 | 85 | 95 | 61 | 81 | 78 | 68 | 78 | 78 | 70 | 66 | 70 | 22 |

8 to 20 tests per task (19,915 in all). Statement characters: median 1,623, 95th percentile 2,701, maximum 4,986. Longest
expected output: 28,913 characters. Same record format and 4 s time limit as v1; `judge` is `codeforces`.
Licence: `rl-code-code-contests` (CC-BY-4.0 tag, allowed by TSAI on 6 November; the problem sites keep their own rights).
Generator: none; problems and solutions are human-written, extra tests are programmatic mutations.

## Checks

- **References and control:** one published Python 3 solution passes twice within 2 s per test (half the limit), no other
  of the task's solutions gives a wrong answer, and the empty program scores 0 with "wrong answer on a test".
  Image: `python@sha256:78387bc3881b8273120a12ebe6c1ab22b018ccc2c9adf565ae1ac9b536e184ea`.
- **Rebuild:** `build` from the 39 pinned parquets and `rl-code-topup-cf-v1.ids.txt` (file sha256 `200b460e...`, sorted `ids_sha256` `f6f01c21...`) gave the exact same bytes as `verify` (`"ok": true`, `tasks` `d8a8aed0...`, `pool` `ee7140b0...`).
- **Decontamination of the final pool file (v2):** 1,000 rows, 0 flagged, 0 canary. (Team 9 v3 check runs on the TSAI-stored file in Step 3.)
- **Free-reward audit** (`../rl-data/free_reward_ids.py`): 0 free-reward. **Statement check** (`../rl-data/statement_check.py`): 0 flagged.
- **Contest ids** run from 2 to 1550 (`cf_contest_id` of `open-r1/codeforces` runs `1993–2067`; LiveCodeBench lettered CF items `1873–1899` — `0` matches).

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
python rl-data/build_code_topup.py screen --code-contests CC --exclude-problem-ids ../cf_benchmark_ids.txt \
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

Last lines of `verify` and `build`:

```
checked 1059, kept 1000
{"kept": 1000, "checked": 1059, "skipped": {"references disagree": 29, "wrong answer on a test": 21, "error on a test": 6, "timeout on a test": 3}, "target": 1000, "workers": 8, "image": "python@sha256:78387bc3881b8273120a12ebe6c1ab22b018ccc2c9adf565ae1ac9b536e184ea", "max_tests": 20, "reference_time_margin": 0.5, "seconds": 617.5, "outputs": {"rl-code-topup-cf-v1.tasks.jsonl": "d8a8aed0e42f825918a73133c674ee7f95f16903149ea85459e27ce2f8d3d1c1", "rl-code-topup-cf-v1.pool.jsonl": "ee7140b00c3c0b094717d798b681394ad964a8dcb996a645134f1c8737227dd7"}}
{"tasks": 1000, "outputs": {"rl-code-topup-cf-v1.tasks.jsonl": "d8a8aed0e42f825918a73133c674ee7f95f16903149ea85459e27ce2f8d3d1c1", "rl-code-topup-cf-v1.pool.jsonl": "ee7140b00c3c0b094717d798b681394ad964a8dcb996a645134f1c8737227dd7"}, "ok": true}
```

Task, pool and id files stay out of Git, as for v1. `../rl-data/manifests/rl_code_topup_cf_v1.json` holds the counts, tool
hashes and the sha256 of the id list, the task file and the pool file (`{id, text}`, Team 9's format).

## Limits

- Codeforces is also a benchmark source. The fingerprint check finds copied runs of words, not reworded problems; the 444 LiveCodeBench Codeforces items without problem letters cannot be excluded by ID and rely on Team 9's v3 fingerprint check on the stored pool file (Step 3).
- The SFT held-out screen finds a problem only where the statement equals the source text. Overlap with the SFT training pack was not measured.
- `BROKEN_EXPONENT` screens dropped exponents in constraint/formula context (`<= 105`, `2*105`, `-109`, `1018`, `10-6`, `231 - 1`) in addition to `LOST_MODULUS` (`109 + 7`), removing 824 + 82 rows; most statements were not read in full.
- Wiring into the training job (`capstone/rl_job_v1.py`, held-out slice) is not done and stays gated on TSAI's 4-step order.
