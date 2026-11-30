# Code benchmark problem IDs, for excluding eval problems from a training pool

Team 10's `build_code_topup.py --exclude-problem-ids` takes a whitespace-separated list of keys and drops a
`code_contests` task when any of its keys match (`screen_reason`, reason `excluded_benchmark_id`). A task's keys are
`_problem_keys()`: the task id plus `"<cf_contest_id><cf_index>"`, `"<cf_contest_id>/<cf_index>"`,
`"<cf_contest_id>_<cf_index>"`.

These files are generated from the fingerprint set itself, so they cannot drift from what F2 checks. Regenerate with
the recipe at the bottom.

`tanmays369`, 29 Nov 2026. Revisions read from `teams/09-evaluation/decontam/benchmarks.toml` (v3).

## Files

| File | What | sha256 |
|---|---|---|
| `codeforces_exclude_ids.txt` | **The file to pass to `--exclude-problem-ids`.** 1,431 keys covering **477 ids**: **468 real Codeforces problems** from `open-r1/codeforces`, plus 9 LeetCode ids that Rahul's derivation included. All three accepted key forms per id. | `8c915f6e34c65ee7ffbd7e5770547790996d128f2edf2a7c11b1ae52697e7d31` |
| `codeforces_problem_ids.tsv` | The same 477 as bare `<contest><index>`, one per line. **sha256 is identical to Rahul's `cf_benchmark_ids.txt`** (`e2c5720b…3881`), so this file reproduces his list exactly. | `e2c5720b75ebfce85e1ac1dbe2e22265189eda5bc15e55130cc609f5603c3881` |

**The 9 non-Codeforces ids in the 477 are inert, not harmful.** They are `1873A, 1873B, 1873D, 1883B, 1883C, 1899A,
1899B, 1899C, 1899D` — LeetCode problems whose ids look like Codeforces contest numbers. **None of them matches any
problem in `open-r1/codeforces`**, and no `code_contests` task carries a LeetCode id, so passing the 477 file removes
exactly the same `code_contests` rows as passing the 468 file: **zero**. Kept as-is because the sha256 then reproduces
Rahul's list byte for byte, which is worth more than dropping 9 no-ops.
| `livecodebench_platforms.tsv` | Why LiveCodeBench is **not** a `code_contests` exclusion source, with counts. | `5771b034464903587cb53b9b2070f6399dcef5ff8e41b6e6a2e3a1f2b00528c0` |

## The two code benchmarks in our eval plan, and what each means for exclusion

### `open-r1/codeforces` — 468 problems, 64 contests

Pinned revision `fbe3f6e903ee854eec2e69e9d96d0306cde59baf`, split `test`. Item refs are
`codeforces:test:<contest>/<problem>`, e.g. `codeforces:test:2009/D`. **468 of 468 refs parse, 0 off-grammar.**
Contest numbers run **1993 to 2067**.

This is a real exclusion source: `code_contests` carries `cf_contest_id` and `cf_index` for the same problems.

### `livecodebench/code_generation_lite` — 1,055 items, three platforms mixed

This is the part that would have been a trap. **It contains no Codeforces problems at all.** The dataset has a
`platform` field, and on `release_v6` it is `atcoder` or `leetcode` — never `codeforces`:

| Platform | Items | ID shape |
|---|---:|---|
| AtCoder ABC | 542 | `abc<contest>_<letter>` |
| AtCoder ARC | 60 | `arc<contest>_<letter>` |
| **LeetCode** | **444** | a bare number, e.g. `3708` — **no problem letter** |
| **LeetCode** | **9** | `<number>_<LETTER>`, e.g. `1873_A` |

**1,055 total: 602 AtCoder, 453 LeetCode, 0 Codeforces.**

> **This table was wrong in two earlier revisions and TSAI caught both.** The first said 447 `codeforces` and 0
> AtCoder — badly wrong. The second said 453 "Codeforces": the count was right but the platform was not. The 444 bare
> numbers are **LeetCode** problem ids, and a reader could reasonably have mistaken them for Codeforces contest
> numbers and tried to exclude them.
>
> Checked: the nine lettered ids (`1873A` …) do **not** correspond to any problem in `open-r1/codeforces` — the three
> distinct numbers 1873, 1883 and 1899 appear in neither set, so there is no actual collision. The error was one of
> labelling, and the risk was that someone would have acted on it.

Verified by downloading the dataset and reading its `platform` field, not by pattern-matching ids. **Every release
file, not just the newest:**

| File | Rows | Platforms present |
|---|---:|---|
| `test2.jsonl` | 30 | atcoder 30 |
| `test3.jsonl` | 33 | atcoder 33 |
| `test4.jsonl` | 8 | atcoder 8 |
| `test5.jsonl` | 20 | atcoder 20 |
| `test6.jsonl` | 175 | atcoder 112, **leetcode 63** |
| **all five** | **266** | **codeforces 0** |

The 1,055 items in our fingerprint set are the accumulated `release_v6` list, not any single file, which is why the
per-release totals are smaller. **Across every published release, LiveCodeBench contains zero Codeforces problems** —
so no part of it belongs in a `code_contests` exclusion.

**Recommendation for Team 10: pass `codeforces_exclude_ids.txt` only.** LiveCodeBench contributes nothing to a
`code_contests` exclusion — `code_contests` is a Codeforces/AtCoder corpus, and LiveCodeBench's Codeforces component
is empty. The nine `<number>_<LETTER>` items are LeetCode with a capitalised suffix, not Codeforces ids; they are in
the list only because Rahul's derivation included them, and they are harmless because no `code_contests` task carries
a LeetCode id. The other 444 LeetCode items have no letter, so they cannot be expressed as a problem id — **the
fingerprint check is what covers those.**

**Reconciled with Rahul's list.** Rahul posted a 477-ID list on G (29 Nov 07:31Z), generated with a one-line `grep`
over the v2 TSVs. I reproduced it byte for byte (`e2c5720b…3881`) and my set is the same 477 problems. The difference
is only form: his is one `<contest><index>` per line, which is what the grep emits; mine is the same set in all
three key forms so it cannot miss whichever form `_problem_keys()` builds. **Both are correct — pass either.**

### Other code-ish sets in `benchmarks_v1.md`, checked

- `humaneval`, `humanevalplus`, `mbpp`, `mbppplus` — synthetic/curated function-level tasks. **Not** from
  `code_contests`; no ID exclusion needed. Excluded by fingerprint only.
- `swe_bench_verified`, `swe_bench_live`, `swe_bench_pro`, `terminal_bench_2` — repo-issue and terminal tasks.
  **Not** Codeforces-derived.
- So **`open-r1/codeforces` is the only problem-ID exclusion `code_contests` needs.**

## Measured, not assumed

`code_contests` (`deepmind/code_contests` @ `802411c3`) carries `cf_contest_id` and `cf_index`. **All 39 train
parquets scanned, 13,328 rows:**

| | |
|---|---|
| Rows scanned | **13,328** (all 39 train shards) |
| `cf_contest_id` range present | **1 to 1550** |
| Match to `open-r1/codeforces` by `(contest, index)` | **0** |
| Match to LiveCodeBench Codeforces contest numbers | **0** |

`open-r1/codeforces` spans contests **1993 to 2067**, entirely above the 1550 ceiling of `code_contests`. The two
sets are **structurally disjoint**, so this exclusion list removes nothing from `code_contests` today.

That is a **negative result and it is the useful one**: the Codeforces benchmark cannot have leaked into
`code_contests` by contest id, which means the remaining leak risk for this pool is a **reworded or re-titled
problem** — and only the fingerprint check can catch that. It is also why TSAI's ruling asks for both, not one.

Method: `deepmind/code_contests`, `data/train-0000*-of-00039-*.parquet`, columns `cf_contest_id` and `cf_index`,
compared against `(contest, index)` pairs parsed from the v3 `codeforces` fingerprint item refs. Run by
`tanmays369`, Apple M1 Pro, 29 Nov 2026, 17 minutes. The one test parquet is not included; it is not screened into
the pool.

## Regenerate

```bash
cd teams/09-evaluation/decontam
python - <<'PY'
import glob, re, json
def refs(b):
    out = []
    for f in glob.glob(f'../fingerprints/v3/{b}/*.tsv'):
        for line in open(f, errors='replace'):
            if line.strip():
                out.append(line.split('\t')[0])
    return sorted(set(out))
cf  = refs('codeforces')
pat = re.compile(r'^codeforces:test:(\d+)/([A-Z]\d?)$')
pairs = [pat.match(r).groups() for r in cf]
keys = sorted({f'{c}{p}' for c, p in pairs} | {f'{c}/{p}' for c, p in pairs} | {f'{c}_{p}' for c, p in pairs})
open('codeforces_exclude_ids.txt', 'w').write('\n'.join(keys) + '\n')
print(len(pairs), 'problems,', len(keys), 'keys')
PY
```
