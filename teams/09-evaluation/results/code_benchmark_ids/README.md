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
| `codeforces_exclude_ids.txt` | **The file to pass to `--exclude-problem-ids`.** 1,404 keys covering 468 problems (64 contests) from `open-r1/codeforces`. All three accepted key forms per problem. | `8d04614bf62af7b41d288838dbbf430fe97850c451ab4ee9a62793e5f343ea09` |
| `codeforces_problem_ids.tsv` | The same 468 problems as `contest<TAB>index`, one per line, for auditing the list by eye. | `708a1bd84d66b1cff2cccc01da4b4aa5cac684e31574e80f6130dfe1e03b088b` |
| `livecodebench_platforms.tsv` | Why LiveCodeBench is **not** a `code_contests` exclusion source, with counts. | `5771b034464903587cb53b9b2070f6399dcef5ff8e41b6e6a2e3a1f2b00528c0` |

## The two code benchmarks in our eval plan, and what each means for exclusion

### `open-r1/codeforces` — 468 problems, 64 contests

Pinned revision `fbe3f6e903ee854eec2e69e9d96d0306cde59baf`, split `test`. Item refs are
`codeforces:test:<contest>/<problem>`, e.g. `codeforces:test:2009/D`. **468 of 468 refs parse, 0 off-grammar.**
Contest numbers run **1993 to 2067**.

This is a real exclusion source: `code_contests` carries `cf_contest_id` and `cf_index` for the same problems.

### `livecodebench/code_generation_lite` — 1,055 items, three platforms mixed

This is the part that would have been a trap. It is **not** a Codeforces set:

| Platform | Items | ID shape |
|---|---:|---|
| AtCoder ABC | 542 | `abc<contest>_<letter>` |
| AtCoder ARC | 60 | `arc<contest>_<letter>` |
| Codeforces | 453 | `<contest>` (444 have **no** problem letter) or `<contest>_<LETTER>` (9 do) |

**602 of the 1,055 items are AtCoder**, which does not appear in `code_contests` at all, so they cannot be excluded
there and do not need to be. For the 453 Codeforces items, only the contest number is available on 444 of them, so
the finest exclusion possible is **by contest**, not by problem — which over-excludes.

**Recommendation for Team 10:** pass `codeforces_exclude_ids.txt` (problem-level, from `open-r1/codeforces`). The
Codeforces contest numbers in LiveCodeBench do **not** appear in `open-r1/codeforces` (measured: 0 shared contests
between the 64 and the 447 distinct numbers), so a contest-level LiveCodeBench exclusion would drop a different set
of problems, not the same ones. If you want that belt-and-braces, say so and I will generate it as a second file
rather than folding it in and making the list harder to audit.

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
