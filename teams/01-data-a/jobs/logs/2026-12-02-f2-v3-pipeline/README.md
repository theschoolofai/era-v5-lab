# F2 with fingerprints v3 in Data A's pipeline: tests and timed runs (2 Dec 2026)

`teams/01-data-a/pipeline/run_f2_v3.py` runs `spec_v1/run_f2.py` unchanged with G9's set v3 pinned. A pipeline config
selects it with `stages.f2.script`. No existing file changes.

| | sha256 |
|---|---|
| `pipeline/run_f2_v3.py` | `49aa296af7b3f859fc25b8f7223a8124a895402cd8c1c0a33d3ae2f5a8fe6094` |
| `spec_v1/run_f2.py` (unchanged, #599) | `1651b3725357b2a2b684fda6a047cc5697c1331d1b43bb242712f422403af040` |
| `pipeline/f2_pool.py` (unchanged) | `b3d41a5f844ea573a35a826a0f313e006a91c883031a9448b7a328dd275d81e8` |
| set v2 (`fingerprints/v2`) | `2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a` |
| set v3 (`fingerprints/v3`, frozen, #1148; harm test #1136) | `db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150` |

Every run started from the repository root on macOS with Python 3.12, CPU only. F2's workers use `spawn`.

## Tests

```
python3 -B -m pytest -p no:cacheprovider teams/01-data-a/pipeline/tests -q
793 passed, 2 skipped, 7 warnings in 321.34s (0:05:21)
```

That is the whole pipeline suite, including the new `tests/test_run_f2_v3.py`. Output: `tests.txt`.

## Run 1: the whole pipeline on the 1% slice, v2 against v3

The 1% slice of tokenizer sample v0 has 14,450 docs in 86 parts. Each run started cold: clean from the raw parts, in a new
run folder. v2 uses `jobs/2026-11-28-clean-fix-1pct/run.json` unchanged. v3 uses `jobs/2026-12-02-f2-v3-1pct/run.json`,
which differs from it only in `run_id`, `_comment` and `stages.f2.script`.

```
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-11-28-clean-fix-1pct/run.json
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-12-02-f2-v3-1pct/run.json
```

| stage | v2 seconds | v3 seconds |
|---|---:|---:|
| clean | 9.8 | 10.5 |
| overlap | 19.6 | 17.8 |
| dedup | 1.1 | 1.1 |
| apply | 0.1 | 0.1 |
| **f2** (pool, 4 workers) | **31.0** | **36.8** |
| survivor_loss | 0.3 | 0.3 |
| ledger | 0.8 | 0.9 |
| shards | 132.2 | 128.6 |
| reconcile | 0.5 | 0.5 |
| **wall** (`/usr/bin/time`) | **196.0** | **197.0** |
| maximum resident set size | 925.0 MB | 1,129.5 MB |

| | v2 | v3 |
|---|---:|---:|
| dropped by F2 | 14 | 17 |
| final | 14,092 | 14,089 |
| shards written | 48 | 48 |
| failed checks | none | none |

- The stages before F2 give the same counts and the same overlap sha256 in both runs.
- v2's counts match the committed 28 Nov run (`jobs/logs/2026-11-28-clean-fix-1pct/run.txt`).
- v3 drops all 14 of v2's docs and 3 more (`compare_1pct_train.txt`; held-out: no drop in either run):

| pack | doc_id | items matched |
|---|---|---|
| code-cpp | `7436212c12fb6457` | `math:test:1490`, `math:test:1308` |
| code-java | `04b85030fd0fcbef` | `math:test:3623`, `math:test:1640` |
| ind-hi-fw2 | `d122eb15dfc4fb19` | `indic_xparaphrase:train:7808`, `:7809`, `:6532` |

Files:
- `run_1pct_v2.txt`, `run_1pct_v3.txt`: the runner's output and `/usr/bin/time`;
- `show_1pct_*.txt`: `local_trial/show.py`;
- `pipeline_manifest_1pct_*.json`: each stage's record. F2's `code_sha256` is the script's and `set_sha256` the set's.

## Run 2: F2 alone on all of tokenizer sample v0, v2 against v3

The input is all of tokenizer sample v0, uncleaned (Cap1-packs): 86 parts, 1,444,766 docs, in a folder next to the
repository (`../Cap1-packs`, the path the summaries record). Both runs use the same command with 8 workers; v3 adds
`--script`:

```
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_pool.py --inputs ../Cap1-packs --out out/f2v3/full_v2 --workers 8
/usr/bin/time -l python3 -I -B teams/01-data-a/pipeline/f2_pool.py --inputs ../Cap1-packs --out out/f2v3/full_v3 --workers 8 --script teams/01-data-a/pipeline/run_f2_v3.py
```

| | v2 | v3 |
|---|---:|---:|
| wall seconds | 1,259.6 | 1,395.6 (+10.8%) |
| docs per second | 1,147.0 | 1,035.2 |
| maximum resident set size | 888.0 MB | 1,091.1 MB |
| dropped | 2,128 | 2,533 |
| errors | 0 | 0 |

v2's 2,128 drops match the 28 Nov run on the same input (`jobs/logs/2026-11-28-b7-f2-rates-mac`). That run took 917 s, so
this machine's wall time varies from day to day; compare v2 and v3 within this pair only.

v3 drops every doc v2 drops, and 405 more:

| lane | v2 | v3 | added |
|---|---:|---:|---:|
| cadj | 142 | 179 | 37 |
| code | 1,056 | 1,191 | 135 |
| en | 214 | 236 | 22 |
| ind | 360 | 403 | 43 |
| math | 342 | 508 | 166 |
| sci | 14 | 16 | 2 |
| total | 2,128 | 2,533 | 405 |

The 405 added drops, by the benchmark of each one's first item:
- math 279, indic_xparaphrase 43, mmlu_pro 40, humanevalplus 17, mbpp 8, truthfulqa 8, arc_easy 6, mbppplus 2,
  arc_challenge 1, humaneval 1;
- per pack: `compare_full.txt`.

Two patterns, from the item IDs only (no document was read):
- **MATH matches in code packs.** code-cpp has 91 added drops, and its reports name a `math:test` item 138 times. MATH
  items 1490 and 1308, which the 1% run's code-cpp doc matches, are among the five whose matches #1148 traced to C loops
  in `[asy]` drawing code. On #1148, G9 found that `[asy]` is not the general cause and proposed reading `coverage` instead
  of the boolean; that decision is TSAI's.
- **indic_xparaphrase train items.** All 137 indic_xparaphrase items named in v3's reports are from the `train` split.
  #1136's one new gold drop was the same case.

Files:
- `full_v2.txt`, `full_v3.txt`: f2_pool's output and `/usr/bin/time`;
- `f2_summary_full_*.json`: per part, rows, kept, dropped and sha256;
- `compare_full.txt` and `.json`: per pack, docs dropped by v2 only, v3 only or both, matched by doc_id in each part's
  `.f2.json`.

## Speed

- `run_f2_v3.py` adds no loop over rows or documents. F2's per-document check is `run_f2.py`'s, unchanged.
- No GPU code, so no CUDA sync check applies.
- With 8 workers on the full sample, v3's F2 takes 10.8% longer than v2's on the same day. The maximum resident set size
  `/usr/bin/time` reports grows from 888.0 MB to 1,091.1 MB: that is the largest single process (next section).

## Memory: what the figures are

"maximum resident set size" in both tables is `/usr/bin/time -l`'s figure: the peak resident size of the single
largest process of the run (main or one worker). It is not main and all workers together, and the job's total memory
was not measured.
- F2's workers here start by `spawn`, and `f2_pool.py` then loads G9's set in each worker (about 1.1 GB each, its
  docstring). With 4 workers in run 1 and 8 in run 2, several copies are held at once, so the job's total is several
  times the figure in the tables.
- Resident size counts file-backed pages and leaves out pages macOS has compressed, so it is not the process's own
  memory either.
- On Linux the pool forks, and the workers share one loaded set copy-on-write. Resident size then counts the shared
  pages in every worker, so it does not give the job's total there either; that needs PSS summed over main and the
  workers, on a Linux run (follow-up 3 below).

What the figures do show: v3's largest process is about 200 MB larger than v2's, in both runs (925.0 to 1,129.5 MB; 888.0
to 1,091.1 MB). F2 is the only stage that differs between the two runs of each pair.

## Not covered

- `audit/check_shard.py` requires `decontam_set_sha256` to be v2 (line 113). The 48 shard manifests of the 1% v3 run name
  v3, so that check would fail on shards built with v3. This is from reading the code; the audit was not run.
- `spec_v1/f2_rule.py` and `pipeline/pipeline.json` stay on v2. Corpus v1 ran on v2. Which set a later run uses is TSAI's
  decision.
- No document v3 adds was read. This measures what v3 drops, not recall.
- v3.1 and v3.2 were not run.
- `fork` (Linux) was not run.

## Before corpus-v2 adoption (follow-ups)

The review of `97f1a1d1` approved `run_f2_v3.py` as an opt-in F2 option, not as production adoption. The v2 production
pins stay as they are (`spec_v1/f2_rule.py`, `pipeline/pipeline.json`). Before a corpus-v2 run could use v3:

1. **Shard audit.** `audit/check_shard.py` accepts only v2's `decontam_set_sha256` (line 113), so shards built with v3
   fail it. The audit would need to accept the set the run pins; that is a change to a file on main, for its owners.
2. **MATH items in code packs.** v3 adds 91 drops in code-cpp. MATH items 1490 and 1308 match the 1% run's code-cpp doc
   and are among the five that #1148 traced to `[asy]` drawing code. Whether such matches are false positives, and
   whether F2 should read `coverage` instead of the boolean, is TSAI's ruling.
3. **Linux (fork) and resources.** A run on Linux, where the pool forks and the workers share the set: the job's total
   memory (PSS summed over main and the workers) and the wall time, at the worker count a production run would use.
4. **Which set.** v3, v3.1 or v3.2 is TSAI's decision. v3.1 and v3.2 were not run.
