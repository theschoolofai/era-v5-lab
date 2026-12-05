# The 11 non-parquet packs in the cleaner's table and the shards pack table (TSAI, 5 Dec 2026)

TSAI's ask to 01 Data A (5 Dec): the cleaner reads parquet only, and a pack must be in the cleaner's family table
(`clean._FAMILY`) and in the shards pack table. Add the 11 packs that are in neither, with their family: IndicCorpV2 pa, ne,
as, mai, gom, doi and brx (indic); code-swallow-code-v2 and code-opc-annealing (code); math-swallow-math-v2 (math);
sci-pes2o (science, the cleaner's `sci` family). They are the rows of `teams/02-data-b/supply/non_parquet_v1.csv` (#1402)
that cleaner v1.3 does not know. The converters are KE2's and are not in this PR.

## Runs in this PR

**This PR holds the 11-pack run only.** The full-sample comparison of cleaner v1.3 and v1.4 (tokenizer sample v0: 86
parts, 1,444,766 documents, main's `clean_job.py` run once with each cleaner) is still running. Its results will be
committed to this folder when the run is over.

## What changes

| File | Change |
|---|---|
| `spec_v1_4/build/build_clean.py` (new) | Loads spec v1.3's builder from its file, unchanged, and sets two of its settings: the 11 packs in `NO_MEDICINE_PACKS` (with their family) and `CLEANER_VERSION = "1.4"`. The sheet is `spec_v1_3/sheets/specv1_3.md`, read where it is |
| `spec_v1_4/clean.py` (new, built) | Cleaner v1.4, sha256 `d6e8ee750d8394c2…`. It differs from v1.3 in 4 lines: the version, the pack lists of the two shared cards (keys, DA-E3-005; e-mail addresses, DA-F1-007), and the `_FAMILY.update` line. Only those two cards run on the 11, as on the six packs v1.3 registered |
| `spec_v1_4/tests/test_clean_v1_4.py` (new) | The build, the 4-line difference, the 11 against `non_parquet_v1.csv`, every rule and pipeline as in v1.3 apart from the 11, keys and addresses masked on each of the 11, the pipeline pin, the 11 in the pack table |
| `pipeline/clean.json` | The pipeline's cleaner is v1.4 (path and sha256). v1.3 is not rebuilt in place: the run of record `jobs/2026-12-04-corpus-v1-stream-v13` pins `spec_v1_3/clean.py` at `5136c82d` |
| `spec_v1_3/tests/test_clean_v1_3.py` | Its pin test now reads the run of record's `cfg/clean.json`, which keeps v1.3 |
| `shards/pack_table.json` | 11 rows; no existing row changed. Licence and its source: the pack's licence columns in `teams/02-data-b/supply/source_list_v1.csv` at `1675dd2e`, because Team 10's licence table has no row for these packs |
| `shards/tests/test_pack_table.py` | 49 packs and their lane counts, the 7 Indic scripts, the two code rows' language, the source-list licence source for the 11 only |

The 11 rows:

| Pack | Domain (family) | Lane | Language | Script | Licence |
|---|---|---|---|---|---|
| `ind-pa-indiccorp` | indic | indic | pa | Guru | CC-BY-4.0 |
| `ind-as-indiccorp` | indic | indic | as | Beng | CC-BY-4.0 |
| `ind-ne-indiccorp`, `ind-mai-indiccorp`, `ind-gom-indiccorp`, `ind-doi-indiccorp`, `ind-brx-indiccorp` | indic | indic | ne, mai, gom, doi, brx | Deva | CC-BY-4.0 |
| `code-swallow-code-v2` | code | code | python | Latn | apache-2.0 |
| `code-opc-annealing` | code | code | code (it mixes languages, as `cadj-commits` does) | Latn | odc-by |
| `math-swallow-math-v2` | math | math | en | Latn | apache-2.0 |
| `sci-pes2o` | sci | science | en | Latn | odc-by |

**Checked on the source files.** The first 64 KB of 14 source files (one per pack, one per subset of opc-annealing and
swallow-math-v2), fetched at the source list's pinned revisions (`samples/raw_sha256.txt`, `samples/inspect.txt`):
Gurmukhi is 98.7% of pa's letters and Bengali 99.9% of as's; Devanagari is 91.3% to 99.7% of ne, mai, gom, doi and brx's,
the rest mostly Latin. swallow-code-v2's records say `"language": "Python"`. opc-annealing's subsets hold python, java,
cpp, c# and more. Every swallow-math-v2 and peS2o record has English function words.

## The 11-pack run

`scripts/run_new_packs.sh`, end to end from a cold start, one laptop (CPU, Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1,
tokenizers 0.23.1), on main `1e0e03ed` with this PR's changes in the working tree (`logs/00_env.txt`):

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>
```

1. The run of record `corpus-v1-stream-v13`, built as #1405 built it, now with the pipeline's cleaner v1.4: the input
   manifest and expected inventory are byte-identical to the committed `inputs/`; `prepare_run.py` refuses on the local
   H3 model (not the LaBSE pin; H3 is not run), so the committed `pack_metadata.json` is used; `run_pipeline.py`
   (33.5 s) writes `cfg/clean.json` with the v1.4 pin (`logs/05_cleaner.txt`).
2. `scripts/make_new_parts.py`: one raw part per pack from the fetched bytes, in sample v0's columns, with its
   part-claim-v1 file. An IndicCorp document is one non-empty line (TSAI, 5 Dec); a `.jsonl` or `.json.gz` document is a
   record's `text`. A test input only, not the converter.
3. Each part through the stages of `teams/02-data-b/pipeline/stages_team1_template.json` without F2 (#1392):
   `clean_job.py --claim`, `run_shards.py --no-f2 --first-shard 0 --max-shards 64`, then `verify_shards.py --final` without
   `--allow-no-header-sha`. Neither `run_shards.py` nor `verify_shards.py` is given `--pack-table`, as in the template,
   so both read `shards/pack_table.json`.

| Pack | Docs in, out | Fixed | Tokens | clean / shards / verify (s) | `verify_shards.py` |
|---|---|---|---|---|---|
| `ind-as-indiccorp` | 99, 99 | 0 | 7,862 | 1.15 / 6.09 / 1.23 | 0 problems |
| `ind-brx-indiccorp` | 113, 113 | 0 | 11,550 | 1.15 / 5.73 / 1.24 | 0 problems |
| `ind-doi-indiccorp` | 309, 309 | 0 | 10,670 | 1.16 / 5.81 / 1.26 | 0 problems |
| `ind-gom-indiccorp` | 190, 190 | 0 | 8,624 | 1.14 / 5.72 / 1.94 | 0 problems |
| `ind-mai-indiccorp` | 138, 138 | 0 | 10,292 | 1.12 / 5.72 / 1.21 | 0 problems |
| `ind-ne-indiccorp` | 113, 113 | 0 | 8,452 | 1.11 / 5.61 / 1.27 | 0 problems |
| `ind-pa-indiccorp` | 87, 87 | 0 | 8,875 | 1.13 / 5.62 / 1.21 | 0 problems |
| `math-swallow-math-v2` | 31, 31 | 0 | 39,544 | 1.36 / 5.68 / 1.21 | 0 problems |
| `sci-pes2o` | 120, 120 | 2 | 33,965 | 1.15 / 5.67 / 1.19 | 0 problems |
| `code-swallow-code-v2` | 1 | | | 1.09 / - / - | not run: the clean stage stops |
| `code-opc-annealing` | 171 | | | 1.26 / - / - | not run: the clean stage stops |

**The two code packs.** The clean stage stops on both with `ValueError: no code lexer configured for <pack>`
(`logs/07_clean_train--code-*.log`). The clean job writes each part's MinHash signatures (`"minhash": true` in
`pipeline/clean.json`), and `dedup/overlap_rules.py` needs a Pygments lexer for every code pack (`CODE_LEXERS`), which
names the 6 code packs of the week-2 table only. swallow-code-v2 is Python only; opc-annealing mixes languages, and a pack
gets one lexer. TSAI is asked which lexer each should use; until then they are not cleaned.

Wall time 114 s end to end (`logs/11_wall.txt`), while the full-sample comparison used 4 cores of the same laptop.
`logs/10_status.txt` gives each part's three stages; `logs/parts/<part>/` holds its claim, clean job summary, shards
summary, shard manifest and quality report.

## The full-sample comparison (running)

`scripts/compare_v13_v14.sh <sample v0 dir> <log dir>`: the 86 parts of tokenizer sample v0 hard-linked into
`build_inventory.py`'s layout, one input manifest, then main's `clean_job.py` with `pipeline/clean.json`'s settings twice,
once with cleaner v1.3 and once with v1.4, and every output file of the two runs compared byte for byte. Its logs and
result will be committed here when the run is over.

## Speed

- Hardware: one laptop, CPU only.
- Build of `spec_v1_4/clean.py`: 0.6 s. The 11-pack run: 114 s wall, per stage above.
- No Python loops in pipeline code: yes. The cleaner's rules are v1.3's, unchanged; v1.4 adds packs to two pack lists and
  the table. `make_new_parts.py` (a test input) loops over the sampled documents.
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Tests

`tests.txt`: 3911 passed, 4 skipped; Team 8's clickhouse tests 70 passed, 3 skipped. The 3 failures and 3 errors read no
file this PR changes, and every file they read is the same as on main; `tests.txt` gives each and its run alone.

## Not done

- A Pygments lexer in `dedup/overlap_rules.py` for code-swallow-code-v2 and code-opc-annealing (asked of TSAI).
- The full-sample comparison: running; committed here when over.
- Team 10's licence rows for the 10 packs; the pack table cites the source list until then.
- The converters (KE2).

## Files

| File | What |
|---|---|
| `scripts/run_new_packs.sh`, `scripts/make_new_parts.py` | the 11-pack run and its test input |
| `scripts/compare_v13_v14.sh` | the full-sample comparison |
| `logs/` | each step's output, with `/usr/bin/time -l`; `logs/parts/<part>/` per part |
| `samples/raw_sha256.txt`, `samples/inspect.txt` | the sha256 of each fetched 64 KB and what it holds |
| `tests.txt` | the test commands and their last lines |

No Parquet, token or signature file is committed.
