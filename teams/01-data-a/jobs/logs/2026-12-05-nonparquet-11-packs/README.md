# The 11 non-parquet packs in the cleaner's table and the shards pack table (TSAI, 5 Dec 2026)

TSAI's ask to 01 Data A (5 Dec): the cleaner reads parquet only, and a pack must be in the cleaner's family table
(`clean._FAMILY`) and in the shards pack table. Add the 11 packs that are in neither, with their family: IndicCorpV2 pa, ne,
as, mai, gom, doi and brx (indic); code-swallow-code-v2 and code-opc-annealing (code); math-swallow-math-v2 (math);
sci-pes2o (science, the cleaner's `sci` family). They are the rows of `teams/02-data-b/supply/non_parquet_v1.csv` (#1402)
that cleaner v1.3 does not know. The converters are KE2's and are not in this PR.

## Commits in this PR

1. Cleaner v1.4, the 11 rows in `shards/pack_table.json`, the tests, and the first 11-pack run (9 of 11 packs pass; the 2
   code packs had no lexer).
2. `code-swallow-code-v2: python` in `dedup/overlap_rules.py` (`CODE_LEXERS`, TSAI 5 Dec), its test, the full-sample
   comparison of cleaner v1.3 and v1.4, and the 11-pack run again.
3. To follow: code-opc-annealing's documents per language across its three subsets, its lexer (the language with the
   most documents, TSAI 5 Dec), and the 11-pack run again with all 11 packs. The count reads all 191 files of the pack
   (26.8 GB) at its pinned revision (`scripts/count_opc_languages.sh`) and is still running.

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
| `dedup/overlap_rules.py` | `"code-swallow-code-v2": "python"` in `CODE_LEXERS` (TSAI, 5 Dec); code-opc-annealing follows in commit 3 |
| `dedup/tests/test_code_lexers.py` (new) | Every code pack of the pack table has a lexer Pygments knows (code-opc-annealing apart, until commit 3), the 6 week-2 lexers unchanged, swallow-code-v2 `python`, a code pack without a lexer refused |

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
tokenizers 0.23.1), on this PR's first commit `e7b3e989` with the second commit's changes in the working tree
(`logs/00_env.txt`):

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>
```

1. The run of record `corpus-v1-stream-v13`, built as #1405 built it, now with the pipeline's cleaner v1.4: the input
   manifest and expected inventory are byte-identical to the committed `inputs/`; `prepare_run.py` refuses on the local
   H3 model (not the LaBSE pin; H3 is not run), so the committed `pack_metadata.json` is used; `run_pipeline.py`
   (19.8 s) writes `cfg/clean.json` with the v1.4 pin (`logs/05_cleaner.txt`).
2. `scripts/make_new_parts.py`: one raw part per pack from the fetched bytes, in sample v0's columns, with its
   part-claim-v1 file. An IndicCorp document is one non-empty line (TSAI, 5 Dec); a `.jsonl` or `.json.gz` document is a
   record's `text`. A test input only, not the converter.
3. Each part through the stages of `teams/02-data-b/pipeline/stages_team1_template.json` without F2 (#1392):
   `clean_job.py --claim`, `run_shards.py --no-f2 --first-shard 0 --max-shards 64`, then `verify_shards.py --final` without
   `--allow-no-header-sha`. Neither `run_shards.py` nor `verify_shards.py` is given `--pack-table`, as in the template,
   so both read `shards/pack_table.json`.

| Pack | Docs in, out | Fixed | Tokens | clean / shards / verify (s) | `verify_shards.py` |
|---|---|---|---|---|---|
| `code-swallow-code-v2` | 1, 1 | 0 | 1,982 | 0.77 / 8.24 / 1.02 | 0 problems |
| `ind-as-indiccorp` | 99, 99 | 0 | 7,862 | 0.80 / 4.23 / 0.98 | 0 problems |
| `ind-brx-indiccorp` | 113, 113 | 0 | 11,550 | 0.79 / 4.24 / 0.95 | 0 problems |
| `ind-doi-indiccorp` | 309, 309 | 0 | 10,670 | 0.80 / 4.27 / 0.99 | 0 problems |
| `ind-gom-indiccorp` | 190, 190 | 0 | 8,624 | 0.80 / 4.18 / 0.94 | 0 problems |
| `ind-mai-indiccorp` | 138, 138 | 0 | 10,292 | 0.80 / 4.13 / 0.95 | 0 problems |
| `ind-ne-indiccorp` | 113, 113 | 0 | 8,452 | 0.80 / 4.14 / 0.95 | 0 problems |
| `ind-pa-indiccorp` | 87, 87 | 0 | 8,875 | 0.79 / 4.22 / 1.10 | 0 problems |
| `math-swallow-math-v2` | 31, 31 | 0 | 39,544 | 0.86 / 4.44 / 0.96 | 0 problems |
| `sci-pes2o` | 120, 120 | 2 | 33,965 | 0.81 / 4.63 / 0.98 | 0 problems |
| `code-opc-annealing` | 171 | | | 0.75 / - / - | not run: the clean stage stops (no lexer yet) |

**The code lexers.** The clean job writes each part's MinHash signatures (`"minhash": true` in `pipeline/clean.json`),
and `dedup/overlap_rules.py` needs one Pygments lexer for every code pack (`CODE_LEXERS`), which named the 6 week-2 code
packs only, so the first run stopped both new code packs at clean with `no code lexer configured`. TSAI (5 Dec): add both
in this PR; code-swallow-code-v2 is `python`; for code-opc-annealing, count the documents per language in its three
subsets and use the lexer of the largest; the lexer only shapes the MinHash signature for overlap rules, so a mixed pack
takes one lexer; do not change the other 9 packs. code-swallow-code-v2 now has `python` and passes every stage.
code-opc-annealing waits for its count (commit 3); until then its clean stage stops as before
(`logs/07_clean_train--code-opc-annealing--part-00000.log`). `dedup/tests/test_code_lexers.py` checks that every code
pack of the pack table has a lexer Pygments knows (code-opc-annealing apart, until commit 3).

Wall time 89 s end to end (`logs/11_wall.txt`); the language count (network-bound) ran at the same time.
`logs/10_status.txt` gives each part's three stages; `logs/parts/<part>/` holds its claim, clean job summary, shards
summary, shard manifest and quality report.

## The full-sample comparison: v1.4 cleans the 38 packs exactly as v1.3 does

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/compare_v13_v14.sh <sample v0 dir> <log dir>
```

The 86 parts of tokenizer sample v0 (48 train, 38 held-out; 1,444,766 documents) hard-linked into `build_inventory.py`'s
layout, one input manifest (`c3de2a55…`), then main's `clean_job.py` twice with `pipeline/clean.json`'s settings (4
workers, MinHash on), once with cleaner v1.3 and once with v1.4 (`compare/clean_v13.json`, `compare/clean_v14.json`), and
every output file of the two runs compared byte for byte (`compare/logs/`).

| | v1.3 (`5136c82d`) | v1.4 (`d6e8ee75`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,276 | 1,444,766, 1,410,276 |
| Drop, fix, keep | 34,490, 373,764, 1,036,512 | 34,490, 373,764, 1,036,512 |
| Wall, peak RSS | 2,141 s, 748 MiB | 2,000 s, 962 MiB |

**951 output files each, the same list; 777 byte-identical.** They are every cleaned part (86 Parquet files), every
signature file (`.sig.npy`, `.csig.npy`, `.code.npy`, `.docs.npz`, `.numd.npy`, `.url.npy`, `.wsh.npy`), every audit
file, `cleaned_manifest.json`, `rule_counts.csv` and `rule_examples.csv`. The 174 that differ are JSON records of the run
(`job_state.json`, `job_summary.json`, 86 `minhash/*.json`, 86 `reports/*.json`), and the only fields that differ in them
are times, the cleaner's path and pin, the config's sha256 (which holds the pin), peak RSS, and the pack lists of the two
shared cards in `rule_scope`, which name the 11 in v1.4 (`compare/logs/06_json_fields.txt`).

Both runs shared the laptop with other work (v1.3 with the 11-pack run, v1.4 with the network-bound language count).
`dedup/overlap_rules.py` gained the code-swallow-code-v2 entry while v1.4 was running; that entry is for a pack that is
not in sample v0, and every signature file is byte-identical.

## Speed

- Hardware: one laptop, CPU only.
- Build of `spec_v1_4/clean.py`: 0.6 s. The 11-pack run: 89 s wall, per stage above. The full-sample clean job, 1,444,766
  documents on 4 workers: 2,141 s with v1.3 and 2,000 s with v1.4.
- No Python loops in pipeline code: yes. The cleaner's rules are v1.3's, unchanged; v1.4 adds packs to two pack lists and
  the table. `make_new_parts.py` (a test input) loops over the sampled documents.
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Tests

`tests.txt`. Commit 2: the dedup tests (with `test_code_lexers.py`), the v1.4 tests, `test_pack_table.py` and
`test_clean_job.py`: 754 passed. Commit 1: 3911 passed, 4 skipped; Team 8's clickhouse tests 70 passed, 3 skipped. The 3
failures and 3 errors of commit 1's run read no file this PR changes, and every file they read is the same as on main;
`tests.txt` gives each and its run alone.

## Not done

- code-opc-annealing's lexer in `CODE_LEXERS`, with its documents per language across its three subsets (commit 3), and
  the 11-pack run again with all 11 packs.
- Team 10's licence rows for the 10 packs; the pack table cites the source list until then.
- The converters (KE2).

## Files

| File | What |
|---|---|
| `scripts/run_new_packs.sh`, `scripts/make_new_parts.py` | the 11-pack run and its test input |
| `scripts/compare_v13_v14.sh`, `compare/` | the full-sample comparison: its two configs, both job summaries, and `compare/logs/` |
| `scripts/count_opc_languages.sh` | code-opc-annealing's documents per language (its results follow in commit 3) |
| `logs/` | the 11-pack run: each step's output, with `/usr/bin/time -l`; `logs/parts/<part>/` per part |
| `samples/raw_sha256.txt`, `samples/inspect.txt` | the sha256 of each fetched 64 KB and what it holds |
| `tests.txt` | the test commands and their last lines |

No Parquet, token or signature file is committed.
