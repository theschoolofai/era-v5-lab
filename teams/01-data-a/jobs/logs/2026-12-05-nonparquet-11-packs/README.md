# The 11 non-parquet packs in the cleaner's table and the shards pack table (TSAI, 5 Dec 2026, 08:45 IST)

TSAI's ask to 01 Data A in G1 (5 Dec 2026, 08:45 IST, with the list of 11 at 09:19 IST): the cleaner reads parquet
only, and a pack must be in the cleaner's family table (`clean._FAMILY`) and in the shards pack table. Add the 11 packs
that are in neither, with their family: IndicCorpV2 pa, ne, as, mai, gom, doi and brx (indic); code-swallow-code-v2 and
code-opc-annealing (code); math-swallow-math-v2 (math); sci-pes2o (science, the cleaner's `sci` family). They are the
rows of `teams/02-data-b/supply/non_parquet_v1.csv` (#1402) that cleaner v1.3 does not know. The converters are KE2's
and are not in this PR.

## Commits in this PR

1. Cleaner v1.4, the 11 rows in `shards/pack_table.json`, the tests, and the first 11-pack run (9 of 11 packs pass; the 2
   code packs had no lexer).
2. `code-swallow-code-v2: python` in `dedup/overlap_rules.py` (`CODE_LEXERS`, TSAI in G1, 5 Dec 2026, 10:49 IST), its
   test, the full-sample comparison of cleaner v1.3 and v1.4, and the 11-pack run again.
3. code-opc-annealing's documents per language across its three subsets (all 191 files), its lexer `java` (the language
   with the most documents, TSAI in G1, 5 Dec 2026, 10:49 IST), and the 11-pack run again: all 11 packs pass.
4. The special-token count for the 11 packs (TSAI in G1, 5 Dec 2026, 17:19 IST): 3 packs from #1474, the other 8
   sampled here, with two positive controls. No pack's documents hold a special text.
5. `pipeline/clean.json` back on cleaner v1.3, as on main (section below). The two scripts that ran v1.4 through it name
   v1.4 themselves, and the 11-pack run again: all 11 packs pass, with the same counts.
6. The v1.4 cards (#1463): `U+202F` becomes a plain space on the English, math and science packs, first in each family;
   the full-sample comparison of v1.4 with v1.3 (section "The v1.4 cards" below); `run_new_packs.sh` pins the new v1.4,
   and the 11-pack run again: all 11 packs pass, with the same counts.

## What changes

| File | Change |
|---|---|
| `spec_v1_4/build/build_clean.py` (new) | Loads spec v1.3's builder from its file, unchanged, and sets its settings: the 11 packs in `NO_MEDICINE_PACKS` (with their family), `CLEANER_VERSION = "1.4"`, and the v1.4 cards read after the spec v1.3 sheet (`spec_v1_3/sheets/specv1_3.md`, read where it is), each in front of its family's first rule |
| `spec_v1_4/sheets/specv1_4_cards.md` (new) | The v1.4 cards, in the sheet's layout: `DA-A1-007` (English), `DA-A1-008` (math), `DA-A1-009` (science), `U+202F` to `U+0020` (#1463) |
| `spec_v1_4/clean.py` (new, built) | Cleaner v1.4, sha256 `d6ffe4b680e28878…`. Every rule function of v1.3, byte for byte, and the three cards, each first in its family's pipeline. Outside the rule functions it differs from v1.3 in the version, the pack lists of the two shared cards (keys, DA-E3-005; e-mail addresses, DA-F1-007), the `_FAMILY.update` line, the cards' lines in `SCOPE` and `_RULE`, the English, math and science pipelines, `a1()` and the docstring's rule counts. Only the two shared cards run on the 11, as on the six packs v1.3 registered |
| `spec_v1_4/tests/test_clean_v1_4.py` (new) | The build; v1.3's rule functions unchanged and the lines that differ; the 11 against `non_parquet_v1.csv`; every rule and pipeline as in v1.3 apart from the 11 and the cards; each card first in its family, changing only `U+202F`, keeping the joiners; on every pack v1.3 knows, text with `U+202F` cleaned as v1.3 cleans it with `U+202F` mapped (English, math, science) or as v1.3 does (the rest); keys and addresses masked on each of the 11; `pipeline/clean.json` still on v1.3; the 11 in the pack table |
| `shards/pack_table.json` | 11 rows; no existing row changed. Licence and its source: the pack's licence columns in `teams/02-data-b/supply/source_list_v1.csv` at `1675dd2e`, because Team 10's licence table has no row for these packs |
| `shards/tests/test_pack_table.py` | 49 packs and their lane counts, the 7 Indic scripts, the two code rows' language, the source-list licence source for the 11 only |
| `dedup/overlap_rules.py` | `"code-swallow-code-v2": "python"` and `"code-opc-annealing": "java"` in `CODE_LEXERS` (TSAI in G1, 5 Dec 2026, 10:49 IST) |
| `dedup/tests/test_code_lexers.py` (new) | Every code pack of the pack table has a lexer Pygments knows, the 6 week-2 lexers unchanged, swallow-code-v2 `python`, opc-annealing `java`, a code pack without a lexer refused |

**`pipeline/clean.json` keeps cleaner v1.3** (`5136c82d`, as on main) until G1 and G2 move it together with
`cleaner_sha256` in `teams/02-data-b/pipeline/pins_v1.json` (#1502), whose stream run refuses a part cleaned by another
cleaner. The R6 preflight (#1449) checks the same pin. Commits 1 to 4 had moved it to v1.4; commit 5 puts it back, with
`spec_v1_3/tests/test_clean_v1_3.py` as on main. `spec_v1_3/clean.py` is not rebuilt in place either. Until the
transition, v1.3 refuses the 11 packs (`UnknownPackError`), so they can be cleaned only with v1.4 named in a run's own
settings, as this folder's scripts do.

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
tokenizers 0.23.1), on this PR's fifth commit `4097c012` with the sixth commit's changes in the working tree
(`logs/00_env.txt`), with cleaner v1.4 and its cards (`d6ffe4b6`):

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>
```

1. The run of record `corpus-v1-stream-v13`, built as #1405 built it, with `pipeline/clean.json`'s settings and cleaner
   v1.4 in place of v1.3 (`out/np11-settings/`, `logs/05_settings.txt`): the input manifest and expected inventory are
   byte-identical to the committed `inputs/`; `prepare_run.py` refuses on the local H3 model (not the LaBSE pin; H3 is
   not run), so the committed `pack_metadata.json` is used; `run_pipeline.py` (18.1 s) writes `cfg/clean.json` with the
   v1.4 pin (`logs/05_cleaner.txt`).
2. `scripts/make_new_parts.py`: one raw part per pack from the fetched bytes, in sample v0's columns, with its
   part-claim-v1 file. An IndicCorp document is one non-empty line (TSAI in G1, 5 Dec 2026, 08:45 IST); a `.jsonl` or
   `.json.gz` document is a record's `text`. A test input only, not the converter.
3. Each part through the stages of `teams/02-data-b/pipeline/stages_team1_template.json` without F2 (#1392):
   `clean_job.py --claim`, `run_shards.py --no-f2 --first-shard 0 --max-shards 64`, then `verify_shards.py --final` without
   `--allow-no-header-sha`. Neither `run_shards.py` nor `verify_shards.py` is given `--pack-table`, as in the template,
   so both read `shards/pack_table.json`.

| Pack | Docs in, out | Fixed | Tokens | clean / shards / verify (s) | `verify_shards.py` |
|---|---|---|---|---|---|
| `code-opc-annealing` | 171, 171 | 0 | 48,208 | 1.08 / 6.69 / 1.08 | 0 problems |
| `code-swallow-code-v2` | 1, 1 | 0 | 1,982 | 0.80 / 4.28 / 0.97 | 0 problems |
| `ind-as-indiccorp` | 99, 99 | 0 | 7,862 | 0.83 / 4.38 / 1.00 | 0 problems |
| `ind-brx-indiccorp` | 113, 113 | 0 | 11,550 | 0.85 / 4.40 / 0.95 | 0 problems |
| `ind-doi-indiccorp` | 309, 309 | 0 | 10,670 | 0.83 / 4.67 / 1.03 | 0 problems |
| `ind-gom-indiccorp` | 190, 190 | 0 | 8,624 | 0.85 / 4.57 / 0.99 | 0 problems |
| `ind-mai-indiccorp` | 138, 138 | 0 | 10,292 | 0.83 / 4.50 / 0.95 | 0 problems |
| `ind-ne-indiccorp` | 113, 113 | 0 | 8,452 | 0.83 / 4.32 / 1.02 | 0 problems |
| `ind-pa-indiccorp` | 87, 87 | 0 | 8,875 | 0.91 / 4.65 / 0.95 | 0 problems |
| `math-swallow-math-v2` | 31, 31 | 0 | 39,544 | 0.83 / 4.47 / 0.96 | 0 problems |
| `sci-pes2o` | 120, 120 | 2 | 33,965 | 0.87 / 4.18 / 0.97 | 0 problems |

**The code lexers.** The clean job writes each part's MinHash signatures (`"minhash": true` in `pipeline/clean.json`),
and `dedup/overlap_rules.py` needs one Pygments lexer for every code pack (`CODE_LEXERS`), which named the 6 week-2 code
packs only, so the first run stopped both new code packs at clean with `no code lexer configured`. TSAI (G1, 5 Dec
2026, 10:49 IST): add both in this PR; code-swallow-code-v2 is `python`; for code-opc-annealing, count the documents per
language in its three subsets and use the lexer of the largest; the lexer only shapes the MinHash signature for overlap
rules, so a mixed pack takes one lexer; do not change the other 9 packs. code-swallow-code-v2 has `python` and
code-opc-annealing `java` (its count is below), and both pass every stage. `dedup/tests/test_code_lexers.py` checks that
every code pack of the pack table has a lexer Pygments knows.

Wall time 93 s end to end (`logs/11_wall.txt`).
`logs/10_status.txt` gives each part's three stages; `logs/parts/<part>/` holds its claim, clean job summary, shards
summary, shard manifest and quality report. Against commit 5's run (v1.4 before the cards, `d6e8ee75`), every count,
token and shard hash in these files is the same, and so is every count of the run of record's step; only times, peak
memory, the commit (`created_by`), the cleaner's pin, `config_sha256`, `cleaning_pipeline_sha256` and the cards' pack
lists in `rule_scope` differ. No card runs on the 11 packs.

## code-opc-annealing: documents per language, and its lexer

```
JOBS=16 bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/count_opc_languages.sh <out dir>
```

Every file of the pack in `teams/02-data-b/supply/source_list_v1_files*.csv` (191 files, 26,812,961,965 bytes), streamed
at its pinned revision `078e4bc1` through `awk`, nothing saved. One record is one line. A record's language is its
`program_lang` where it has one (`synthetic_qa`, whose `lang` is the language of the text: en 9,202,881, zh 922,160, ko
163,426, ru 153,550 and others) and its
`lang` otherwise (`algorithmic_corpus`, `synthetic_code_snippet`). A file's count is kept only when the bytes read equal
the source list's bytes: all 191 do, and the bytes read total the source list's. Every record has a label; there are 195
labels (`opc_counts/summary.tsv`; per file, `opc_counts/counts_per_file.tsv`; the three passes the count ran in,
`opc_counts/passes.txt`).

| Language (label) | `algorithmic_corpus` | `synthetic_code_snippet` | `synthetic_qa` | All |
|---|---|---|---|---|
| **java** | 670,329 | 387,708 | 3,945,159 | **5,003,196 (26.33%)** |
| cpp | 670,561 | 387,698 | 2,454,553 | 3,512,812 (18.49%) |
| python | 629,183 | 367,861 | 2,355,422 | 3,352,466 (17.64%) |
| javascript | 670,634 | 0 | 575,470 | 1,246,104 (6.56%) |
| csharp | 670,530 | 0 | 203,315 | 873,845 (4.60%) |
| typescript | 670,619 | 0 | 93,278 | 763,897 (4.02%) |
| php | 670,633 | 0 | 26,538 | 697,171 (3.67%) |
| bash | 670,431 | 0 | 0 | 670,431 (3.53%) |
| JS, TS, Bash, PHP, c# (each) | 0 | 387,221 to 387,742 | 0 | 387,221 to 387,742 (2.04%) |
| go | 0 | 0 | 375,918 | 375,918 (1.98%) |
| the other 181 labels | | | | under 150,000 each |
| **Documents** | 5,322,920 | 3,081,235 | 10,597,527 | **19,001,682** |

**The choice: `java`**, the language with the most documents. java, cpp and python each have one label; merging the
labels that name one language (JS with javascript, TS with typescript, Bash with bash, PHP with php, c# with csharp) gives
none of them more than 1,633,846. `java` is the Pygments lexer `code-java` already uses.

## Special-token text in the 11 packs

TSAI's rule after Team 3's #1470 (G1, 5 Dec 2026, 17:19 IST): before a pack is downloaded or tokenized, count the
documents that hold the literal text of any of the release tokenizer's 356 special added tokens, and post the number in
the PR; a pack with the think or tool-call tags in more than 0.1% of its documents goes to TSAI before the run. Such text
encodes to a special id, and `verify_shards.py` refuses a special id inside a document.

#1474 counted 3 of the 11 (8,000 documents each, from 4 files spread over Team 2's file list). The other 8 are counted
here, on a sample streamed from the Hub at the pinned revisions of `teams/02-data-b/supply/source_list_v1_files*.csv`:

```
python3 -I teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/count_special_new_packs.py <out dir>
```

| Pack | Read | Documents | With a special text | With a think or tool-call tag |
|---|---|---:|---:|---:|
| `ind-pa-indiccorp`, `ind-as-indiccorp`, `ind-ne-indiccorp`, `ind-mai-indiccorp`, `ind-gom-indiccorp`, `ind-brx-indiccorp` | 4 windows of the pack's `.txt` file, at 0, 1/4, 1/2 and 3/4 of it: the first 2,000 documents that start in each | 8,000 each | 0 | 0 |
| `ind-doi-indiccorp` | the whole file (1,417,459 bytes) | 6,167 (all) | 0 | 0 |
| `sci-pes2o` | the first 2,000 records of each of its 22 `.json.gz` files | 44,000 | 0 | 0 |
| `code-opc-annealing`, `math-swallow-math-v2`, `code-swallow-code-v2` | #1474 | 8,000 each | 0 in `text` | 0 in `text` |

**No pack is near 0.1%: none of the 122,167 documents read holds a special text in its document text.** An IndicCorpV2
document is one non-empty line (TSAI in G1, 5 Dec 2026, 08:45 IST). A peS2o document is its record's `text`; its other
fields (`id`, `source`, `version`, `added`, `created`) hold none either. code-swallow-code-v2's tags are in its
`Qwen3-14B_evaluation` field, and its converter takes `text` only (TSAI in G1, 5 Dec 2026, 17:49 IST), as
`make_new_parts.py` does. Each file's size on the Hub equals the source list's bytes, the windows do not overlap, and
each read's JSON gives its byte range and the sha256 of the bytes read.

**Positive controls.** A count of 0 means something only if the same code finds the tags where they are. Both pass
(`special_tags/control.json`):

```
python3 -I teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/count_special_new_packs.py <out dir> --self-check --sample-v0 <sample v0 dir>
```

- Five known strings, through both readers (`.txt` lines and `.json.gz` records): 3 hold a special text and 2 a think or
  tool-call tag, with the ids #1470 and #1472 give (`<think>` 128512, `</think>` 128601, `<tool_call>` 130174, `<|pad|>`
  130726, `<|endoftext|>` 130822). Plain text and `< think >` do not match.
- Tokenizer sample v0's 86 files (1,444,766 documents): 10 documents with a special text, 9 in code-python and 1 in
  cadj-notebooks, `<|endoftext|>` in all 10 and `<|pad|>` in 2, as #1472 found.

Tokenizer: `teams/03-tokenizer/release/tokenizer.json`, sha256 `e6b93a93a60520d7…`, as in #1472 and #1474.

## The full-sample comparison: v1.4 cleans the 38 packs exactly as v1.3 does

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/compare_v13_v14.sh <sample v0 dir> <log dir>
```

The 86 parts of tokenizer sample v0 (48 train, 38 held-out; 1,444,766 documents) hard-linked into `build_inventory.py`'s
layout, one input manifest (`c3de2a55…`), then main's `clean_job.py` twice with `pipeline/clean.json`'s settings (4
workers, MinHash on), once with cleaner v1.3 and once with v1.4 (`compare/clean_v13.json`, `compare/clean_v14.json`), and
every output file of the two runs compared byte for byte (`compare/logs/`). It ran with commit 1's
changes in the working tree, when `pipeline/clean.json` named v1.4 (`compare/logs/00_env.txt`). Since commit 5 the script
names v1.4's path and pin itself. It compares v1.4 before the cards (`d6e8ee75`); the next section compares v1.4 with them.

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

## The v1.4 cards: `U+202F` to a plain space (#1463)

TSAI's answer on #1463 (question 3): `U+202F` becomes a plain space on the English, math and science packs.
`spec_v1_4/sheets/specv1_4_cards.md` holds three cards: `DA-A1-007` (the four English packs), `DA-A1-008` (math-finemath,
math-megamath) and `DA-A1-009` (sci-finepdfs). The builder reads them after the spec v1.3 sheet and puts each in front of
its family's first rule, the order #1463's checks used. No card runs on the 11 packs or on a code, code-adjacent or Indic
pack.

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/u202f/run_u202f.sh <log dir>
```

It runs main's `clean_job.py` with v1.4 (`d6ffe4b6`) on the 86 parts of sample v0, with the settings of the v1.3 run of
the section above (its config, checked against that run's `config_sha256`) apart from the cleaner, its pin and the output
folder. Then `compare_u202f.py` checks the two outputs: each run's cleaned parts against its manifest, then each part with
pyarrow on whole columns. The clean job ran once (`u202f/logs/02_clean_v14.log`); `u202f/logs/03_compare.log` is
`compare_u202f.py` as committed, on its output.

| | v1.3 (`5136c82d`) | v1.4 with the cards (`d6ffe4b6`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,276 | 1,444,766, 1,410,276 |
| Drop, fix, keep | 34,490, 373,764, 1,036,512 | 34,490, 373,808, 1,036,468 |
| Wall, peak RSS | 2,141 s, 748 MiB | 1,784 s, 891 MiB |

| Pack | Documents the card fixes | Output documents that differ | `U+202F` in the output, v1.3 to v1.4 | ZWNJ, ZWJ in both |
|---|---:|---:|---|---|
| en-dclm | 34 | 34 | 365 to 0 | 35, 35 |
| math-finemath | 11 | 7 | 45 to 0 | 7, 22 |
| sci-finepdfs | 16 | 16 | 40 to 0 | 5, 14 |
| the other 35 packs | 0 | 0 | unchanged | unchanged |

In math-finemath, 7 of the 11 documents still hold a `U+202F` after v1.3, so 7 output documents differ. All 11 checks
pass (`u202f/logs/compare_u202f.json`):
- The same 951 output files, and each run's cleaned parts match its manifest.
- Every part has the same rows in the same order, and every column but `text` is the same. On the 7 English, math and
  science packs v1.4's text is v1.3's with `U+202F` mapped to `U+0020`, and no `U+202F` is left; on the other 31 packs
  it is v1.3's.
- ZWNJ and ZWJ counts are unchanged in every pack.
- 683 other files are byte-identical, every MinHash signature file among them. The rest: 5 records of the run; 149 part
  reports and MinHash JSON that differ only in their seconds; the reports, audit files and MinHash JSON of the 5 parts
  whose text changed (15); the reports of 13 other parts of the 7 packs, which differ only in their seconds and the
  cards' counts, with no fix or drop.
- `rule_counts.csv`: every v1.3 row is unchanged; v1.4 adds the cards' rows (`DA-A1-007` 34 fixes, `DA-A1-008` 11,
  `DA-A1-009` 16).

Last lines of `compare_u202f.py`'s output:

```
en-dclm: 34 documents differ; U+202F 365 -> 0; ZWNJ 35 -> 35; ZWJ 35 -> 35
math-finemath: 7 documents differ; U+202F 45 -> 0; ZWNJ 7 -> 7; ZWJ 22 -> 22
sci-finepdfs: 16 documents differ; U+202F 40 -> 0; ZWNJ 5 -> 5; ZWJ 14 -> 14
files: 951 {'identical': 683, 'of a part whose text differs': 15, 'record of the run': 5, 'cleaned part, identical': 81, 'cleaned part, text differs': 5, 'part JSON, seconds only': 149, "part report, seconds and the cards' counts (no fix or drop)": 13}
rule_counts.csv rows only in v1.3: 0 only in v1.4: 3
v13 5136c82d in 1444766 out 1410276 {'drop': 34490, 'fix': 373764, 'keep': 1036512}
v14 d6ffe4b6 in 1444766 out 1410276 {'drop': 34490, 'fix': 373808, 'keep': 1036468}
seconds 70.1
```

## Speed

- Hardware: one laptop, CPU only.
- Build of `spec_v1_4/clean.py`: 0.6 s (with the cards: 0.77 s). The 11-pack run: 93 s wall, per stage above. The
  full-sample clean job, 1,444,766 documents on 4 workers: 2,141 s with v1.3, 2,000 s with v1.4 before the cards and
  1,784 s with them; `compare_u202f.py`: 70 s. The language count is bound by the network, not the CPU (its last pass:
  1,028 s).
- The special-token count (5 Dec 2026, 18:19 IST): 31.4 s wall for its 47 reads, 4 at a time, bound by the network.
  The positive controls (18:20 IST): 11.3 s, most of it the recount of sample v0's 1,444,766 documents.
- No Python loops in pipeline code: yes. The cleaner's rules are v1.3's, unchanged; v1.4 adds packs to two pack lists and
  the table, and three cards, each one `str.replace` on a document's text (the cleaner works one document at a time).
  `compare_u202f.py` compares whole columns with pyarrow and loops only over parts, files and JSON fields. `make_new_parts.py` (a test input) loops over the sampled documents. `count_special_new_packs.py` matches a
  read's documents in one Arrow regex call; it loops over files, the 356 tags and at most 30 matching documents a read.
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Tests

`tests.txt`. Commit 6: commit 5's tests and `u202f/test_compare_u202f.py`: 871 passed. Commit 5: the tests of commits 2
and 3 (below) and `spec_v1_3/tests/test_clean_v1_3.py`: 855 passed. Commit 4 adds only this folder's count script and its results, which no test reads. Commits 3 and 2: the
dedup tests (with `test_code_lexers.py`), the v1.4 tests, `test_pack_table.py` and `test_clean_job.py`: 754 passed each
time. Commit 1: 3911 passed, 4 skipped; Team 8's clickhouse tests 70 passed, 3 skipped. The 3 failures and 3 errors of
commit 1's run read no file this PR changes, and every file they read is the same as on main; `tests.txt` gives each and
its run alone.

## Not done

- The G1/G2 pin transition to v1.4: a run of record on v1.4 with the 11 in its pack metadata, `cleaner_sha256` in
  `teams/02-data-b/pipeline/pins_v1.json`, and the config and pack-metadata paths in Team 2's stage files. The #1449
  preflight reruns once then, on the new pin.
- The second reader's review of the 47 `U+202F` rows of #1463's fixtures; the three cards stay CANDIDATE until then.
- The other rules answered on #1463: the C1 repair (option 1 or option 2 is still open there), and the Indic `U+200B`
  and Nepali `U+202F` rules (DB rules).
- Team 10's licence rows for the 10 packs; the pack table cites the source list until then.
- The converters (KE2).

## Files

| File | What |
|---|---|
| `scripts/run_new_packs.sh`, `scripts/make_new_parts.py` | the 11-pack run and its test input |
| `scripts/compare_v13_v14.sh`, `compare/` | the full-sample comparison: its two configs, both job summaries, and `compare/logs/` |
| `u202f/run_u202f.sh`, `u202f/compare_u202f.py`, `u202f/test_compare_u202f.py`, `u202f/logs/` | the full-sample comparison of v1.4 with its cards and v1.3, its tests, and its logs (`compare_u202f.json` holds every check and count) |
| `scripts/count_opc_languages.sh`, `opc_counts/` | code-opc-annealing's documents per language: per subset and in all (`summary.tsv`), per file (`counts_per_file.tsv`), the files read (`files.txt`) and the passes (`passes.txt`) |
| `scripts/count_special_new_packs.py`, `special_tags/` | the special-token count: one JSON per read, `summary.json` and `run.log`; the positive controls, `control.json` and `control.log` |
| `logs/` | the 11-pack run: each step's output, with `/usr/bin/time -l`; `logs/parts/<part>/` per part |
| `samples/raw_sha256.txt`, `samples/inspect.txt` | the sha256 of each fetched 64 KB and what it holds |
| `tests.txt` | the test commands and their last lines |

No Parquet, token or signature file is committed.
