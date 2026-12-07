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
   with the most documents, TSAI in G1, 5 Dec 2026, 10:49 IST; main's `python` since #1577, commit 10), and the 11-pack
   run again: all 11 packs pass.
4. The special-token count for the 11 packs (TSAI in G1, 5 Dec 2026, 17:19 IST): 3 packs from #1474, the other 8
   sampled here, with two positive controls. No pack's documents hold a special text.
5. `pipeline/clean.json` back on cleaner v1.3, as on main (section below). The two scripts that ran v1.4 through it name
   v1.4 themselves, and the 11-pack run again: all 11 packs pass, with the same counts.
6. The v1.4 cards (#1463): `U+202F` becomes a plain space on the English, math and science packs, first in each family;
   the full-sample comparison of v1.4 with v1.3 (section "The v1.4 cards" below); `run_new_packs.sh` pins the new v1.4,
   and the 11-pack run again: all 11 packs pass, with the same counts.
7. `DA-F1-007` narrowed with TSAI's option A (#1449): a v1.4 card in the sheet card's place keeps an address at a reserved
   example name; the harm test of v1.3 and v1.4 on the gold sets and the full-sample comparison with v1.4 before it
   (section "`DA-F1-007` narrowed" below); `run_new_packs.sh` pins the new v1.4, and the 11-pack run again: all 11
   packs pass, with the same counts.
8. Medicine 366's side effects name the example host without an e-mail address, which pr-guard flagged. Card text only:
   `clean.py` is the same.
9. The C1 repair cards (#1463, TSAI's option 1, protected): `DA-A3-003` (English) and `DA-A3-004` (math), first in their
   family; the harm test of v1.3 and v1.4 on the gold sets and the full-sample comparison with v1.4 before them (section
   "The C1 repair" below); `run_new_packs.sh` pins the new v1.4, and the 11-pack run again: all 11 packs pass, with the
   same counts.
10. The merge of main `d5eb73a6`. Cleaner v1.4 is on main since #1557 (`399d214d`: this PR's `spec_v1_4/` and pack
    table as at commit 9, TSAI's still broken rule in `DA-A3-003` and `DA-A3-004`, and the pin move) and #1558
    (`9488e098`: 27 more packs), with `clean.py` sha256 `5589d8f4…`; TSAI's lexers for the six mixed-language code packs
    are on main since #1577 (`18f2ea82`): `python` for each, code-opc-annealing included. Main's side is taken on the
    seven files both changed, `dedup/overlap_rules.py` among them, and `dedup/tests/test_code_lexers.py` checks #1577's
    lexers.
11. The card records of medicines 366 to 371 (prose; `clean.py` builds the same, `5589d8f4…`), the cleaner line of
    `pipeline/RUNBOOK_streamed_run.md`, this README on main's cleaner and lexers, and the harm test and full-sample clean
    job on main's cleaner (`v14_main/`).
12. Main's cleaner v1.5 (#1590, `3bb52cd5`; #1605, `e442be20`): the cleaner line of `pipeline/RUNBOOK_streamed_run.md`
    names it, and this README says that every cleaner run here is on v1.3 or v1.4 (section "Main's cleaner v1.4"
    below). Prose only.

Commits 1 to 8 were reworded on 7 Dec 2026 to remove their Co-Authored-By lines (TSAI on #1463, comment 7476128494);
commit 9 had none, and its SHA changed with its parent's. Trees, authors and dates are unchanged.

## What changes

Against main at `d5eb73a6`:

| File | Change |
|---|---|
| `dedup/tests/test_code_lexers.py` (new) | Every code pack of the pack table has a lexer Pygments knows (`CODE_LEXERS` may name more packs), the 6 week-2 lexers unchanged, the six mixed-language code packs `python` (TSAI, #1577), a code pack without a lexer refused |
| `spec_v1_4/sheets/specv1_4_cards.md` | The card records of medicines 366 to 371: readers, review dates and the v1.4 check (#1463, `7b7ebfee`) in item 4, which item 6 now points to; R021's document in medicine 370's item 5; 76 packs in medicine 366's item 3; prose only, so `clean.py` builds the same (`5589d8f4…`) |
| `pipeline/RUNBOOK_streamed_run.md` | The cleaner line of section 0 (line 32 at `d5eb73a6`, 33 since #1572) names the approved cleaner: v1.5, `spec_v1_5/clean.py` (#1590: v1.4 at `5589d8f4…`, #1557 and #1558, with five rules off; #1605), at the sha256 `pipeline/clean.json` gives (run of record #1561) |
| this folder (new) | the 11-pack runs, the comparisons, the counts and their logs |

### The files as commits 1 to 9 made them

#1557 carried commit 9's `spec_v1_4/` (builder, cards, cleaner, tests), `shards/pack_table.json` and
`shards/tests/test_pack_table.py` to main byte for byte (`486dfc15`), added TSAI's still broken rule to `DA-A3-003` and
`DA-A3-004` (`4939ffa6`) and moved the pin (`6af615c1…`); #1558 registered 27 more packs (`5589d8f4…`). #1577 gave the
six mixed-language code packs `python` in `dedup/overlap_rules.py`, in place of commits 2 and 3's two entries, and
commit 10 rewrote `test_code_lexers.py` on it. The table below is the files as commits 1 to 9 made them. This folder's
evidence is for the cleaner each section names (commit 9's is `82346075…`).

| File | Change |
|---|---|
| `spec_v1_4/build/build_clean.py` (new) | Loads spec v1.3's builder from its file, unchanged, and sets its settings: the 11 packs in `NO_MEDICINE_PACKS` (with their family), `CLEANER_VERSION = "1.4"`, and the v1.4 cards read after the spec v1.3 sheet (`spec_v1_3/sheets/specv1_3.md`, read where it is), each in front of its family's first rule, the C1 repair cards (`FIRST`) before the others, apart from `DA-F1-007` (`REPLACED`), which takes the place of the sheet's last card, with the same number and ID |
| `spec_v1_4/sheets/specv1_4_cards.md` (new) | The v1.4 cards, in the sheet's layout: `DA-F1-007` narrowed (TSAI's option A, #1449); `DA-A1-007` (English), `DA-A1-008` (math), `DA-A1-009` (science), `U+202F` to `U+0020` (#1463); `DA-A3-003` (English), `DA-A3-004` (math), the C1 repair (#1463, option 1, protected) |
| `spec_v1_4/clean.py` (new, built) | Cleaner v1.4, sha256 `823460752b192dec…`. Every rule function of v1.3, byte for byte, but the e-mail card's (`_shared_f1_007`: the keep list `KEEP` in `_mask`, `SOURCE` and four comments), and five cards: the two C1 repair cards, first in the English and math pipelines, then the three `U+202F` cards, first in the science pipeline. Outside the rule functions it differs from v1.3 in the version, the pack lists of the two shared cards (keys, DA-E3-005; e-mail addresses, DA-F1-007), the `_FAMILY.update` line, the cards' lines in `SCOPE` and `_RULE`, the English, math and science pipelines, `a1()`, `a3()` and the docstring's rule counts. Only the two shared cards run on the 11, as on the six packs v1.3 registered |
| `spec_v1_4/tests/test_clean_v1_4.py` (new) | The build; v1.3's rule functions unchanged but the e-mail card's, and the lines that differ; the e-mail card: v1.3's pattern, file endings, scope and place, an address at a reserved example name kept and any other masked on every pack and on each of the 11, on every pack v1.3 knows text with such an address cleaned as v1.3 cleans it but for the card's mask, idempotent; the 11 against `non_parquet_v1.csv`; every rule and pipeline as in v1.3 apart from the 11 and the cards; the C1 repair card, then the `U+202F` card, first in their family; a `U+202F` card changing only `U+202F`, keeping the joiners; on every pack v1.3 knows, text with `U+202F` cleaned as v1.3 cleans it with `U+202F` mapped (English, math, science) or as v1.3 does (the rest); a C1 repair card repairing each broken sequence (cp1252, Greek, Thai, a broken `U+202F` and a broken joiner) and leaving a sequence without a C1 control, a C1 control without a lead byte, one that gives a control character and one that is not strict UTF-8, keeping the joiners, its own packs only; a later pass not reading a repair, a second run reading it; on every pack v1.3 knows, text with broken sequences cleaned as v1.3 cleans the repaired text (English, math) or as v1.3 does (the rest); keys and addresses masked on each of the 11; `pipeline/clean.json` still on v1.3; the 11 in the pack table |
| `shards/pack_table.json` | 11 rows; no existing row changed. Licence and its source: the pack's licence columns in `teams/02-data-b/supply/source_list_v1.csv` at `1675dd2e`, because Team 10's licence table has no row for these packs |
| `shards/tests/test_pack_table.py` | 49 packs and their lane counts, the 7 Indic scripts, the two code rows' language, the source-list licence source for the 11 only |
| `dedup/overlap_rules.py` | `"code-swallow-code-v2": "python"` and `"code-opc-annealing": "java"` in `CODE_LEXERS` (TSAI in G1, 5 Dec 2026, 10:49 IST); main's since commit 10 (#1577) |
| `dedup/tests/test_code_lexers.py` (new) | Every code pack of the pack table has a lexer Pygments knows, the 6 week-2 lexers unchanged, swallow-code-v2 `python`, opc-annealing `java`, a code pack without a lexer refused; rewritten in commit 10 on #1577's lexers |

**`pipeline/clean.json` is on cleaner v1.5 on main** (#1590, #1605; before them v1.4, `5589d8f4…`, from #1557 and
#1558), with the same `cleaner_sha256` in `teams/02-data-b/pipeline/pins_v1.json`. Commits 1 to 4 had moved it to
v1.4 and commit 5 put it back on v1.3; this PR does not change it. #1449 (open) reran the preflight on v1.4
(`0138c809`; TSAI, comment 7475772454): its 22 configuration checks pass with the 76 packs, and the gold harm (29 PASS,
4 FAIL) matches its expectations.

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
tokenizers 0.23.1), on this PR's eighth commit `acd84cdc` with the ninth commit's changes in the working tree
(`logs/00_env.txt`), with cleaner v1.4 (`82346075`):

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/run_new_packs.sh <week-1 packs dir> <samples dir> <log dir>
```

The run records (`00_env.txt`, `tests.txt`, the parts' `created_by`) name these commits by their SHAs before the
reword (TSAI, comment 7476128494 on #1463). The trees are the same: `e7b3e989` = `cd5e9e35`, `578f0c2e` = `61eae214`,
`49e3f816` = `debb3fda`, `0a9428e7` = `81d8cc54`, `4097c012` = `e39e9d4a`, `090325e2` = `a400d8da`, `84e4431e` =
`bc1e3301`, `49eb9285` = `acd84cdc`, `733c7399` = `ac61202b`.

1. The run of record `corpus-v1-stream-v13`, built as #1405 built it, with `pipeline/clean.json`'s settings and cleaner
   v1.4 in place of v1.3 (`out/np11-settings/`, `logs/05_settings.txt`): the input manifest and expected inventory are
   byte-identical to the committed `inputs/`; `prepare_run.py` refuses on the local H3 model (not the LaBSE pin; H3 is
   not run), so the committed `pack_metadata.json` is used; `run_pipeline.py` (18.9 s) writes `cfg/clean.json` with the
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
| `code-opc-annealing` | 171, 171 | 0 | 48,208 | 1.09 / 8.29 / 0.96 | 0 problems |
| `code-swallow-code-v2` | 1, 1 | 0 | 1,982 | 0.84 / 4.33 / 0.98 | 0 problems |
| `ind-as-indiccorp` | 99, 99 | 0 | 7,862 | 0.82 / 4.32 / 0.98 | 0 problems |
| `ind-brx-indiccorp` | 113, 113 | 0 | 11,550 | 0.85 / 4.25 / 1.04 | 0 problems |
| `ind-doi-indiccorp` | 309, 309 | 0 | 10,670 | 0.97 / 4.26 / 0.94 | 0 problems |
| `ind-gom-indiccorp` | 190, 190 | 0 | 8,624 | 0.80 / 4.20 / 0.93 | 0 problems |
| `ind-mai-indiccorp` | 138, 138 | 0 | 10,292 | 0.80 / 4.09 / 0.96 | 0 problems |
| `ind-ne-indiccorp` | 113, 113 | 0 | 8,452 | 0.78 / 4.17 / 0.95 | 0 problems |
| `ind-pa-indiccorp` | 87, 87 | 0 | 8,875 | 0.79 / 4.11 / 0.99 | 0 problems |
| `math-swallow-math-v2` | 31, 31 | 0 | 39,544 | 0.81 / 4.38 / 0.93 | 0 problems |
| `sci-pes2o` | 120, 120 | 2 | 33,965 | 0.81 / 4.17 / 0.94 | 0 problems |

**The code lexers.** The clean job writes each part's MinHash signatures (`"minhash": true` in `pipeline/clean.json`),
and `dedup/overlap_rules.py` needs one Pygments lexer for every code pack (`CODE_LEXERS`), which named the 6 week-2 code
packs only, so the first run stopped both new code packs at clean with `no code lexer configured`. TSAI (G1, 5 Dec
2026, 10:49 IST): add both in this PR; code-swallow-code-v2 is `python`; for code-opc-annealing, count the documents per
language in its three subsets and use the lexer of the largest; the lexer only shapes the MinHash signature for overlap
rules, so a mixed pack takes one lexer; do not change the other 9 packs. code-swallow-code-v2 has `python` and
code-opc-annealing `java` (its count is below), and both pass every stage. `dedup/tests/test_code_lexers.py` checks that
every code pack of the pack table has a lexer Pygments knows.

Since commit 10 the lexers are main's: TSAI's #1577 gives code-swallow-code-v2, code-opc-annealing and the four other
mixed-language code packs Pygments' `python` lexer (overlap measurement only; nothing is removed). This run made
code-opc-annealing's MinHash signatures with `java`. The lexer shapes only those signature files, not the cleaned text,
so the run's counts, tokens and shards stand, and it is not repeated.

Wall time 93 s end to end (`logs/11_wall.txt`).
`logs/10_status.txt` gives each part's three stages; `logs/parts/<part>/` holds its claim, clean job summary, shards
summary, shard manifest and quality report. Against commit 7's run (v1.4 before the C1 cards, `f9c44091`), every count,
token and shard hash in these files is the same, and so is every count of the run of record's step; only times, peak
memory, the commit (`created_by`), the cleaner's pin, `config_sha256` and `cleaning_pipeline_sha256` differ, and each
part's `job_summary.json` lists the scope of the two C1 cards. No C1 or `U+202F` card runs on the 11 packs, and the
narrowed `DA-F1-007` keeps no address there: sci-pes2o's 2 fixed documents are the same.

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

**Replaced by #1577** (TSAI, 7 Dec 2026): main's `CODE_LEXERS` gives code-opc-annealing, like the other mixed-language
code packs, the `python` lexer, and this PR takes main's (commit 10). The counts above are the record of the 5 Dec
choice.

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

## `DA-F1-007` narrowed: TSAI's option A (#1449)

TSAI's choice on #1449 (comment 7458903718, 6 Dec 2026, 19:50 IST): option A, keep example and placeholder domains;
role mailboxes, `.gov` and `.mil` stay redacted. The card is narrowed in v1.4, here; #1449 kept v1.3 until the pin
moved (#1557, #1558); its v1.4 preflight (`0138c809`, open) finds the narrowed card on 25 of the 19,000 sample
documents and on 3 gold documents, as here.

**The card.** Medicine 366 of `spec_v1_4/sheets/specv1_4_cards.md` is v1.3's card with a keep list: an address at
`example.com`, `example.org`, `example.net` or a name under them, under the reserved top-level domains `.example`,
`.test`, `.invalid` and `.localhost` (RFC 2606, RFC 6761), or at GitHub's `users.noreply.github.com` is kept. The
matcher, the file endings and `<EMAIL>` are v1.3's. The builder leaves the sheet's medicine 366 out and runs the card in
its place, last on every pack (`REPLACED` in `spec_v1_4/build/build_clean.py`).

**Narrower than option A as counted on #1449.** `test.com`, `domain.com` and `email.com` are written as placeholders
too, but anyone can register a name there and `email.com` is a webmail service, so the card masks an address there. On
the 19,000 sample documents this changes nothing: none holds such an address, and the card changes 25 of them, #1449's
count for option A. Sample v0's input holds 91 such addresses in 47 documents (`email.com` 39, `test.com` 34,
`domain.com` 18; cadj-commits 31 documents, the code packs 9, en-nemotroncc-synth 3, cadj-stackexchange 2, the math packs
2; `f1_007/logs/look_alikes.json`). The card masks each that reaches it, as v1.3 does; a rule before it can mask or drop
some first.

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/f1_007/run_f1_007.sh <sample packs dir> <log dir>
```

1. `harm_v1_4.py`: the loop of `spec_v1_3/scripts/run_current_harm.py` on the 38 sample packs, once with cleaner v1.3
   and once with v1.4: main's harm engines, unchanged: Team 1's `harmtest/harm_test.py` (sha256 `4dcc04bf…`) with Team
   1's gold on the non-Indic packs, and Team 2's `teams/02-data-b/tools/harm_test_indic.py` (`22d3064a…`) with Team 2's
   gold on the Indic and code-adjacent packs, where Team 1's engine runs too and a fail in either counts. They run each
   rule of a pack alone and `clean()` on its gold documents.
2. Main's `clean_job.py` runs v1.4 on the 86 parts of sample v0, with the settings of the v1.3 run of the full-sample
   comparison above (its config, checked against that run's `config_sha256`) apart from the cleaner, its pin and the
   output folder, as `u202f/run_u202f.sh` did.
3. `compare_f1_007.py` checks that output against `run_u202f.sh`'s, v1.4 before the narrowing.
4. `count_look_alikes.py` counts the addresses at the three look-alikes in the sample packs and in sample v0's input.

It ran once, on the sixth commit `a400d8da` with the seventh commit's changes in the working tree
(`f1_007/logs/00_env.txt`); step 4 was added after the other three ran, and ran on its own with the same command
(`f1_007/logs/06_look_alikes.log`).

**Harm test** (`f1_007/logs/harm_v1_4.json`; 33 packs with a gold set, 4,768 gold documents):

| | v1.3 (`5136c82d`) | v1.4 (`f9c44091`) |
|---|---|---|
| Packs PASS, FAIL, ERROR | 28, 5, 0 | 29, 4, 0 |
| Gold documents `DA-F1-007` alone changes | 4 | 3 |
| ind-bn-fw2: gold documents `clean()` changes or drops | 3 of 227, FAIL | 2 of 227, PASS |

ind-bn-fw2 is the only pack whose record differs: its document `c1a6de14a0de428a` held only a FineWeb placeholder.
`DA-F1-007` still masks cadj-commits 1 of 413 (a role mailbox; the pack passes) and en-nemotroncc 2 of 129 (two
organisations' contact addresses, on no role list), which are under TSAI's gold waiver (#1449); en-nemotroncc fails with
both cleaners, and `DA-F1-007` is its one rule that does not pass alone. The other FAIL packs, math-finemath,
sci-finepdfs and ind-te-sangraha-v, fail on the same documents and rules with both cleaners.

**The full-sample comparison** (`f1_007/logs/compare_f1_007.json`):

| | v1.4 before the narrowing (`d6ffe4b6`) | v1.4 narrowed (`f9c44091`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,276 | 1,444,766, 1,410,276 |
| Drop, fix, keep | 34,490, 373,808, 1,036,468 | 34,490, 370,447, 1,039,829 |
| Documents `DA-F1-007` fixes | 7,528 | 3,484 |
| Wall, peak RSS | 1,784 s, 891 MiB | 1,887 s, 897 MiB |

4,078 output documents in 25 packs differ, by 9,400 kept addresses: 8,933 FineWeb placeholders (sci-finepdfs 6,383,
en-fineweb-edu 1,818, the ten Indic FineWeb-2 packs 728, cadj-commits 3, math-megamath 1); 411 other addresses at
`example.com`, `.org` or `.net` or under `.example` (cadj-commits 304, the code packs 60, the English packs 27, 20 in 10
other packs); 37 GitHub no-reply addresses and 19 under `.test`, `.invalid` or `.localhost`, all in cadj-commits. All 12
checks pass:
- The same 951 output files, and each run's cleaned parts match its manifest.
- Every part has the same rows in the same order, and every column but `text` is the same. In the 38 parts whose text
  differs, masking the kept addresses again with the card's own pattern gives the earlier text exactly, and in every pack
  the earlier `<EMAIL>` count is the narrowed one plus the addresses kept.
- `U+202F`, ZWNJ and ZWJ counts are unchanged in every pack.
- 522 other files are byte-identical. The rest: 5 records of the run; 96 part reports and MinHash JSON that differ only
  in their seconds; the reports, audit files, MinHash JSON and signature files of the 38 parts whose text changed (242).
- `rule_counts.csv` differs only in `DA-F1-007`'s row.
- The same input manifest, Python and packages, and the narrowed run's cleaner is `spec_v1_4/clean.py`.

Last lines of `compare_f1_007.py`'s output:

```
all packs: 4078 documents differ; addresses kept 9400 {'example': 411, 'fineweb': 8933, 'noreply': 37, 'reserved': 19}
files: 951 {'of a part whose text differs': 242, 'identical': 522, 'record of the run': 5, 'cleaned part, text differs': 38, 'cleaned part, identical': 48, 'part JSON, seconds only': 96}
rule_counts.csv rows only before: ['DA-F1-007,1444766,1410276,1402748,7528,0,0,34490'] only after: ['DA-F1-007,1444766,1410276,1406792,3484,0,0,34490']
before d6ffe4b6 in 1444766 out 1410276 {'drop': 34490, 'fix': 373808, 'keep': 1036468}
after f9c44091 in 1444766 out 1410276 {'drop': 34490, 'fix': 370447, 'keep': 1039829}
seconds 91.8
```

## The C1 repair: TSAI's option 1, protected (#1463)

TSAI's choice on #1463 (comment 7459798936, 6 Dec 2026, 20:52 IST): for C1 controls, option 1, repair whole sequences
like ftfy, and protect repaired sequences from later passes; option 2 risks changing legitimate multilingual text.

**The cards.** Medicines 370 (`DA-A3-003`, the four English packs) and 371 (`DA-A3-004`, math-finemath and
math-megamath) of `spec_v1_4/sheets/specv1_4_cards.md` are #1463's C1RP at `27764dff` (`c1_repair_option1.py`, with the
readings, sequences and checks of its `candidate_rules.py`). Three passes read the text as cp1252, then Greek
(`iso8859_7`), then Thai (`cp874`). A sequence is a UTF-8 lead byte and its continuation bytes as the reading shows them,
a C1 control standing for its own byte. It is repaired only if it holds a C1 control, decodes as strict UTF-8 and gives
no control character or unassigned code point. A later pass reads only the text between earlier repairs. The builder's
`FIRST` puts both cards in front of the other cards of their family, so on the English and math packs the repair runs
first, then the `U+202F` card, then v1.3's rules. No card runs on the 11 packs or on a science, code, code-adjacent or
Indic pack. A C1 control the card cannot repair is left as in v1.3.

**On main: TSAI's still broken rule (R021).** #1557 (`4939ffa6`) adds to both cards: a document that is still broken
after the repair (it still holds a C1 control, or `Ã` or `Â` followed by a C1 control or `U+00A0`) is not repaired, and
v1.3's action stands. TSAI's ruling on #1463 (comment 7476128494): a document still broken after the C1 repair keeps
the v1.3 drop. The comparison below is for `82346075`, before the rule. #1463's v1.4 check against `5589d8f4`
(`7b7ebfee`) finds R021's document (`fb9ef791d9f8f1ae`) dropped, as in v1.3.

**Not idempotent in general.** A second run can read a first run's repairs, which the passes of one run do not: in `Ã`,
`U+009D`, `U+0081`, the cp1252 pass repairs `Ý` and leaves `U+0081`, and a second run's cp874 pass reads the two as one
sequence. On sample v0, a second run of the card changes no document (below).

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/c1_repair/run_c1.sh <sample packs dir> <#1463's c1_repair_option1.py> <log dir>
```

1. `f1_007/harm_v1_4.py` on the 38 sample packs, once with cleaner v1.3 and once with v1.4; then each pack's result
   against `f1_007/logs/harm_v1_4.json`.
2. Main's `clean_job.py` runs v1.4 on the 86 parts of sample v0, with the settings of the v1.3 run of the full-sample
   comparison above (its config, checked against that run's `config_sha256`) apart from the cleaner, its pin and the
   output folder, as `f1_007/run_f1_007.sh` did.
3. `compare_c1.py` checks that output against `run_f1_007.sh`'s (v1.4 before the cards, `f9c44091`, read from commit
   `bc1e3301`), with #1463's C1RP as the reference.

It ran once, on the eighth commit `acd84cdc` with the ninth commit's changes in the working tree
(`c1_repair/logs/00_env.txt`). The cards' prose was edited after; `clean.py` builds the same (`823460752b192dec…`).

**Harm test** (`c1_repair/logs/harm_v1_4.json`): each of the 38 packs has the same result as in `f1_007/`, with both
cleaners: v1.3 28 PASS, 5 FAIL; v1.4 29 PASS, 4 FAIL; no ERROR. No gold document holds a C1 control. Team 2's engine on
its 25 packs, with v1.4 (`82346075`): 18 Indic packs PASS, ind-te-sangraha-v FAIL (`DB-C6-001`, as with v1.3), and
cadj-commits PASS; ind-ml-fw2, ind-or-fw2, ind-ta-sangraha-s, cadj-notebooks and cadj-stackexchange have no gold set.
With v1.3 it fails ind-bn-fw2 too (`DA-F1-007`, above). On main's cleaner (`5589d8f4`) each pack's result is the same
(below).

**The full-sample comparison** (`c1_repair/logs/compare_c1.json`):

| | v1.4 before the cards (`f9c44091`) | v1.4 with them (`82346075`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,276 | 1,444,766, 1,410,277 |
| Drop, fix, keep | 34,490, 370,447, 1,039,829 | 34,489, 370,565, 1,039,712 |
| Wall, peak RSS | 1,887 s, 897 MiB | 1,915 s, 831 MiB |

| Pack | Documents with a C1 control | Repaired | Repairs | Sequences left | Output documents that differ | Action before, after |
|---|---:|---:|---|---:|---:|---|
| en-dclm | 221 | 92 | 618 (cp1252) | 45 | 87 | drop, drop 8; drop, fix 1; fix, fix 212 |
| en-nemotroncc | 28 | 1 | 3 (cp1252) | 0 | 1 | drop, drop 1; fix, fix 27 |
| en-nemotroncc-synth | 7 | 0 | 0 | 0 | 0 | fix, fix 7 |
| math-finemath | 261 | 172 | 7,805 (Greek 5,895, Thai 1,433, cp1252 477) | 8 | 160 | drop, drop 23; fix, fix 91; keep, fix 117; keep, keep 30 |
| en-fineweb-edu, math-megamath | 0 | | | | | |
| 12 other packs (cadj-commits, cadj-notebooks, 6 code, 4 Indic) | 57 | no card | | | 0 | |

A repaired document's output is the same when a later rule drops it anyway or ends on the same text. The one en-dclm
document the earlier cleaner dropped and the new one keeps is `DA-A3-002`'s (the English mojibake rule: 17 drops before,
16 after). All 12 checks pass:
- The cards' packs are the cleaner's `SCOPE` for them.
- The same 951 output files, the same cleaned parts in both manifests, and each run's parts match its manifest.
- In every part, the documents without a C1 control are the earlier run's rows, in order. On the English and math packs
  each document with a C1 control is the earlier cleaner's output on C1RP's output, the card's output is C1RP's, and a
  second run of the card changes none of them. On every other pack the text is the earlier run's.
- ZWNJ counts are unchanged in every pack; ZWJ changes only in math-finemath, by 5 joiners the repair restores in 3
  documents (22 to 27).
- 671 other files are byte-identical. The rest: 5 records of the run; 151 part reports and MinHash JSON that differ only
  in their seconds; 12 reports of English and math parts that differ only in their seconds and the cards' counts, with no
  fix or drop; 26 files of the 4 parts whose rows differ (two en-dclm parts, one en-nemotroncc, one math-finemath).
- `rule_counts.csv`: v1.4 adds the cards' rows (`DA-A3-003` 93 fixes, `DA-A3-004` 172). 22 other rows differ because
  their input changed: `DA-A2-008` (English control characters) fixes 217, not 305; `DA-A3-002` 417 and 16 drops, not
  420 and 17; math's `DA-A1-005` 665, not 663, and `DA-D3-005` 450, not 449; the other 18 by the one document that
  `DA-A3-002` no longer drops.
- The same input manifest, Python and packages, and the earlier cleaner is the earlier run's.

Last lines of `compare_c1.py`'s output:

```
en-dclm: C1 documents 221 {'documents': 221, 'repaired_documents': 92, 'documents_differ': 87, 'zwj_restored': 0} repairs {'cp1252': 618} left 45 {'action drop -> drop': 8, 'action drop -> fix': 1, 'action fix -> fix': 212} ZWJ 35 -> 35
en-nemotroncc: C1 documents 28 {'documents': 28, 'repaired_documents': 1, 'documents_differ': 1, 'zwj_restored': 0} repairs {'cp1252': 3} left 0 {'action drop -> drop': 1, 'action fix -> fix': 27} ZWJ 658 -> 658
en-nemotroncc-synth: C1 documents 7 {'documents': 7, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {'action fix -> fix': 7} ZWJ 220 -> 220
ind-hi-indiccorp: C1 documents 19 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 11171 -> 11171
ind-mr-sangraha-v: C1 documents 3 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 1 -> 1
ind-ta-sangraha-v: C1 documents 1 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 0 -> 0
ind-te-sangraha-v: C1 documents 1 {'documents': 0, 'repaired_documents': 0, 'documents_differ': 0, 'zwj_restored': 0} repairs {} left 0 {} ZWJ 0 -> 0
math-finemath: C1 documents 261 {'documents': 261, 'repaired_documents': 172, 'documents_differ': 160, 'zwj_restored': 5} repairs {'cp1252': 477, 'cp874': 1433, 'iso8859_7': 5895} left 8 {'action drop -> drop': 23, 'action fix -> fix': 91, 'action keep -> fix': 117, 'action keep -> keep': 30} ZWJ 22 -> 27
files: 951 {'identical': 671, 'of a part whose rows differ': 26, 'record of the run': 5, 'cleaned part, identical': 82, 'part JSON, seconds only': 151, "part report, seconds and the cards' counts (no fix or drop)": 12, 'cleaned part, rows differ': 4}
rule_counts.csv rows only in the earlier run: 22 only in the new: 24
earlier f9c44091 in 1444766 out 1410276 {'drop': 34490, 'fix': 370447, 'keep': 1039829}
new 82346075 in 1444766 out 1410277 {'drop': 34489, 'fix': 370565, 'keep': 1039712}
seconds 91.3
```

## Main's cleaner v1.4 (`5589d8f4`) on sample v0

Commit 10 takes main's `spec_v1_4/clean.py` (`5589d8f4…`). Against commit 9's (`82346075…`) it adds TSAI's still broken
rule to `DA-A3-003` and `DA-A3-004` (#1557) and #1558's rows for 27 packs, none of them a pack of sample v0. Its harm
test and full-sample clean job ran once, on commit 10 (`cd5b9a36`) with commit 11's prose in the working tree
(`v14_main/logs/00_env.txt`):

```
bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/v14_main/run_v14_main.sh <sample packs dir> <log dir>
```

1. `f1_007/harm_v1_4.py` on the 38 sample packs, once with cleaner v1.3 and once with v1.4; then each pack's result
   against `c1_repair/logs/harm_v1_4.json` (`82346075`).
2. Main's `clean_job.py` runs v1.4 on the 86 parts of sample v0, with the settings of `run_c1.sh`'s run (4 workers,
   `"minhash": true`) apart from the cleaner, its pin and the output folder.
3. Its job summary against `run_c1.sh`'s: documents, actions, wall and peak RSS, and each part's output sha256.

**Harm test** (`v14_main/logs/harm_v1_4.json`): main's harm engines, unchanged: Team 1's `harmtest/harm_test.py`
(sha256 `4dcc04bf…`) and Team 2's `teams/02-data-b/tools/harm_test_indic.py` (`22d3064a…`). Each of the 38 packs has
the same result as with `82346075`, with both cleaners: v1.3 28 PASS, 5 FAIL; v1.4 29 PASS, 4 FAIL; no ERROR. Team 2's
engine gives the verdict above: 18 Indic packs PASS, ind-te-sangraha-v FAIL (`DB-C6-001`), cadj-commits PASS.

**The full-sample clean job** (`v14_main/logs/04_against_c1.txt`):

| | v1.4 at commit 9 (`82346075`) | main's v1.4 (`5589d8f4`) |
|---|---|---|
| Documents in, out | 1,444,766, 1,410,277 | 1,444,766, 1,410,276 |
| Drop, fix, keep | 34,489, 370,565, 1,039,712 | 34,490, 370,561, 1,039,715 |
| Wall, peak RSS | 1,915 s, 831 MiB | 1,959 s, 788 MiB |

83 of the 86 cleaned parts are byte-identical. The other 3 are parts of the cards' packs, where the still broken rule
is the only change between the two cleaners:
- en-dclm `part-00000`: drop 865 to 866, fix 6,561 to 6,560. #1463's v1.4 check (`7b7ebfee`) finds R021's document
  (`fb9ef791d9f8f1ae`) dropped, as in v1.3.
- en-dclm `part-00001`: the same action counts (drop 276, fix 2,185, keep 12,661); its output sha256 differs.
- math-finemath `part-00000`: fix 8,304 to 8,301, keep 18,209 to 18,212.

This run compares counts and each part's output sha256; it does not check which documents changed.

The two runs' `clean_job.py` differ too: commit 10 has main's (sha256 `a8930a2a…`, with #1511's change); `run_c1.sh`'s
run had `09ef7970…`.

```
run_c1.sh: cleaner 82346075 runner 09ef7970 manifest c3de2a55 workers 4 in 1444766 out 1410277 {'drop': 34489, 'fix': 370565, 'keep': 1039712} errors 0 parts 86 wall 1915.4 s, peak RSS 830.6 MiB
this run: cleaner 5589d8f4 runner a8930a2a manifest c3de2a55 workers 4 in 1444766 out 1410276 {'drop': 34490, 'fix': 370561, 'keep': 1039715} errors 0 parts 86 wall 1959.2 s, peak RSS 787.6 MiB
83 of 86 cleaned parts byte-identical; parts that differ: 3
  train/en-dclm/part-00000.parquet actions before {'drop': 865, 'fix': 6561, 'keep': 38819} now {'drop': 866, 'fix': 6560, 'keep': 38819}
  train/en-dclm/part-00001.parquet actions before {'drop': 276, 'fix': 2185, 'keep': 12661} now {'drop': 276, 'fix': 2185, 'keep': 12661}
  train/math-finemath/part-00000.parquet actions before {'drop': 2609, 'fix': 8304, 'keep': 18209} now {'drop': 2609, 'fix': 8301, 'keep': 18212}
end to end: 1983 s wall
```

Since #1590 (`3bb52cd5`), main's cleaner is v1.5, `spec_v1_5/clean.py`: v1.4 (`5589d8f4…`) with `DA-A6-001`,
`DA-B4-001`, `DA-D3-005`, `DA-D6-001` and `DB-C5-007` switched off (`987be0b2…`). #1605 (`e442be20`) added two packs
to its cleaner table (`2cac1622…`). Every cleaner run in this folder is on v1.3 or v1.4 (this PR's builds and main's
`5589d8f4…`), and their counts describe that cleaner, for example `DA-D3-005` in the C1 repair section. No run here is
on v1.5.

## Speed

- Hardware: one laptop, CPU only.
- Build of `spec_v1_4/clean.py`: 0.6 s (with the `U+202F` cards: 0.77 s; with `DA-F1-007` narrowed: 0.43 to 0.66 s, 3
  builds; with the C1 cards: 0.44 s). The 11-pack run: 93 s wall, per stage above. The full-sample clean job, 1,444,766
  documents on 4 workers: 2,141 s with v1.3, 2,000 s with v1.4 before the cards, 1,784 s with the `U+202F` cards, 1,887 s
  with `DA-F1-007` narrowed and 1,915 s with the C1 cards; `compare_u202f.py`: 70 s. `run_f1_007.sh`: 2,001 s end to end
  (the harm test of both cleaners 21.8 s, the clean job, `compare_f1_007.py` 92 s), then `count_look_alikes.py` 7.7 s.
  `run_c1.sh`: 2,031 s end to end (the harm test of both cleaners 22.5 s, the clean job, `compare_c1.py` 92 s). The
  language count is bound by the network, not the CPU (its last pass: 1,028 s).
- The special-token count (5 Dec 2026, 18:19 IST): 31.4 s wall for its 47 reads, 4 at a time, bound by the network.
  The positive controls (18:20 IST): 11.3 s, most of it the recount of sample v0's 1,444,766 documents.
- Static audit: the speed rule's three `grep` patterns, on this PR's 19 code files against main
  (`dedup/tests/test_code_lexers.py` and the 18 `.py` and `.sh` files of this folder) and on the cards' code in
  `spec_v1_4/sheets/specv1_4_cards.md`, from the repository root:

  ```
  git diff --name-only d5eb73a6 HEAD -- '*.py' '*.sh' | xargs grep -nE '\.item\(\)|\.cpu\(\)|\.tolist\(\)|\.numpy\(\)|nonzero|torch\.unique|masked_select|synchronize|empty_cache'
  git diff --name-only d5eb73a6 HEAD -- '*.py' '*.sh' | xargs grep -nE 'for .* in range\(.*(expert|n_exp|num_exp|seq|T\b|tok|batch|B\b)'
  git diff --name-only d5eb73a6 HEAD -- '*.py' '*.sh' | xargs grep -nE 'for .* in .*(experts|tokens)'
  grep -nE '\.item\(\)|\.cpu\(\)|\.tolist\(\)|\.numpy\(\)|nonzero|torch\.unique|masked_select|synchronize|empty_cache' teams/01-data-a/spec_v1_4/sheets/specv1_4_cards.md
  grep -nE 'for .* in range\(.*(expert|n_exp|num_exp|seq|T\b|tok|batch|B\b)' teams/01-data-a/spec_v1_4/sheets/specv1_4_cards.md
  grep -nE 'for .* in .*(experts|tokens)' teams/01-data-a/spec_v1_4/sheets/specv1_4_cards.md
  ```

  Two hits, none on a device (nothing here uses one) and none in a loop over documents:
  `scripts/count_special_new_packs.py:159`, `pc.indices_nonzero(hit)` (pyarrow on the CPU, once per read, 47 reads), and
  `scripts/count_special_new_packs.py:279`, the tokenizer's added tokens read into a dict once per run (356 tags). The
  cards: no hit.
- No Python loops: yes. Since commit 10 this PR changes no pipeline code: the cleaner and `CODE_LEXERS` are main's.
  None over a column's documents, tokens or pairs in pipeline code. The cleaner works one document at a time, as
  `clean_job.py` calls it (v1.3's API). Within a document: the three `U+202F` cards are one `str.replace`;
  `DA-F1-007`'s one `re.sub` calls `_mask` once per address it finds, and only in a document with an `@`; `DA-A3-003`
  and `DA-A3-004` return after one regex search on a document without a C1 control, and on a document with one (517 of
  sample v0's 1,444,766, all on the English and math packs) each of the three passes loops over its sequence pattern's
  matches in the pieces not yet repaired. Their byte tables are built once, when `clean.py` is loaded.
  `compare_u202f.py` compares whole columns with pyarrow and loops only over parts, files and JSON fields.
  `compare_f1_007.py` does the same, and loops over documents only where the text differs (4,078 of 1,410,276), because
  the card's pattern needs a lookbehind, which Arrow's RE2 lacks.
  `compare_c1.py` does the same, and takes one at a time only the documents with a C1 control on the English and math
  packs (517 of 1,444,766), as the cleaner takes them. `count_look_alikes.py` picks documents with one Arrow regex call
  and loops over those (47). `harm_v1_4.py` is `run_current_harm.py`'s loop: the harm engines run one gold document at a
  time. `make_new_parts.py` (a test input) loops over the sampled documents. `count_special_new_packs.py` matches a
  read's documents in one Arrow regex call; it loops over files, the 356 tags and at most 30 matching documents a read.
  `run_v14_main.sh` compares two job summaries and loops over their 86 parts.
- Main's cleaner (`5589d8f4…`) on commit 10, from a cold start (a new shell, new output folders), each step through
  `tee` to `v14_main/logs/`: the full-sample clean job, 1,444,766 documents on 4 workers, 1,959 s and peak RSS 788 MiB,
  against `82346075`'s 1,915 s and 831 MiB; `run_v14_main.sh`: 1,983 s end to end (the harm test of both cleaners
  22.6 s, the clean job, the comparison of the two job summaries).
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Tests

`tests.txt`. Commits 10 and 11, after the merge with main (`d5eb73a6`), commit 9's command: 1 failed, 1,060 passed. The
failure is main's `spec_v1_3/tests/test_clean_v1_3.py::test_the_pipeline_settings_pin_this_cleaner`, which fails on main
without this PR: it asserts that `pipeline/clean.json` names `spec_v1_3/clean.py`, and at `d5eb73a6` it names
`spec_v1_4/clean.py` (`5589d8f4…`, #1557, #1558); this PR changes neither file (asked on this PR, comment 7477119216).
#1449 (`9bfe0ac0`, open) replaces it with `test_spec_v1_3_cleaner_is_frozen`, which checks cleaner v1.3 by its frozen
sha256 (`5136c82d…`). Since #1590 (`3bb52cd5`), main's
`spec_v1_4/tests/test_clean_v1_4.py::test_the_pipeline_settings_and_the_stream_pin_name_this_cleaner` asserts a pin
main no longer holds: that `pipeline/clean.json` and `pins_v1.json` name `spec_v1_4/clean.py` (`pins_v1.json` by its
sha256), where main's name `spec_v1_5/clean.py`. It passes in the run of commits 10 and 11, which is on `d5eb73a6`,
before #1590; this PR does not change it. Commit 12 changes prose that no test reads; the tests were not rerun on it.
`dedup/tests/test_code_lexers.py` passes on #1577's lexers, and every test of this folder (`u202f/`, `f1_007/`,
`c1_repair/`) passes on main's cleaner v1.4. `clean.py` built from the cards with their records is byte-identical to
main's v1.4. Commit 9: commit 7's tests and `c1_repair/`'s: 950 passed. Commit 8 changes card text that is not copied
into `clean.py`; commit 9's run is on it. Commit 7: commit 6's tests and `f1_007/`'s: 939 passed. Commit 6: commit 5's
tests and `u202f/test_compare_u202f.py`: 871 passed. Commit 5: the tests of commits 2 and 3 (below) and
`spec_v1_3/tests/test_clean_v1_3.py`: 855 passed. Commit 4 adds only this folder's count script and its results, which
no test reads. Commits 3 and 2: the dedup tests (with `test_code_lexers.py`), the v1.4 tests, `test_pack_table.py` and
`test_clean_job.py`: 754 passed each time. Commit 1: 3911 passed, 4 skipped; Team 8's clickhouse tests 70 passed, 3
skipped. The 3 failures and 3 errors of commit 1's run read no file this PR changes, and every file they read is the
same as on main; `tests.txt` gives each and its run alone.

## Not done

- `spec_v1_3/tests/test_clean_v1_3.py::test_the_pipeline_settings_pin_this_cleaner` fails on main since #1557, without
  this PR: asked on this PR (comment 7477119216). #1449 (`9bfe0ac0`, open) replaces it with
  `test_spec_v1_3_cleaner_is_frozen`, which checks cleaner v1.3 by its frozen sha256 (`5136c82d…`).
- `spec_v1_4/tests/test_clean_v1_4.py::test_the_pipeline_settings_and_the_stream_pin_name_this_cleaner` asserts the
  v1.4 pin, which main has not held since #1590.
- The harm test and the full-sample clean job on cleaner v1.5.
- Team 2's `DB-A1-003` and `DB-A1-004` (#1529) are not in cleaner v1.4 or v1.5: #1557, #1590 and #1605 moved the pin
  without them (asked on #1557, comment 7474579741). On #1529 the Team 2 lead (comment 7479185807) and Team 1 (comment
  7481724492) ask TSAI whether they go into v1.4, which PR builds them, and builder option A or B for the 33 Indic packs
  in `NO_MEDICINE_PACKS`; either option changes the cleaner TSAI names (v1.5 or later) and moves the pin.
  ind-ne-indiccorp, a pack of `DB-A1-004`, has no gold set, so it has no harm test yet: Team 2's Nepali reader is needed.
- The `STATUS` line of medicines 366 to 371 reads `CANDIDATE`, as on main; a change there changes `clean.py`.
- en-nemotroncc's 2 gold documents that `DA-F1-007` still masks: TSAI's gold waiver, recorded in #1449, with the second
  reader's check (comment 7473233321).
- Team 10's licence rows for the 11 packs; the pack table cites the source list until then. Main's pack table carries
  that cite since #1557; TSAI's answer on it is still open.
- TSAI's answer on two pack table values: sci-pes2o's domain `sci` and lane `science`, and the two code rows'
  `language` (`python`, `code`). Main's pack table carries these values since #1557; TSAI's answer is still open.
- The converters (KE2).

## Files

| File | What |
|---|---|
| `scripts/run_new_packs.sh`, `scripts/make_new_parts.py` | the 11-pack run and its test input |
| `scripts/compare_v13_v14.sh`, `compare/` | the full-sample comparison: its two configs, both job summaries, and `compare/logs/` |
| `u202f/run_u202f.sh`, `u202f/compare_u202f.py`, `u202f/test_compare_u202f.py`, `u202f/logs/` | the full-sample comparison of v1.4 with its cards and v1.3, its tests, and its logs (`compare_u202f.json` holds every check and count) |
| `f1_007/run_f1_007.sh`, `f1_007/harm_v1_4.py`, `f1_007/compare_f1_007.py`, `f1_007/count_look_alikes.py`, their tests, `f1_007/logs/` | `DA-F1-007` narrowed: the harm test of v1.3 and v1.4 (`harm_v1_4.json`), the full-sample comparison with v1.4 before it (`compare_f1_007.json`), the look-alike count (`look_alikes.json`), and each step's output |
| `c1_repair/run_c1.sh`, `c1_repair/compare_c1.py`, `c1_repair/test_compare_c1.py`, `c1_repair/logs/` | the C1 repair cards: the harm test of v1.3 and v1.4 (`harm_v1_4.json`, against `f1_007/`'s), the full-sample comparison with v1.4 before them (`compare_c1.json`), and each step's output |
| `v14_main/run_v14_main.sh`, `v14_main/logs/` | main's cleaner v1.4 (`5589d8f4`): the harm test of v1.3 and v1.4 (`harm_v1_4.json`, against `c1_repair/`'s), the full-sample clean job and its comparison with `run_c1.sh`'s run (`04_against_c1.txt`), and each step's output |
| `scripts/count_opc_languages.sh`, `opc_counts/` | code-opc-annealing's documents per language: per subset and in all (`summary.tsv`), per file (`counts_per_file.tsv`), the files read (`files.txt`) and the passes (`passes.txt`) |
| `scripts/count_special_new_packs.py`, `special_tags/` | the special-token count: one JSON per read, `summary.json` and `run.log`; the positive controls, `control.json` and `control.log` |
| `logs/` | the 11-pack run: each step's output, with `/usr/bin/time -l`; `logs/parts/<part>/` per part |
| `samples/raw_sha256.txt`, `samples/inspect.txt` | the sha256 of each fetched 64 KB and what it holds |
| `tests.txt` | the test commands and their last lines |

No Parquet, token or signature file is committed.
