# T01 preflight: cleaner v1.4 after the pin move

The preflight of #1449 run once on cleaner v1.4, as TSAI asked after the pin move (#1557, #1558; run of record #1561). The v1.3 preflight,
[`../2026-12-05-r6-preflight/`](../2026-12-05-r6-preflight/README.md), is kept as it was: it is the record for the v1.3 pin. Nothing in the
cleaners, their sheets, the shard writer or a config is changed. The only change outside this folder is a test-only fix to
`spec_v1_3/tests/test_clean_v1_3.py` (below). IDs, hashes and counts only; no document text.

| | |
|---|---|
| Commit | **The results are for upstream main `dad988a8` (#1570)** plus this PR's changes. The commit line in [`environment.txt`](environment.txt) is the local checkout the run was on (`dad988a8` plus this PR), not a commit of upstream main; no file outside this folder was changed. |
| Cleaner | `spec_v1_4/clean.py`, SHA-256 `5589d8f43a147443217f4fc0eb866cbafa01f2ca23fe3fd38747c7ec13fd68d9` (#1558), `CLEANER_VERSION = "1.4"`; compared with `spec_v1_3/clean.py` `5136c82d…` |
| Inputs | the 38 sample packs (500 documents each), byte-identical to the v1.3 preflight's ([`input_packs.sha256`](input_packs.sha256), checked by the script) |
| Environment | [`environment.txt`](environment.txt): Python 3.12.16, tree-sitter 0.26.0, tree-sitter-language-pack 1.22.1, pytest 9.1.1, macOS arm64 |
| Baselines | v1.3: the R6 evidence ([`../2026-12-04-r6-cleaner-v1-3/harm.txt`](../2026-12-04-r6-cleaner-v1-3/harm.txt)). v1.4: [`harm_expected_v1_4.json`](harm_expected_v1_4.json), written before the run from the decisions on #1449 and #1450 |

## Command

```bash
PY=<python with the packages of environment.txt> PACKS=<folder with the 38 sample pack Parquets> \
  bash teams/01-data-a/jobs/logs/2026-12-07-v14-preflight/run_preflight.sh
```

It runs, in order: the input hashes against the v1.3 preflight's; [`config_check.py`](config_check.py); two builds of `spec_v1_4/build/build_clean.py`;
[`harm_v1_3_v1_4.py`](harm_v1_3_v1_4.py) (the loop of `spec_v1_3/scripts/run_current_harm.py`, unchanged, once per cleaner, with main's
engines) and [`check_harm.py`](check_harm.py); [`compare_v1_3_v1_4.py`](compare_v1_3_v1_4.py); six test suites. It exits non-zero when any
check fails (`set -o pipefail`; an explicit exit check of `config_check.py`, the builds, the harm check, the compare and every test suite).

## Results

| Check | Result | File |
|---|---|---|
| `pipeline/clean.json` names `spec_v1_4/clean.py` and pins its SHA-256; pin and file equal `5589d8f4…` (constant in the script) | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| G2 agrees: `cleaner_sha256` in `teams/02-data-b/pipeline/pins_v1.json`; the run of record's `cfg/clean.json` and `pipeline_manifest.json` (#1561) | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| Run configs (`prepare_run.py`, `pipeline.json`, the run of record's manifest) take the clean stage from `pipeline/clean.json`; `refuse`, `minhash: true`; the run of record has the same settings, apart from `minhash: false` authorized by #1582 (checked by value; rerun below) | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| `load_clean` refuses a wrong pin and the v1.3 pin; the cleaner's table has the 76 packs of `shards/pack_table.json`, including the 38 of `approved_inputs.json`; an unregistered pack is refused by `refuse_unknown_packs` and `clean()` | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| `spec_v1_3/clean.py` unchanged (`5136c82d`, the v1.3 run of record's pin) | PASS (22 of 22 checks; 23 of 23 in the rerun below) | [`pin_and_config.txt`](pin_and_config.txt) |
| Two builds from `specv1_3.md` + `specv1_4_cards.md` | byte-identical to the committed file | [`pin_and_config.txt`](pin_and_config.txt) |
| Gold harm, v1.3 | 38 of 38 packs with the R6 status and gold count; `DA-E3-005` and `DA-F1-007` with the R6 counts | [`harm_check.txt`](harm_check.txt) |
| Gold harm, v1.4 | 38 of 38 packs as expected: v1.3's status and gold count, apart from **ind-bn-fw2 FAIL → PASS** (2 of 227) | [`harm_check.txt`](harm_check.txt), [`harm_summary_v1_4.csv`](harm_summary_v1_4.csv) |
| `DA-F1-007` (option A) alone, v1.4 | 33 packs, 4,768 gold documents: 3 changed, exactly the expected ones: en-nemotroncc `45b126bd3b538779`, `48cb07c100d0d901` (the waiver); cadj-commits `47bb35e905ade74d` (role mailbox; pack passes) | [`harm_check.txt`](harm_check.txt) |
| `DA-E3-005` (keys) alone, v1.4 | 0 changed, 0 dropped, 0 errors | [`harm_check.txt`](harm_check.txt) |
| New v1.4 cards alone (`DA-A1-007`, `-008`, `-009` U+202F; `DA-A3-003`, `-004` C1 repair) | 0 gold documents changed or dropped, 0 errors | [`harm_check.txt`](harm_check.txt) |
| v1.3 vs v1.4, 19,000 sample documents | 18,858 identical; 140 e-mail only (option A keeps an address v1.3 masked, nothing else differs; 165 − 25); 2 U+202F/C1 (en-dclm `7b1d879aa4e04769`, math-finemath `4fe1c2fcbad20d13`); **0 other**; 0 keep↔drop. v1.4 without its five new cards and with v1.3's e-mail card equals v1.3 on every document | [`compare_v1_3_v1_4.txt`](compare_v1_3_v1_4.txt) |
| `spec_v1_4/tests` | 179 passed | [`tests.txt`](tests.txt) |
| `spec_v1_3/tests` | 2176 passed (1 failed on main before the test fix) | [`tests.txt`](tests.txt) |
| `spec_v1_1/tests` | 2050 passed | [`tests.txt`](tests.txt) |
| `pipeline/tests` | 1063 passed, 9 skipped (2 for behaviour this OS does not have, 7 need `SUPERTOK_ENC`/`TOP1M_DICT`) | [`tests.txt`](tests.txt) |
| `ke2/tests` | 141 passed | [`tests.txt`](tests.txt) |
| G2: `teams/02-data-b/pipeline/test_stream_v1.py`, `test_pack_stages.py` | 231 passed | [`tests.txt`](tests.txt) |

## Rerun after #1582: MinHash off for the run of record (7 Dec 2026)

Data A's re-review (7 Dec) asked for two changes; neither needs a harm rerun, and the harm, compare and test outputs above are kept as they were.

1. **MinHash off (#1582).** The v1.4 run of record's `cfg/clean.json` now sets `minhash: false` (TSAI, 7 Dec: no signatures and no global
   dedup drop list for this run). `config_check.py` lists the authorized differences in `RECORD_AUTHORIZED` and checks each by value; every
   other setting must still equal `pipeline/clean.json` (which keeps `minhash: true`). Rerun on upstream main `88f8edf1` (#1582's merge),
   where the pin is still `5589d8f4`: **23 of 23 checks pass**, and the two builds are byte-identical ([`pin_and_config.txt`](pin_and_config.txt)).
2. **Stricter harm check.** `check_harm.py` now also requires, on every pack, including the five that already fail in v1.3: v1.4's failing
   rules (both engines) equal v1.3's; `clean()` changes or drops the same gold documents as v1.3 apart from the expected one (ind-bn-fw2
   `c1a6de14a0de428a`); and each new card (`DA-A1-007`, `-008`, `-009`, `DA-A3-003`, `-004`) changes 0, drops 0 and errors on 0 gold
   documents on every pack it runs on. Run on the stored `harm_v1_3_v1_4.json`: 38 of 38 packs with v1.3's failing rules, 33 of 33 with
   the same `clean()` documents, all five new cards 0/0/0: **SAME** ([`harm_check.txt`](harm_check.txt)). A copy of the results with one new
   failing rule in math-finemath, one extra document in sci-finepdfs and one change by `DA-A3-003` fails on all three.

Note: at `88f8edf1`, G2's `test_pack_stages.py::test_the_v1_4_run_of_record_names_the_pinned_cleaner_and_the_streaming_loader_accepts_it`
still expects `minhash: true` and fails on main itself (#1582 changed the config, not that test); #1605 updated it. Not changed here.

Command: `PY=<python> ONLY=config bash teams/01-data-a/jobs/logs/2026-12-07-v14-preflight/run_preflight.sh` (output: [`config_rerun.txt`](config_rerun.txt)).

**After this rerun, main moved on:** cleaner v1.5 (#1590) and two more packs (#1605) moved the pin to `2cac1622` (78 packs), and the v1.4
run of record's `cfg/clean.json` now names `spec_v1_5/clean.py`. This folder is the evidence for the v1.4 pin `5589d8f4`, as the v1.3
folder is for `5136c82d`; its `config_check.py` does not pass on main from #1590 on.

## Test-only fix

`spec_v1_3/tests/test_clean_v1_3.py::test_the_pipeline_settings_pin_this_cleaner` read `pipeline/clean.json` and asserted it pins v1.3. Since
#1558 it pins v1.4, so the test failed on main. It is replaced by `test_spec_v1_3_cleaner_is_frozen`, which checks `spec_v1_3/clean.py`
against the constant `V13_PIN` (`5136c82d…`), as the file already checks v1.2 against `V12_PIN`. A later change updates the constant, not a path.

## Not covered

- **The four-real-part check** (`spec_v1_3/scripts/real_part_keys.py`) was not run: the raw TSAI parts are not available here.
- **The production input manifest** (`manifest_sha256` of the run config) is not checked; only the 38 sample packs.
- **For information, out of scope** (raised by @smitasasindran, 5 Dec): neither v1.3 nor v1.4 has a card for three of the writer's newer key
  formats (#1276): Stripe live keys and JWTs on non-code packs, and Slack webhook URLs on any pack. This was not asked of v1.4 or of this PR.
  The writer's key backstop catches them and leaves the document out as `secret`: 2 documents on raw sample v0 (cadj-commits
  `770fdccce46127f0`, code-python `271ed767a89fcb1c`).
- **Harm on the 38 newer packs** (11 of #1450, 27 of #1558): they have no gold set, and only the shared cards run on them. The config check
  covers their registration only.
