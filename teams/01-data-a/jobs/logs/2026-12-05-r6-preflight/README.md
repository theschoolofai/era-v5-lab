# T01 R6 preflight: cleaner v1.3 before the data run

Re-run of every check on cleaner v1.3 on upstream main, before TSAI starts the data run. Nothing in the cleaner, its sheet, the shard writer or a config
is changed. The only change outside this folder is a test-only fix to the two `test_f1_org_email.py` files (finding 1).
IDs, hashes and counts only; no document text.

> **Record of the v1.3 pin.** Since the pin move to cleaner v1.4 (#1557, #1558, 7 Dec 2026) `pipeline/clean.json` names `spec_v1_4/clean.py`, so
> this folder's `config_check.py` no longer passes on main; it is kept as the check of the v1.3 pin and not re-run. The v1.4 preflight is
> [`../2026-12-07-v14-preflight/`](../2026-12-07-v14-preflight/README.md).

| | |
|---|---|
| Commit | **The results are for upstream main `407a0894` (#1223)** plus this PR's changes: this folder and the test-only fix to `spec_v1_1/tests/test_f1_org_email.py` and `spec_v1_3/tests/test_f1_org_email.py`; no other change in the tree. The first run of this PR was on `5503ddbb` (#1444); the results are the same on both (outputs byte-identical apart from the test file names and the lines the newer checks add). The commit line in [`environment.txt`](environment.txt) is the local checkout the run was on (`407a0894` plus this PR), not a commit of upstream main. |
| Cleaner | `spec_v1_3/clean.py`, SHA-256 `5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a`, `CLEANER_VERSION = "1.3"` |
| Inputs | the 38 sample packs (`week1-packs`, 500 documents each); SHA-256 of every file in [`input_packs.sha256`](input_packs.sha256). All 38 are the hashes the repository already records for these packs. |
| Environment | [`environment.txt`](environment.txt): Python 3.12.16, tree-sitter 0.26.0, tree-sitter-language-pack 1.22.1 (the versions of the R6 evidence), macOS arm64 |
| Baseline | the R6 evidence, [`../2026-12-04-r6-cleaner-v1-3/`](../2026-12-04-r6-cleaner-v1-3/README.md) |

## Command

```bash
PY=<python with the packages of environment.txt> PACKS=<folder with the 38 sample pack Parquets> \
  bash teams/01-data-a/jobs/logs/2026-12-05-r6-preflight/run_preflight.sh
```

It runs, in order: [`config_check.py`](config_check.py), the cleaner rebuild from `specv1_3.md`, `spec_v1_3/scripts/run_current_harm.py`,
`spec_v1_3/scripts/compare_v1_2_v1_3.py` and the four test suites one at a time (`spec_v1_1/tests` and `spec_v1_3/tests` share file names).
`clean()` imports `tree_sitter_language_pack` when a rule hits code and raises without it, so the parser must be installed; the `pipeline` and `ke2`
suites also need torch, tokenizers, pandas and regex.
The script exits non-zero when any check fails (`set -o pipefail`, and an explicit check of the exit code of `config_check.py`, the rebuild, the harm
run and the pack hashes). `run_current_harm.py` exiting 1 for a pack that is not PASS is accepted only when every pack has the status and gold
count of the R6 baseline and the two new cards change, drop and error on the same number of gold documents as there; any other harm result fails the run.

## Results

| Check | Result | File |
|---|---|---|
| `pipeline/clean.json` names `spec_v1_3/clean.py` and pins its SHA-256; `README_clean.md` has the same pin; pin and file are the frozen R6 cleaner v1.3 `5136c82d…`, the value #1502 pins in `teams/02-data-b/pipeline/pins_v1.json` | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| The cleaner rebuilt from `sheets/specv1_3.md` | byte-identical to the committed file | [`pin_and_config.txt`](pin_and_config.txt) |
| Run configs take the clean stage from `pipeline/clean.json` (`prepare_run.py`, `pipeline.json`) | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| `clean.json`: `unsupported_policy` `refuse`, `minhash` `true` | PASS | [`pin_and_config.txt`](pin_and_config.txt) |
| `clean_job.load_clean` refuses a wrong pin; an unregistered pack is refused by `refuse_unknown_packs` and by `clean()`; the table has 38 packs | PASS (15 of 15 checks) | [`pin_and_config.txt`](pin_and_config.txt) |
| Gold harm on the 38 packs | checked against the R6 baseline by the script: 38 of 38 packs with the same status and gold count; `DA-E3-005` and `DA-F1-007` with the same counts | [`harm.txt`](harm.txt), [`harm_summary.csv`](harm_summary.csv) |
| `DA-E3-005` (keys) alone | 33 packs, 4,768 gold documents: 0 changed, 0 dropped, 0 errors | [`harm.txt`](harm.txt) |
| `DA-F1-007` (e-mail) alone | 4 changed, 0 dropped: cadj-commits `47bb35e905ade74d`; en-nemotroncc `45b126bd3b538779`, `48cb07c100d0d901`; ind-bn-fw2 `c1a6de14a0de428a` | [`harm.txt`](harm.txt) |
| v1.2 against v1.3 on all 19,000 sample documents | 18,830 identical, 5 placeholder only, 165 e-mail card, 0 other; equal line for line to the R6 file | [`compare_v1_2_v1_3.txt`](compare_v1_2_v1_3.txt) |
| `spec_v1_3/tests` | 2176 passed, 17 subtests passed (3 errors on main before the test fix, finding 1) | [`tests.txt`](tests.txt) |
| `spec_v1_1/tests` | 2050 passed, 26 subtests passed (3 errors on main before the test fix, finding 1) | [`tests.txt`](tests.txt) |
| `pipeline/tests` | 1022 passed, 2 skipped (Windows-only) | [`tests.txt`](tests.txt) |
| `ke2/tests` | 141 passed | [`tests.txt`](tests.txt) |

`run_current_harm.py` exits 1 when any pack is not PASS; it did so with v1.2 too.

## Findings

1. **6 test errors on main, from a rename in the shard writer, not from the cleaner; fixed here with a test-only change.**
   `test_the_cleaned_document_has_no_address_for_the_shard_writer_to_drop` (math-finemath, math-megamath, sci-finepdfs), now renamed
   `test_a_named_authors_address_is_masked_by_the_cleaner`, in
   `spec_v1_1/tests/test_f1_org_email.py` and `spec_v1_3/tests/test_f1_org_email.py` failed at setup: its fixture read the `SECRET` pattern from
   `shards/shard_writer.py`, and #1276 (`2c58c890`, 4 Dec, after the R6 evidence) replaced it with the key-only `KEY_PATTERN`, so the writer no longer
   drops a document for an e-mail address. Renaming alone would not do: the test asserted that the writer's pattern matches the address, and
   `KEY_PATTERN` does not. The fixture now reads `KEY_PATTERN` (with the `KEY_FORMS` it is built from); the test checks with an address pattern of its own
   that the address is there before cleaning and gone after, as before, and that `KEY_PATTERN` matches neither text. The cleaner, its sheet and the
   writer are unchanged (`clean.py` SHA-256 still `5136c82d…`, rebuild byte-identical).
2. **`DA-F1-007` (TSAI's every-address ruling) puts two packs over the 1% gold limit that the gold contradictions do not explain.** Needs a recorded
   acceptance or a narrower card.
   - ind-bn-fw2: 2 changed + 1 dropped of 227 (limit 2.27); `c1a6de14a0de428a` is new with v1.3.
   - en-nemotroncc: 4 changed of 129. Two are the known gold contradictions (below); the other two, `45b126bd3b538779` and `48cb07c100d0d901`, are from
     `DA-F1-007`, so the pack is 2 of 127 (limit 1.27) even with the contradictions left out. With v1.2 it was 0 of 127.
   - TSAI decides whether to accept the rule as it is or narrow it, and records the waiver. That decision is open; this PR does not change the card or
     record a decision.
3. **Raw FAIL, as with v1.2, explained by gold contradictions:** math-finemath (2 of 86; 0 of 84 without them), sci-finepdfs (5 of 202; 1 of 198),
   ind-te-sangraha-v (2 of 80; 0 of 78), and the two v1.2 documents of en-nemotroncc. A gold contradiction is a gold document the readers marked clean
   that has the disease, so the rule is right to change it. The IDs and reasons are in `spec_v1_1/results/cleaner/harm_tests.md`; the lead agreed to
   leave them out of the count (`spec_v1_1/sheets/decisions_math.md`, `medicine_indic.md`). That report says its rerun "does not supply fresh human
   adjudication or waive the four raw failures", so the waiver for the data run is still to be recorded.
4. **No gold, so the harm test cannot test them:** cadj-notebooks, cadj-stackexchange, ind-ml-fw2, ind-or-fw2, ind-ta-sangraha-s.

## Not covered

- The four-real-parts check of the R6 evidence (`spec_v1_3/scripts/real_part_keys.py`, [`../2026-12-04-r6-cleaner-v1-3/real_part_keys.txt`](../2026-12-04-r6-cleaner-v1-3/real_part_keys.txt)):
  not re-run, because the raw TSAI parts were not available here.
- The production input set: this checks the 38 sample packs, not the run's input manifest (`manifest_sha256` in the run config), which comes from TSAI.
- The writer's five newer key formats. The key backstop of #1276 has five formats added after the old five (Google, GitHub fine-grained,
  Stripe live keys, JWTs, Slack webhook URLs), and its comment says cleaner v1.3 masks them. v1.3 does not mask Stripe live keys or JWTs on
  non-code packs, or Slack webhook URLs on any pack, and the R6 real-part check counted only the old five formats. Team 1's second reader found,
  on raw sample v0 (1,445,740 documents), 43 documents with one of the five; after v1.3 the writer would still leave out 2 as `secret`:
  cadj-commits `770fdccce46127f0` (JWT) and code-python `271ed767a89fcb1c` (Slack webhook). The backstop does its job; masking them is for a card
  in the next spec, outside this PR.
