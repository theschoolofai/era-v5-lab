# PRD-3 item 3, part A: per-pack rule transfers

For every B2 pack, the cleaning route proposed for it, the rules that route runs, its reference packs, and the rules
those reference packs run in the pinned cleaner that the route leaves out. `rule_transfers.csv` has one row per pack:
the 167 B2 packs and the eight addition packs. Every status is PENDING; nothing here approves a transfer.

```bash
python3 -I -B teams/01-data-a/onboarding/results/prd3-transfers-v1/build_transfers.py
```

It reads `cleaning-decisions-v2/pack_cleaning_decisions.csv`, `new-source-prep-v1/metadata.json`,
`review-import-v1/review_ledger.json`, the experimental route map in `integration_proposal.py` and the profiles in
`source_profiles.py`. It loads `spec_v1_1/clean.py` in memory after its sha256 pin check (`b9e78f73…`) to read the
rule scopes; the cleaner file is not written.

Speed and tests: 0.32 s wall time on one laptop, CPU only; onboarding tests 449 passed. The run log, pins and output
hash are in [jobs/logs/2026-12-03-prd3-item3](../../../jobs/logs/2026-12-03-prd3-item3/README.md).

## Routes and what each leaves out

| Route | Packs | Reference packs | Phone and address (as recorded) | Reference rules not transferred |
|---|---:|---|---|---|
| `preserve-f1-v2`, email-only | 92 | `cadj-commits` | not covered | none: `cadj-commits` runs only the shared F1 |
| `preserve-f1-v2`, code parser | 15 | `code-cpp`, `code-java`, `code-js-ts`, `code-python` | the code pack's F1, in comments and strings | the code pack's own 11 to 15 rules, including the secret rules DA-E3-003 and DA-E3-004 |
| `preserve-f1-v2`, science | 5 | `sci-finepdfs` | not recorded | 24 `sci-finepdfs` rules, including DA-F1-006 (a quarantine list of nine `sci-finepdfs` document IDs) |
| `email-login-safe-v1` (opt-in experiment) | 17 | `cadj-commits` | not covered | none; secret-rule coverage recorded as pending |
| `markup-prose-login-v1` (opt-in experiment) | 9 | `sci-finepdfs` | prose F1 outside markup; math and unknown code email-only | the same 24 `sci-finepdfs` rules |
| `english-shared-v1` | 18 | `en-dclm`, `en-fineweb-edu`, `en-nemotroncc` | DA-F1-005, the English F1, is transferred | DA-A8-003, DA-A8-004 (`en-nemotroncc` only) |
| `math-shared-v1` | 7 | `math-megamath`, `math-finemath` | not recorded | nine source-specific rules: seven FineMath, two MegaMath |
| `nemotron-sft-math-v4-v1` | 1 | `math-megamath`, `math-finemath` | not recorded | the same nine, plus DA-C8-002 (excluded on purpose) |
| none proposed | 11 | | | four packs with incomplete metadata (item 1's gaps) and seven blocked addition packs |

## Findings

- **The recorded transfers match the pinned cleaner.** All 163 recorded rule lists recompute identically with
  `source_profiles.Profile`; the other 12 rows have no rules recorded or are additions.
- **Phone and address:** 109 packs (the 92 email-only and the 17 on the email experiment) run F1 for emails only, as
  recorded. The 9 markup packs run prose F1 outside markup. Of the other 46, the 18 English packs carry DA-F1-005,
  the English F1 that Smita's review of `218737cf` found masks phones and street addresses; for the code-parser,
  science and math routes the coverage is not recorded. Part B measures every route on the same synthetic strings.
- **Secret rules:** the 15 code-parser packs leave out DA-E3-003 and DA-E3-004. The 109 email-only packs have no secret
  rules either, but the reference comparison cannot show it, because `cadj-commits` has none; the reviewers' notes in
  the review ledger record it instead.
- **Source-specific rules** are left out by design: `math-shared-v1` and `english-shared-v1` take only the rules all
  their references share.
- **DA-C8-002** is the only rule excluded beyond that intersection, for one pack: see the
  [exception request](da_c8_002_exception.md) (part C).
- **The 26 experiment packs' ledger votes were cast on `profile_v2`.** Their route has changed since, so those votes
  do not cover it, as `integration_proposal.py` marks.

## Columns

`route_basis` says where the route comes from. `reference_rules_not_transferred` lists each left-out rule with the
reference packs that run it; it compares only with the recorded references. `recompute_check` is "matches" when the
recorded rule IDs equal a fresh `Profile` build. `ledger_votes` and `ledger_final_decision` are quoted from the
review ledger. `decides`: Kunal for the rules, Tejaskumar for the privacy route, the cleaner owner for any production
scope.

## Not covered

- No document was cleaned; the phone and address coverage is as recorded until part B.
- Where the reference is `cadj-commits`, the table cannot show what the in-38 code packs run beyond F1.
- The fresh reviews at `218737cf` (in `reviews/fresh-218737cf/`) are not merged into the vote columns.
