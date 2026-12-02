# Isolated actual-ID integration proposal

`integration_proposal.py` builds a standalone experimental cleaner from a verified
copy of production cleaner `b9e78f73` plus an explicit extension. Production
`spec_v1_1/clean.py`, `pipeline/clean.json` and `shards/pack_table.json` are unchanged.
The generated cleaner stays in ignored local `out/`; it is not an adopted pin.

The default selects **26 packs** with matching review subjects, two unanimous
proceed votes and executed pilots. The other **141 packs are withheld**. This is
a test subset, not a final decision on their profiles or source readiness.
The [proposal](proposal.json) records every selection and route.

| Selected route | Packs |
|---|---:|
| Explicit code parser | 7 |
| Explicit prose F1 (six math, two science) | 8 |
| Shared English rules | 11 |

The extension uses actual candidate IDs throughout. It adds only each selected
profile's rule scopes and an explicit internal F1 route. Code routes supply the
declared parser label internally without changing output metadata. Prose calls
the pinned prose rule; email-only experiments use individually listed IDs. There
is no blanket `cadj-*` rule and no reference-ID substitution. Unlisted IDs retain
the original entry point and behavior.

The proposed `B2-PROPOSAL-BLANK-001` drops blank documents only for selected IDs.
Converter NFC is assumed; no normalization rule is added to the cleaner. Both
blank handling and F1 routing still require cleaner-owner review. This extension
does not add secret rules or settle disputed notebook/prose/LaTeX policies.

## Validation

The real production entry point checked **211 parts**, including the six cached
pilot parts. [Selected verification](validation.json) passes for **29 parts**:
26 synthetic candidate parts plus three cached FineMath parts. All 38 original
controls retain their existing 32 cleaned / six passthrough behavior. Selected
parts match the independent profile expectations, required rule IDs and output
text-hash/metadata checks.

The [whole-inventory result](validation.json) correctly remains **FAIL**:
141 withheld synthetic candidates plus three withheld Kaggle cache parts remain
passthrough. The [part checks](validation.json) preserve this distinction.
No full-inventory success, source acceptance or cleaner approval is claimed.

[Actual-ID probes](validation.json) for the selected subset report 15
matching shared-F1 paths and 11 non-applicable English paths. These checks are
additional to the real clean-job comparison, not a replacement for it or gold.

An opt-in [email-only hypothesis](validation.json) for
`b2-commitpack-full` passes one synthetic candidate part and 38 controls through
the real job. The reviewers disagree on that pack. This proves the proposed
exact-ID route is executable; it does not resolve phone/address or secret-rule
coverage, gold/harm, source terms or their final disposition. It is excluded from
the default subset.

Tejaskumar's complete review at `ad554735` now provides concrete login
false-positive findings for email-only F1. A passing dispatch experiment does
not establish preservation safety: SSH, SCP, database logins and URL userinfo
can be masked. This remains a blocker for email-only adoption and is not
resolved by the complete reviewer coverage. The default 26-pack subset has no
email-only routes and remains unchanged.

[Tests](https://github.com/patilvijay23/era-v5-lab/blob/4d21a5124b6a66b85e23b737d89a1ee3dbc9a42f/teams/01-data-a/onboarding/results/integration-proposal-v1/tests.txt): **227 passed, zero skipped**. Tests cover immutable import,
review conflicts and drift, feedback preservation during CSV/JSON regeneration,
actual-ID routing, explicit hypothesis limits, metadata refusal and the real
production job with all existing controls. [Verification](validation.json)
records code/data hashes, deterministic regeneration and unchanged production
pins for the pre-cleanup run. The [cleanup checks](../cleanup_verification.json)
and [current test log](../tests.txt) verify the consolidated layout. Test/profile matching is not human gold or an independent approval.

## Reproduce

```bash
B2=teams/01-data-a/onboarding
python "$B2/cleaning_decisions.py" --out out/b2-reviewed-decisions-next
python "$B2/integration_proposal.py" --out out/b2-integration-proposal-next
python "$B2/production_dispatch_bundle.py" prepare \
  --decisions out/b2-reviewed-decisions-next/pack_cleaning_decisions.json \
  --out out/b2-integration-dispatch-next --cached-pilots out
# Set B2_CANDIDATE_SHA256 to candidate_sha256 in the generated proposal.json.
python "$B2/production_dispatch_bundle.py" run \
  --bundle out/b2-integration-dispatch-next \
  --candidate-cleaner out/b2-integration-proposal-next/candidate_clean.py \
  --candidate-sha256 "$B2_CANDIDATE_SHA256" \
  --evidence out/b2-integration-dispatch-next-evidence
```

The whole-inventory CLI run exits unsuccessfully because the withheld rows are
still blocked. Inspect selected and withheld rows separately. For a disputed
route experiment, build into another fresh directory with
`--hypothesis-pack <pack-id>`; unknown identities and unresolved metadata cannot
be overridden. Access, attribution, source/model terms, representative gold/harm,
review reconciliation and cleaner-owner adoption remain required. No new data
acquisition or training admission occurs here.
