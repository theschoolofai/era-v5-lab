# Production dispatch test bundle

The real `pipeline/clean_job.py` ran locally with the pinned production cleaner
`b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10`.
No production cleaner, scope, pin, source registry or job config was changed.
No network or F2 execution is used by this bundle.

| Input | Parts | Rows |
|---|---:|---:|
| Actual 167 candidate pack IDs, six synthetic probes each | 167 | 1,002 |
| Existing 38 production-table packs, six regression probes each | 38 | 228 |
| Cached Kaggle/FineMath broader pilot inputs | 6 | 48 |
| Total | 211 | 1,278 |

Synthetic probes cover private email, exempt example-domain email, public-role
contact, NFC/compatibility characters/joiners, numeric expressions and blanks.
Synthetic fixtures include `url` and `source` metadata. Candidate input language
labels remain the actual proposed labels; unresolved synthetic probes use `und`
only to test current dispatch, without resolving their metadata. Cached pilot
manifests/parts are hash-verified before staging. Raw/expected text and Parquet
stay under ignored local `out/`; published reports contain counts/hashes only.

**Result: baseline fixture verification PASS; production dispatch gate FAIL;
training admission BLOCKED.** All 167 candidate IDs and all six cached candidate
parts report `unsupported_passthrough`. Their texts/metadata match the current
cleaner's behavior, which is the gap this baseline is intended to expose. A
baseline test passing must never be reported as candidate cleaning/admission
passing. See [summary](summary.json) and [per-part checks](part_checks.json).

[Bundle context](bundle_context.json) pins implementation/config/pack-table
hashes, local fixture/manifest hashes and runtime versions. Validation:
**168 passed, zero skipped**; see [test log](tests.txt).

The existing 38 controls matched their current behavior. Thirty-two report
`cleaned`; six already report passthrough under the pinned cleaner:
`cadj-notebooks`, `cadj-stackexchange`, `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`,
`ind-ta-sangraha-s`. These are existing coverage statuses, not changes introduced
by this work. Candidate verification preserves their existing status/rule scopes
and output behavior; deciding whether to extend those scopes is separate work.

Every retained output's `text_hash` and `key_words` values were checked against
the production H1 hash function. Hash-key normalization is distinct from changing
the retained text. Input/output part hashes and metadata are checked as well.

Prepare and reproduce using fresh destinations:

```bash
B2=teams/01-data-a/onboarding
python "$B2/production_dispatch_bundle.py" prepare \
  --decisions "$B2/results/cleaning-decisions-v2/pack_cleaning_decisions.json" \
  --out out/b2-production-dispatch-next --cached-pilots out
python "$B2/production_dispatch_bundle.py" run \
  --bundle out/b2-production-dispatch-next --evidence out/b2-production-dispatch-next-evidence
```

`--cached-pilots out` expects the existing `b2-broader-kaggle-v1` and
`b2-broader-finemath-v1` output caches. Omit it for a synthetic-only bundle;
such a run must not be reported as exercising cached source documents.

Once a separately reviewed integration cleaner exists, use the same prepared
bundle with its explicit path and SHA-256:

```bash
python "$B2/production_dispatch_bundle.py" run \
  --bundle out/b2-production-dispatch-next \
  --candidate-cleaner "$B2_CANDIDATE_CLEANER" \
  --candidate-sha256 "$B2_CANDIDATE_SHA256" \
  --evidence out/b2-candidate-dispatch-next-evidence
```

Candidate mode exits unsuccessfully if candidate text/metadata differs from the
proposed profile, the job reports passthrough, or required proposed rule IDs are
missing. Existing-pack regressions also fail. The cleaner pin and bundle inputs
are checked before execution. Unresolved metadata has no executable proposal and
fails candidate verification. Reusing today's cleaner as a purported integration
candidate is covered by an automated rejection test.

Expected candidate outputs come from the proposed profiles, not human gold.
Even a future dispatch gate PASS leaves approval, gold/harm, source acceptance
and downstream gates pending; this tool always records training admission as
blocked. It does not implement production source admission or adopt a cleaner.
