# Candidate cleaning decisions and production dispatch handoff

[Per-pack CSV](pack_cleaning_decisions.csv) and
[structured decisions](pack_cleaning_decisions.json) cover all **167 candidate
pack IDs** in the historical consolidated inventory. Every row records source
identity/revision, metadata/licence claims, proposed profile and ordered rule
IDs, reference packs, privacy coverage limits, current production scope/family,
review/approval fields and training-admission blockers.

| Proposal coverage | Packs | Required decision |
|---|---:|---|
| Matching code parser reference | 15 | Review transfer and gold/harm |
| Science prose reference | 5 | Review transfer and gold/harm |
| Shared math/English rule intersection | 25 | Review transfer, source defects and gold/harm |
| Proposed commits email-only transfer | 118 | Accept limited transfer or supply suitable privacy coverage; phone/address coverage unresolved |
| Unresolved metadata/language | 4 | Resolve classification before an executable transfer |

All **167 currently report unsupported production dispatch**. Approval is
`PENDING`, gold/harm is `NOT_TESTABLE`, and training admission is `BLOCKED` for
every row. Reference scope membership is evidence about the reference pack;
it does not grant approval or production dispatch to a candidate ID.

The [12-source classification queue](unclassified_source_queue.csv) is kept
separate: these additions do not yet have reviewed candidate pack definitions.
Do not invent IDs or count them as executed packs. Eleven SFT/RL-style additions
need a pretraining stage decision; PG-19 needs acquisition/classification review.
Indic ownership remains with Data B, and F2 remains on hold.

The [production dispatch bundle](../production-dispatch-v2/README.md) runs the
real `pipeline/clean_job.py` with actual candidate IDs, synthetic probes and
hash-verified cached pilot inputs. It also preserves the existing 38 packs as
regression controls. It reproduces the current gap and provides strict
verification for a future explicitly pinned integration candidate.

Before a row can be accepted:

1. Review the proposed rules and coverage limits with the cleaner-generation
   owner (Aneesha); obtain implementation review, with Sourav available as a
   second reviewer. Reviewer/approver fields remain unassigned until confirmed.
2. Supply independently labelled two-reader gold and evaluate rule/profile harm;
   synthetic controls and profile-equivalence checks do not replace this.
3. Prepare a reviewed per-rule scope/dispatch patch, regenerate the cleaner and
   record the candidate hash. A scope extension alone may not reproduce parser
   dispatch, NFC/blank guards or candidate language-label handling.
4. Run the production bundle against that candidate. Require exact agreement
   with the reviewed profile, real scope coverage, retained metadata, valid text
   hashes and unchanged existing-pack controls. Resolve the four metadata gaps
   before claiming complete candidate coverage. A deliberately narrower review
   must use an explicitly scoped decision file, not silently omit failing packs.
5. Record adoption approval and the adopted cleaner hash, plus source/stage,
   licence/model-term and downstream acceptance evidence before training use.

The generator intentionally initializes all approvals to pending. A future
reviewed approval record and pipeline admission integration are separate work;
this table does not modify `sources.json`, production scopes, pins or job configs.

Regenerate into a fresh destination:

```bash
python teams/01-data-a/onboarding/cleaning_decisions.py --out out/b2-cleaning-decisions-next
```

The [summary](summary.json) pins the coverage CSV, ownership queue and current
cleaner. Historical execution/blocker fields remain attached to their original
inventory evidence; proposed cleaning is not relabelled as approved execution.
