# PRD-3 item 1: B2 metadata and licences reconciled against B1

B2's per-pack metadata checked against B1's source lists (#959, pinned `7c142847`), for the four historical metadata
gaps, the seven eligible additions and the licence sources the [evidence index](../README.md) leaves open.
`reconciliation.csv` has one row per pack and field that needs a decision; nothing in it is decided. Every value is
copied from its file, and an empty value stays empty.

```bash
python3 -I teams/01-data-a/onboarding/results/prd3-metadata-v1/build_reconciliation.py
```

It reads `cleaning-decisions-v2/pack_cleaning_decisions.csv` and `new-source-prep-v1/metadata.json` (B2),
`supply/new_sources_preliminary.csv` and `supply/b2_candidates.csv` (B1), the older intake copy
`inventory/new_sources_43854e40.csv`, and the decisions in G10's
`teams/10-post-training/licences/licence_table.md`, and matches B1 rows to a pack by hub ID and subset. Output: 28 rows.

Speed and tests: 0.10 s wall time on one laptop, CPU only; onboarding tests 449 passed. The run log, input pins and
output hash are in [jobs/logs/2026-12-03-prd3-items1-2](../../../jobs/logs/2026-12-03-prd3-items1-2/README.md).

The rule applied is TSAI's Lab Rule 1 (28 Nov), as G10's data request
(`teams/10-post-training/docs/data_request_teams1_2_v1.md`) records it: NC, ND and unstated licences are allowed; the
licence and where it was found are recorded, and for model-made data the generator and its licence.

| Item | Rows | Finding | Decides |
|---|---:|---|---|
| metadata gap | 5 | The four historical gaps (`b2-the-stack-v2-dedup`, `b2-stack-edu`, `b2-nemotron-pretraining-code-v1-synthetic`, `b2-proof-pile-2-algebraic-stack-unresolved`) all lack `language`, because each pack mixes programming languages (the last: an unknown notebook kernel). B1 has no language column, so it cannot fill them. The fifth is translated QA, `en` historically and now unresolved | patilvijay23: split by language or route per record; TEJASKUMAR-REDDY-J on policy |
| revision | 2 | B2 pins `b2-the-stack-v2-dedup` and `b2-stack-edu`; B1 leaves both revisions blank (a missing intake revision, not a conflicting pin) | TEJASKUMAR-REDDY-J |
| attribution | 2 | B1 records attribution as unknown for the Nemotron code and translated-QA subsets (both gated, manual) | G10 and TEJASKUMAR-REDDY-J |
| licence | 10 | No licence on the card, as B1 and B2 both record: four compiler-IR packs, documentation, Wikipedia, arXiv and the two Kaggle/issues packs of starcoder2data-extras, and the issues pack of issues-kaggle-notebooks (the evidence index names only the three Kaggle/issues packs). TSAI's Lab Rule 1 (28 Nov) allows unstated licences once the licence and where it was found are recorded, and both are, so these are records, not open admission decisions | none for admission; their per-file attribution is PRD-3 item 2 |
| licence_source | 1 | `b2-the-stack-github-issues` is recorded three ways: the pinned card (B2), "dataset card (terms accepted 30 Nov 2026)" (B1 at #959) and "no Hub tag; gated-auto" (older intake). Accepting terms grants access to the data; it is not a licence decision | patilvijay23 with TEJASKUMAR-REDDY-J |
| addition | 8 | All seven additions are in B1's list, outside the B2 pin. B1 ranks OpenCodeReasoning-2 (3), Nemotron-SFT-Math-v4 (8), xLAM (12) and Nemotron-SFT Code and MATH (after access); it does not rank Nemotron-SFT General or PG-19. For OpenCodeReasoning-2, Math-v4, xLAM and PG-19, B1's licence source cites the D8 note (#941), while `metadata.json` records the hash of each card read. G10's licence table records decisions for three of them as post-training sets: OpenCodeReasoning-2 "allowed (TSAI admitted, 11 Nov 2026)", Math-v4 "allowed (CC-BY-SA, attribution needed)", and xLAM "allowed (TSAI ruling 29 Nov 2026; …; model licence and release scope stay with TSAI)". xLAM's card says "research purposes only"; the recorded ruling mentions neither that clause nor pretraining use | TSAI to confirm the post-training rulings for B2 (pretraining) use; TEJASKUMAR-REDDY-J for the listing |

Not covered: the remaining 162 packs whose metadata is complete were not re-read against their cards; licences and
terms are compared as recorded, not re-derived.
