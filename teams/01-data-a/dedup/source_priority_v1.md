# Source priority v1: Which copy survives

**Status:** v1. Who agreed each rule, and when, is in the decision log at the end of `dedup_design_v1.md`.

When dedup (`dedup_design_v1.md`) finds a group of duplicates, the rules below choose the survivor. They are applied **in order**: each rule only breaks the ties left by the one above. `dedup_log.jsonl` records the rule that decided (`priority_rule`).

| Order | Rule | The copy that survives |
|---:|---|---|
| 0 | Held-out first | Every held-out copy. Dedup never removes a held-out document |
| 1 | Licence | A copy whose pack has a usable licence |
| 2 | Provenance | A copy with a source URL |
| 3 | Completeness | The longer copy |
| 4 | Pack order | The copy in the pack ranked first, then the lowest `(split, part, doc_id)` |

## Rule 0: held-out first

The sample splits every pack into `train/` and `heldout/`. G3 (tokenizer) uses the held-out documents to choose and check the tokenizer, not to train it (`teams/03-tokenizer/COMPARE.md`), so removing one would change G3's results.

| Pair | What happens |
|---|---|
| train ↔ train | Rules 1–4 choose the survivor |
| train ↔ held-out | The held-out copy survives and the train copy is removed, which also removes the leak |
| held-out ↔ held-out | Nothing is removed; the pair is reported to G3 |

Rule 0 overrides rule 1: a held-out document is kept even if its pack's licence would rule it out, and is reported instead. Dedup never shrinks the held-out set.

## Rule 1: licence

- **Usable:** permissive licences (e.g. MIT, Apache-2.0, BSD, CC-BY, CC0, public domain), CC-BY-SA, **any NC (non-commercial), any ND (no derivatives), and unstated licences** (TSAI, Lab 5 lab rule 1, 28 Nov 2026: "NC, ND and unstated licences are allowed").
- **Not usable:** a pack marked `false` in `dedup.json`, and a pack with no entry there (`default_licence_usable: false`). After 28 Nov a pack is marked `false` only for Team 10's generator exclusions (`licence_status_before_scale_v1.md`, "The rule applied": text made by closed OpenAI, Anthropic or Google models, by Llama models, or by models whose licence carries use restrictions, such as OpenRAIL-M), which lab rule 1 does not mention; whether they still stand for pre-training is open (Open items). A copy with an unusable licence never survives.
- **The licence column is kept.** Every pack still records its licence and where that licence is recorded (`license` and `license_source` in `shards/pack_table.json`, #966, written into every shard manifest). "Unstated" is a recorded value, not a gap: Team 10's row says where it was looked for (e.g. HAWP: "unstated (no `LICENSE` file in repo, checked 28 Nov)"), and the pack's `license_source` still points at that row (`licence_table.md@<rev> (Stage 0)`). `pack_table.row()` refuses a null licence, and #966's test keeps every pack in `pack_table.json` licensed.
- If no copy in a group has a usable licence, every train copy is removed. A train document in an unusable pack is also removed when it has no duplicate match; it receives a size-one rule-1 group for ledger accounting. Held-out documents remain.
- **Applied per pack.** The sample has no per-document licence column, so a pack's licence applies to all its documents. `dedup.json` holds the map (`licence_usable`, with `default_licence_usable` for packs not listed).
- **All 38 sample-v0 packs are usable, from G10's licence table** (18 Nov). G10's table on `main` (`teams/10-post-training/licences/licence_table.md`, "Stage 0: Foundation data", #524, 17 Nov) lists all 38 packs, each with the decision "TSAI reserves" (In). `dedup.json` now lists every pack in `licence_usable` as `true`, with `default_licence_usable: false`, so a pack missing from the map is unusable, never silently usable; a pack that joins later needs its G10 row first. On the rerun's files this changes no output: the remove list, log, groups and both reports are byte-identical, and only `licence_default_used_for` in the summary goes from 38 packs to none. **G10 owns the licence decision.**
- **28 Nov 2026 (TSAI, Lab 5 lab rule 1):** NC, ND and unstated licences are allowed, for all data, post-training data too (as Team 10 records it in `licence_table.md`, 1ee65d5c). Was: not usable. No sample pack changes: all 38 were already usable, so the remove list and groups on the sample are unchanged. The change matters for packs that join later (B2): an NC, ND or unstated source gets its row and `true`, where before it would have been removed.
- **Earlier (11–12 Nov):** G10's table then listed 8 of the 38 packs, so `licence_usable` stayed empty and every pack used `default_licence_usable: true`, for that experiment only (TSAI, 12 Nov). `code-js-ts` (per-file upstream licences) and `ind-hi-hplt` (CC0 packaging, web terms for the text) were left open; G10's Stage 0 rows now cover both, with `ind-hi-hplt`'s web terms noted for TSAI. Neither changed the remove list on the 5 Nov run or the rerun.

## Rule 2: provenance

Prefer the copy with a non-empty `url`. Dataset and licence are known from the pack for every document, so the URL is the only part of provenance that differs between copies. The survivor keeps its provenance record; the removed copies stay traceable through the log.

## Rule 3: completeness

Prefer the copy with the longer normalised text, so a complete copy beats a truncated one.

## Rule 4: pack order

The spec defines no pack order, so v1 uses the order in which `clean.py` lists the packs. `clean.py` lists only the 13 Data A packs (its `_FAMILY` map); the 25 Data B packs have no list in either team's code, so they follow in alphabetical order of `pack_id`. This list is the authority, even if `clean.py` is later reordered, and `dedup.json` holds the same list.

1–13, Data A, in `clean.py` order: `code-go`, `code-js-ts`, `code-java`, `code-cpp`, `code-rust`, `code-python`, `en-fineweb-edu`, `en-dclm`, `en-nemotroncc-synth`, `en-nemotroncc`, `math-megamath`, `math-finemath`, `sci-finepdfs`.

14–38, Data B, alphabetical: `cadj-commits`, `cadj-notebooks`, `cadj-stackexchange`, `ind-bn-fw2`, `ind-bn-sangraha-v`, `ind-gu-fw2`, `ind-hi-fw2`, `ind-hi-hplt`, `ind-hi-indiccorp`, `ind-hi-sangraha-s`, `ind-hi-sangraha-v`, `ind-kn-fw2`, `ind-kn-sangraha-s`, `ind-kn-sangraha-v`, `ind-ml-fw2`, `ind-mr-fw2`, `ind-mr-sangraha-v`, `ind-or-fw2`, `ind-sa-fw2`, `ind-ta-fw2`, `ind-ta-sangraha-s`, `ind-ta-sangraha-v`, `ind-te-fw2`, `ind-te-sangraha-s`, `ind-te-sangraha-v`.

Within one pack, the lowest `(split, part, doc_id)` wins.

**Effect on the sample:** the order of the Data B packs matters only for cross-pack pairs with a Data B pack on at least one side: 23 of the 50 cross-pack qualifying pairs in TSAI's overlap rerun on the #244 cleaning (14 between two Data B packs, 9 between a Data A and a Data B pack; the same counts as on 5 Nov), out of 1,414,996 documents. Most are the same Indic text in a FineWeb-2 (`fw2`) pack and a Sangraha (`sangraha-v`) pack; with this order the `fw2` copy survives. The Data B lead may ask for a different order, with a reason, by Fri 13 Nov 2026.

## Example

Four copies of the same article:

| Copy | Pack, split | Pack licence | `licence_usable` | `url` | Words | Result |
|---|---|---|---|---|---:|---|
| A | science, train | CC-BY-NC | true (NC allowed from 28 Nov) | yes | 1,200 | **Survives** (decided by rule 3) |
| B | science, train | CC-BY | true | empty | 1,300 | Removed at rule 2 |
| C | math, train | CC-BY-SA | true | yes | 1,000 | Removed at rule 3 |
| D | english, train | CC-BY, text written by a closed model | false (generator exclusion) | yes | 1,400 | Removed at rule 1 |

Rule 1 removes D. Rule 2 removes B, the only one left without a URL, even though it is longer. Rule 3 keeps A over C, because it is longer. Before 28 Nov, A would also have been removed at rule 1 (NC), and C would have survived at rule 2.

If B were in `heldout/`, B would survive at rule 0, and A, C and D would be removed.

## After dedup: F2

The pipeline order is **Clean, then Dedup, then F2** (TSAI, 12 Nov). F2 (benchmark contamination, matched against G9's fingerprints) runs on the deduplicated data, so among the copies of a group it sees only the survivors.

- If F2 removes the survivor of a duplicate group, the removal stands. **No other copy of the group is promoted** in its place, so the group can end with no copy in the data.
- These groups are **counted and listed in the report**: for each, the survivor F2 removed, as `(pack_id, split, part, doc_id)`, and the group's size.
- A group can have more than one survivor, because every held-out copy survives (rule 0). Reading used here: such a group counts as soon as F2 removes any one of its survivors.

## Not used in v1: fewer fixes

Preferring the copy that cleaning changed least was considered and dropped, because no per-document record of fixes exists: `clean.py` returns only the action and the new text, `run_clean.py` records only dropped and failed IDs, and `run_tokenizer_sample.py` counts rules per part, not per document. The v2 candidate needs no change to the cleaning tools: raw and cleaned text share a `doc_id`, so dedup can measure how much each copy changed (e.g. `1 − difflib` ratio) for the pairs it finds and keep the copy that changed least.

## Open items

- G10: licence rows for any pack that joins after the 38 sample packs (they are unusable until listed). An NC, ND or unstated licence is now a usable row, not a reason to leave the pack out.
- TSAI: do the generator exclusions (closed OpenAI, Anthropic or Google models, Llama models, OpenRAIL-M output) still stand for pre-training? Lab rule 1 names only NC, ND and unstated. One sign that they may be relaxed: TSAI ruled on 29 Nov 2026 that `Salesforce/xlam-function-calling-60k`, partly written by DeepSeek-V2-Chat (DeepSeek Model License, which carries use restrictions), is allowed under the 28 Nov rule (`licence_table.md`, fc90ca04). That ruling is for post-training data and names one dataset, so it does not settle pre-training. If they are dropped too, rule 1 has nothing left to remove except packs with no row.
- Data B lead: any objection to the alphabetical order of their 25 packs, with a reason, by Fri 13 Nov 2026.
