# New Indic and code-adjacent sources for corpus v1 (Lab 5, Team 2 task 4)

Lab 5 brief, Team 2 task 4: "Clean rules, pack_table rows and parquet conversion for every new Indic and code-adjacent
source." The brief (Team 1, design task 0): a source that is not one of the 38 sample packs is a new source.

## Answer: corpus v1 has no new Indic or code-adjacent source

- TSAI, 22 Nov (`teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json`, `tsai_manifest_approval`): the 38
  sample-v0 pack IDs "are the final allowed training-source universe for corpus-v1 ... No additional packs admitted
  without a separate ruling."
- TSAI, G1 24 Nov (`staged_packs_33.json`): 33 packs are staged, 24 of them Indic or code-adjacent. **All 24 are in the
  38; no staged pack is outside the 38.** `ind-hi-hplt` is in the 38 but not staged.

So task 4 owes nothing for corpus v1 as staged today. The comparison below proves it, and shows the same three items
for the 25 existing packs, because six staged packs still have no clean rule.

## The comparison (all Indic and code-adjacent packs of the 38)

| Pack | Staged v1 | pack_table row, no null | `clean.py` rules on the pack (without F1) | Shared F1 | Data B medicines ready / not ready | Raw parquet parts train / heldout, required columns |
|---|---|---|---:|---|---|---|
| cadj-commits | yes | yes | 0 | yes (e-mail only) | none | 1 / 1, yes |
| cadj-notebooks | yes | yes | **0** | **no** | none | 1 / 1, yes |
| cadj-stackexchange | yes | yes | **0** | **no** | none | 1 / 1, yes |
| ind-bn-fw2 | yes | yes | 15 | yes | 23 / 4 | 1 / 1, yes |
| ind-bn-sangraha-v | yes | yes | 14 | yes | 13 / 10 | 1 / 1, yes |
| ind-gu-fw2 | yes | yes | 11 | yes | 20 / 0 | 1 / 1, yes |
| ind-hi-fw2 | yes | yes | 15 | yes | 14 / 0 | 1 / 1, yes |
| ind-hi-hplt | **no** | yes | 16 | yes | 33 / 16 | 1 / 1, yes |
| ind-hi-indiccorp | yes | yes | 16 | yes | 6 / 1 | 1 / 1, yes |
| ind-hi-sangraha-s | yes | yes | 16 | yes | 9 / 1 | 1 / 1, yes |
| ind-hi-sangraha-v | yes | yes | 16 | yes | 0 / 8 | 1 / 1, yes |
| ind-kn-fw2 | yes | yes | 10 | yes | 7 / 2 | 1 / 1, yes |
| ind-kn-sangraha-s | yes | yes | 12 | yes | 12 / 1 | 1 / 1, yes |
| ind-kn-sangraha-v | yes | yes | 11 | yes | 15 / 1 | 1 / 1, yes |
| ind-ml-fw2 | yes | yes | **0** | **no** | 0 / 3 | 1 / 1, yes |
| ind-mr-fw2 | yes | yes | 13 | yes | 20 / 8 | 1 / 1, yes |
| ind-mr-sangraha-v | yes | yes | 14 | yes | 13 / 7 | 1 / 1, yes |
| ind-or-fw2 | yes | yes | **0** | **no** | 0 / 11 | 1 / 1, yes |
| ind-sa-fw2 | yes | yes | 14 | yes | 27 / 5 | 1 / 1, yes |
| ind-ta-fw2 | yes | yes | **0** | **no** | 0 / 8 | 1 / 1, yes |
| ind-ta-sangraha-s | yes | yes | **0** | **no** | 0 / 9 | 1 / 1, yes |
| ind-ta-sangraha-v | yes | yes | 11 | yes | 17 / 5 | 1 / 1, yes |
| ind-te-fw2 | yes | yes | 14 | yes | 12 / 4 | 1 / 1, yes |
| ind-te-sangraha-s | yes | yes | 14 | yes | 8 / 7 | 1 / 1, yes |
| ind-te-sangraha-v | yes | yes | 15 | yes | 11 / 2 | 1 / 1, yes |

Columns: **pack_table row**: `pack_table.row(pack)` of `teams/01-data-a/shards/pack_table.json` returns the row with
language, script, domain, lane, licence and licence source, none null. **`clean.py` rules**: rule scopes in the
corpus-v1 cleaner (`spec_v1_1/clean.py`, sha256 `b9e78f73...`, the pin of #948) that name the pack. **Data B
medicines**: `indic_rules/rules_status.md` (listed 2 Nov; the cleaner sheet was built later, so the two columns differ).
**Parquet**: sample-v0 raw parts with `doc_id`, `text`, `pack_id`, `lang_label` (`approved_inputs.json`
`required_columns`). The corpus-v1 raw parts use the same layout (TSAI, 22 Nov); Team 2 cannot see them (Gap).

## What is still missing for existing packs (not new, but the same three items)

| Item | Missing for | Status |
|---|---|---|
| Clean rules | `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`, `ind-ta-sangraha-s`, `cadj-notebooks`, `cadj-stackexchange` | pass with the universal rules only (TSAI ruling below). `spec_v1_1/README_clean.md` line 7 says they "pass through unchanged" because `clean.py` has no rule that names them; under the ruling that means the universal rules only, and "not testable" in the evidence. The four Indic packs: `../audit/no_shard_check_v1.md`. The two code-adjacent packs: F1 deferred 24 Nov, no gold set (`f1_rule.py` lines 21-23) |
| pack_table row | none | all 25 rows present, no null |
| Parquet parts | none | all 25 packs have train and heldout parts with the required columns |

**TSAI ruling (review of #1037, 29 Nov):** for corpus-v1 these packs pass with the universal rules only and are marked "not testable" in the evidence, as for packs with no gold set. Before corpus-v2, each needs a pack rule or a written reason why none is needed.

## If TSAI admits a new source

The Indic supply is short (`supply_v1.md`, at 3 reads (TSAI, G6 28 Nov): 425.0B unique tokens at 20T; at the v2 split
(`indic_share_v2.csv`, #1038) Sanskrit limits a run to 20.9B tokens). Each fix by "another source" is a new source, so it needs a TSAI ruling first, then all three items. None is
started. Candidates, from `indic_sources_v1.md` (main) and #959's `new_sources_preliminary.csv` (open PR):

| Candidate | Helps | Licence (card) | Clean rules | pack_table row | Parquet |
|---|---|---|---|---|---|
| Sangraha verified, gu / ml / sa / or (E3) | the four shortest languages | CC-BY-4.0 | none | none | none |
| IndicCorp v2, other languages (E1) | all but hi | CC0 (card) | none | none | none |
| FinePDFs Indic (E4) | hi, bn, mr, ta, sa | ODC-By 1.0 | none | none | none |
| Wikipedia, Wikisource (N2, N3) | sa (Wikisource), all | CC-BY-SA 3.0 | none | none | none |
| Code-adjacent: 8 rows of #959 (commitpack, starcoderdata issues / Jupyter / commits, ...) | code-adjacent | see #959 | none | none | none |

For each one, in this order *(Data B's proposal)*: (1) Team 10 licence row (Lab 5, Team 10 task 1); (2) parquet parts
`<raw>/<train|heldout>/<pack_id>/part-<n>.parquet` with `doc_id` (sha256 of the text, first 16 hex), `text`, `url`,
`lang_label`, `pack_id`, `source`, as sample v0; (3) a pack_table row with all six fields; (4) clean rules harm-tested on
the pack's own gold set, which needs two readers.

## Evidence

The comparison table is the second table `supply_v1.py` prints, and the columns `pack_table_row_ok`,
`clean_rules_on_pack`, `shared_f1`, `datab_medicines_ready_notready`, `raw_parts_train_heldout` and
`raw_required_columns` of `supply_v1.csv`:
```
cd teams/02-data-b/supply
ARROW_DEFAULT_MEMORY_POOL=system python3 -I -B supply_v1.py --repo ../../.. --shards <TSAI 16 Nov p1536 shards> \
    --share ../mix/indic_share_v2.csv --full <#959 dataset_list.csv @43854e4> --raw <sample-v0 root> --out supply_v1.csv
```
Run 30 Nov 2026 on main `a485a151`, wall time 3 s (the table is the same as on main `4464cddb`). The line after the table:
`staged packs not in the 38: none; Indic and code-adjacent packs staged: 24 of 25`.
