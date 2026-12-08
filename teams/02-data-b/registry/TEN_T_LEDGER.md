# 10T ledger (authority: 10T total across all stages; supersedes every 24T setting)
Unit: native indic3 non-padding processed tokens (dictionary 12940ddad79d...). Emitted tokens are counted per stage in the stage manifest, not inferred from supply.
| Stage | Ceiling (T) |
|---|---:|
| D1 | 8.30 |
| D2 | 1.50 |
| D3 | 0.15 |
| Post-training (SFT, preference, RL) | 0.05 |
| Total | 10.00 |
Indic share is a fixed 8% of every batch. Reported separately and never added to the ceiling: unique kept records and families, repeated exposures per source (epoch cap enforced per source, not by averaging supply), supervised or action targets, and rollout, reference and reward compute.
Archived: all earlier 24T plans. Status: DRAFT until Rohan confirms the unit.

Measured ledger: `python3 token_ledger.py --store <folder> --ledger TEN_T_LEDGER.md` reads every shard manifest (`*.json` with `token_count` and `pack_id`) under the folder. It prints native tokens emitted per pack, per language and in total, unique documents (`doc_count`), each pack's stage and that stage's ceiling from the table above (a pack whose registry row names no single stage shows `stage unknown`), and the fraction of the 10T used. Padding tokens are never counted. With `--consumed-csv pack,tokens` it also prints the repeat exposure of each source (tokens consumed divided by unique tokens emitted). It writes the same numbers as JSON (`--json-out`, default `<folder>/token_ledger.json`).
