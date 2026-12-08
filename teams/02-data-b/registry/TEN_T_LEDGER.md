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

Measured ledger (supply, not consumption): `python3 token_ledger.py --store <store root> --ledger TEN_T_LEDGER.md` reads the done receipts `<store>/done/<part>.json` and the shard manifests they list in `outputs` (size and sha256 checked; the receipt's tokens must equal the manifests'). A manifest no receipt lists is not counted, and a shard id committed twice for one split is refused. Splits stay apart: the headline is the train supply, validation is listed under `splits`. `doc_count` is reported as physical records; unique documents stay empty until deduplicated ids support them. A pack's stage comes from the stage ids (D1, D2, D3, SFT, RL, DPO) in the registry text; several ids give a combined key with no ceiling. `--consumed-csv` takes one `pack,tokens` row per pack (a repeated pack is refused).

Processed exposure (the 10T meter): `exposure_ledger.py` is an append-only, locked event log. Each learner update attempt records `loaded = processed + padding`, supervised targets, TST members and auxiliary-head targets, per stage, source and language. The meter is native non-padding input tokens before TST merging. It refuses an event that passes the global 10T cap or a stage ceiling, counts a duplicate event id once, and counts a rerun with a new attempt id again. `commit` binds events to the accepted checkpoint lineage as a second counter. `token_ledger.py --exposure-log` prints both beside supply. The trainer must call `ExposureLedger.record` before each update; that call is not yet wired into the trainer (open).

Admission: a pack is queued only with `--registry` and `--lanes` (queued=yes, nonzero cap, active=yes, 40-hex revisions, concrete sha256). `make-queue` writes `<queue>.admission.json`; every queue entry carries its digest and `run` refuses an entry without it. A PILOT dataset reserves files in the durable `--pilot-ledger` (idempotent, shared by all builds) and its kept tokens are charged after encoding against `pilot_ceiling_tokens`.
