# TSAI decision: DT3 growth budgets

Recorded 29 November 2026 from the instructor reply supplied by Udit:

> Answer to the token-budget question: each growth step gets its own 100M to 500M token budget. State this in the PR. The numbers are proxy results, not a production claim.

## Application

- Dense → MoE: its own 100M–500M-token continuation budget.
- Depth growth: its own 100M–500M-token continuation budget.
- Expert-count growth: its own 100M–500M-token continuation budget.
- Matched comparison/control arms use the same declared exposure as the growth arm;
  retain the required seed list, data order and heldout bytes.
- Source training is recorded separately; it does not replace a growth-step budget.
  This reply does not independently prescribe a 100M-token dense-source requirement.
- Report incremental and cumulative trained targets, content/EOS accounting,
  complete-batch rounding, replay/calibration cost and reused-parent costs.
- These small-model results are proxies; they do not validate production-scale
  quality, throughput, memory fit or distributed recovery.

## Existing screening runs

The currently frozen T4 screening plan has a 1M-token dense source and 200k targets
per continuation, across seeds 1234/1235. Its continuations DO NOT satisfy the
instructor's growth-step budget. Preserve their manifests and results as cheap
screening evidence. Do not relabel them as full-budget experiments or modify their
frozen budget/configuration in place.

Use screening findings to choose follow-up arms and prepare a separate, immutable
full-budget study/job request. Account for source and pilot reuse explicitly;
starting new full-budget continuations from the same trained parent gives a clear
comparison boundary. Do not assume compatibility between different frozen studies
or precision modes without an explicit, tested import/identity procedure.

No PR comment, team message, frozen-run edit or training launch was performed.

## PR wording

TSAI clarified that each growth step receives its own 100M–500M-token budget.
We will apply that budget separately to dense-to-MoE upcycling, depth growth and
expert-count growth, with matched controls and at least two seeds. Dense-source
training, incremental/cumulative exposure and screening/replay costs are reported
separately. Existing 200k-token continuations are preliminary screening only.
The resulting small-model measurements are proxy results, not production claims.
