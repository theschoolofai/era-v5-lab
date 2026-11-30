# Review readiness: DT3 growth study

30 November 2026. This is a submission checklist, not production approval.

**Proposed solution, to be tested to TSAI's protocol.** As in approved #892, early screens may support a reviewable proposal when their scope, failed gates and untested components are explicit. The token requirement itself is not claimed met. Approval of #897 remains TSAI's decision.

| Review item | Status and next action |
|---|---|
| Complete DT3 recipe | Written in DT3_DELIVERY.md: inherited dense channels, clone/perturb, depth maps, interior-head handling, expert growth, role/key checks, state and eight-GPU placement. |
| Target source attribution | Brief plus #906 a92ca081. Our always-on shared variants are independently counted; reference designs are not silently edited. B3 misses the active band and FP32 fit. |
| Run 1 and Run 2 findings | Main report, tables and figures exist. Preserve different budgets/packing/geometry; no pooled causal comparison or decisive A–D winner. |
| Input/result verification | Run 2 ledger 345 checks, twenty checkpoint payloads verified, selected repeated endpoint evaluations. Never call these twenty kill tests. |
| Recovery coverage | Two earlier dense records plus twelve transition qualification records. Interior maps, final A/B and newly composed GPU source are not independently certified. |
| LR handoff | Run 1 mixed result retained; six-run 0%/1%/5% expert-growth screen handed off. Explicit cold optimizer reset in every new arm. Wait for evidence before adding conclusions. |
| Routing ownership | DT4 owns tuning. DT3 reports concentration/family failures and keeps progression conditional; no A7x quality claim. |
| Integration/default behavior | Main a485a151 composition: 580 passed, 12 skipped, 125 subtests, including #1084 and ordinary-trainer equivalence. Temporary #1006 stand-in contract checks: 18 passed, two skipped, ten subtests. Cross-team recheck: G10 route replay 41 passes, G9 model/scorer six, selected G7 eight, G8 36. Shared MoE.forward retains main’s source hash; growth runtime is explicit. CPU integration only; no fresh GPU qualification. |
| Loader wiring | #991 merged; #1006 remains open. Borrowed adapter/trainer/progress wiring is excluded from our code commit. Packed preparation explicitly requires #1006; no replacement loader. |
| Precision and systems | FP32 T4 measurements only; EP8/BF16/offload arithmetic is conditional. Direct idle time remains unmeasured. |
| Publishing | Revised description and report remain local. Review targeted changes before commit/push; no unrelated team files. |

## TSAI's earlier review points

- The two target scales come from the brief; #906 supplies worked reference geometries. DT3 proposes a shared growth variant, not production size selection.
- At approach base `8440077f24e89fab7d8baefa86d857ccd8c2978f`, `harness/week2/optim.py`, function `uses_muon`, restricted 2D membership to block matrices. Its docstring stated “The embedding projection, heads and norm gains stay on AdamW.” This is historical evidence of the mismatch, not a statement that it remains on main. Shape grouping and idle-gradient fixes subsequently landed separately; do not reintroduce the old grouping.
- Keep report prose free of em dashes and distinguish recorded histories from current implementation status.
- Each growth step has its own 100M–500M-token requirement. Our 2.75M continuations and the new LR screen remain below it; all recommendations retain the proposed-solution label.

## After the LR evidence returns

1. Verify six completions, one initializer per seed, identical data-prefix hashes/exposure and the three resolved schedule fractions. Verify fresh optimizer state is declared rather than falsely inherited.
2. Extract actual rounded warm-up updates/targets, complete held-out denominators, initial/final/recovery BPB, gradient/clipping, routing, throughput, memory and optimizer share.
3. Report both seed differences and all failures. Keep 5% as reference if the ranking is inconsistent; never choose solely from the lowest single BPB.
4. Add a compact figure/table and hash-pinned evidence. Leave target-scale claims, other growth stages and routing remedies outside the measured conclusion.

No new broad growth experiment is needed merely to write a complete proposal. Fresh qualification, longer exposure and target execution remain separate future checks.
