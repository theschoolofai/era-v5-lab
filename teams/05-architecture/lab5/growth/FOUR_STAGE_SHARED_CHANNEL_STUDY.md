> Status update, 30 November: Run 2 completed and its endpoints/checkpoints were audited. The plan below is retained as its historical specification. See [RESULTS.md](RESULTS.md) for findings and [DT3_DELIVERY.md](DT3_DELIVERY.md) for the current requirement map. References below to waiting for results are superseded; measured routing fails and the token protocol remains unmet.

# Four-stage shared-channel study: current plan and evidence status

Updated 30 November 2026. Owner: Udit Singhania, DT3. This supersedes earlier proposed follow-up shapes, not the completed original-screen evidence.

## Status

The corrected candidate code, GPU qualification notebook and overnight notebook are prepared in an isolated checkout. Local conversion/mechanics and command-compiler checks pass. Returned corrected GPU qualification evidence was audited: both seeds completed 10 continuations each and 6 new-transition kill/resume proofs each; complete held-out timing is 118.7/119.1 seconds. These are engineering checks, not overnight quality results. Current background 2.75M-target training outputs are pending. No overnight completion, BPB ranking or production readiness is claimed. Candidate trainer changes are not integrated into this PR by this documentation-only update.

The earlier 84.57M MoE-parent qualification and held-out timing concern a different architecture and initialization. They do not qualify this corrected study. Full-width-shared and warm-up-based replacement proposals are superseded. The archived original screen remains reproducible and unchanged.

Recorded qualification scope and source ledger:[evidence/shared-qualification-v1](evidence/shared-qualification-v1/README.md). The full frozen candidate trainer and tensor payloads remain outside this preparation commit; reproduction of the GPU comparisons is not claimed from this PR alone.

## Research questions and branches

1. Does selecting shared channels across training domains help compared with a fixed trained-dense selection?
2. Does protecting different ancestral expert families after expansion help compared with ordinary protected sampling?

Both shared and routed expert weights descend from the same trained dense checkpoint per seed. Shared experts select 256 dense FFN channels; routed width is 160. Expert gate/up rows and down columns use matching channel identities. The shared expert is always on. Selected-channel copying is not a full dense FFN copy and does not establish whole-model function preservation.

| Stage | Layers | Routed experts / top-k | Shared experts / width | Total parameters |
|---|---:|---|---|---:|
| Existing trained dense source | 8 | Functional dense: 1 / 1, width 1536 | 0 | 52,628,257 |
| Dense-to-MoE | 8 | 8 / 2, width 160 | 1 / 256 | 52,671,265 |
| Depth growth | 10 | 8 / 2, width 160 | 1 / 256 | 62,910,241 |
| Expert expansion | 10 | 16 / 2, width 160 | 1 / 256 | 92,462,881 |

These are total stored parameter counts calculated from instantiated lab models, not active-parameter or target-scale claims. Every small-model stage is within 49M-100M. The existing approximately 1M-target trained dense source is reused, not retrained for each arm.

The fixed and domain-selected branches split at dense-to-MoE and train separately. Each branch trains both depth mappings at matched budgets. The predeclared terminal-ending path continues to expert growth, then fixed splits into A/C and domain-selected into B/D. There are ten new training continuations per seed: two upcycles, four depth comparisons and four expanded arms; twenty across seeds 1234/1235. Engineering qualification is additional, separately reported compute.

| Final arm | Shared channels inherited from dense | Protected routing after expansion |
|---|---|---|
| A | Fixed | #892 probability-plus-bias sampling |
| B | Domain-selected | #892 probability-plus-bias sampling |
| C | Fixed | Same sampling, constrained to distinct ancestral parent families |
| D | Domain-selected | Same sampling, constrained to distinct ancestral parent families |

A/C share one trained parent and numeric initializer; B/D share theirs. A versus B and C versus D test channel selection. A versus C and B versus D test family protection. This combines testable components; no literature-priority claim is made.

## Matched controls and inherited channels

All overnight arms use the same LR schedule: 5% warm-up, 10% decay, common peak settings; warm-up length is not an A-D factor. Source training cost, per-transition targets and cumulative lineage targets are reported separately. Keep matched data order and token exposure within each comparison, two seeds, FP32 on T4x2, the pinned tokenizer and packed data, and the full approved 1,059-document held-out set for overnight BPB. Selection uses training-only calibration, never held-out bytes.

The domain-selection proxy uses mean absolute SwiGLU activation times down-column norm, normalized within layer/domain, choosing channels by minimum normalized contribution across domains. It is a heuristic to test, not demonstrated channel importance. Fixed selection uses the recorded dense-channel prefix. Routed channels are deterministically selected from trained dense partitions and perturbed; no randomly initialized expert tensor is allowed to survive conversion. New router initialization is identified separately.

Reuse #892's probability-plus-bias sampling and persisted protection window. C/D add the distinct-family constraint only during the post-expansion protected window. All arms return to ordinary top-k after that window. Source-to-child family maps and actual loads/co-selection are logged. A successful checkpoint test does not imply a healthy router.

Depth maps (zero-based) are terminal [0,1,2,3,4,5,6,7,6,7] and interior diagnostic [0,1,2,3,4,5,6,7,0,1]. Both retain every source layer. The terminal map is predeclared for continuation; lower short loss from an interior-ending map alone does not settle head-interface compatibility. Adopting it would require a separately budgeted head-adaptation and held-out revalidation comparison.

## Qualification and overnight limits

The original interactive run lost its outputs and is not counted as completed evidence. Its replacement was launched using Save Version > Save & Run All per the owner. Full final-arm checkpoints are retained; completed intermediate model weights are retained without optimizer state after their dependent children finish. This is not off-machine mid-run backup.


Qualification trains approximately 32k targets per continuation with 16 held-out documents for debug checks. It performs GPU SIGKILL/resume comparisons at the new transition kinds, verifies strict state/optimizer/RNG/loader transfer, and then times one complete official held-out evaluation on the corrected D endpoint for each seed. The existing dense-source recovery evidence stays separately scoped. Those recorded checks have been returned and audited; this does not qualify target-scale execution or full-budget quality.

The overnight notebook requires passing qualification evidence with matching scientific source pins; storage-only controller changes are recorded separately. It freezes one matched continuation budget before training from measured minimum throughput and complete held-out timing, with conservative rate margin, evaluation/setup reserves and an 11-hour target/cap. The candidate bounds are 1M-5M targets per continuation, rounded to full batches; the current frozen budget is 2.75M targets per continuation, rounded to full batches. If measured rates cannot support the minimum, the notebook stops. The wall-time target is an estimate, not a completion guarantee. It retains final overnight checkpoints and active recovery stores; redundant committed copies are removed only after completion checks. Qualification weights are removed after comparisons and hashes have been recorded.

**TSAI requires 100M-500M tokens for each growth step. These overnight continuations remain screening below that requirement.** Aggregating targets across arms or seeds does not satisfy it. Full-budget quality evidence and target-scale eight-GPU validation remain outstanding.

## Evidence boundaries

- Local: tiny trained four-stage transition tests, selected-channel strict loading/tamper rejection, optimizer-state migration, existing A-D mechanics, packed-parent B-only depth command compilation, model counts, package hashes and Python/notebook syntax checked.
- Current GPU: recorded qualification comparisons audited; overnight training findings pending.
- Earlier screen: results, negative router observations and trained-endpoint recovery remain in RESULTS.md and TRAINED_RECOVERY_RESULTS.md; do not combine numeric rankings across the changed architectures.
- Out of this controlled comparison: DroPE, context extension, changing curriculum, reversible backbone, TQP/adapter flush and precision changes. LR reset/re-warm remains DT3/#893 work but is held common here.

Due Wednesday 2 December, 07:00 IST; Monday 30 November is the 70% checkpoint. Keep PR #897 draft.
