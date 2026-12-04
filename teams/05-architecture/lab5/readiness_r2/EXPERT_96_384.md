# Expert growth closure: 96 to 384

**Draft, IN PROGRESS.** Due Sun 6 Dec 2026, 12:00 IST. Expand an existing 96-expert model to 384 at proxy size WITH optimizer carry; record step-zero loss change and recovery within 200 updates. This is not another dense-to-MoE test.

## Relation to #1299

Reuse the accepted comparator/recovery checker from merged #1299. TSAI already specified the separate dense-to-MoE recipe: half-width routed dense partitions, 1% seeded perturbation, epsilon-0.1 routed W_down, full shared clone and fresh router. We are not asking those questions again. Those facts do not specify optimizer migration for later 96-to-384 expansion; do not assume the router must be freshly reset again.

## CPU preflight

Uses the real lab model, strict growth_experts conversion and migrate_optimizer_state. Actual counts: 96 and 384. Placeholders: one layer, width 8, expert width 4, one shared expert, top-2, vocab 31, length 4, FP32, seed 1234, PyTorch 2.14.1+cpu. Not an approved proxy shape.

All source buffers are populated through one real optimizer step with explicit synthetic gradients. This is a state-audit fixture, NOT a trained checkpoint. Zero perturbation is a mapping sanity check, not a production expansion decision.

| Measurement | Result |
| --- | --- |
| Existing mapping | child modulo 96; four children per parent |
| Expert matrices mapped | 1,152 |
| Unchanged parameter states copied exactly | 12, without aliasing |
| Expanded expert matrix states reset | 1,152 |
| Router state reset | 1 |
| Source optimizer unchanged | Yes |
| Parent mean NLL | 3.534312384469 |
| Grown mean NLL | 3.543299538749 |
| Signed step-zero change | +0.008987154279 |
| Absolute / relative change | 0.008987154279 / 0.002542829638 |
| Scored targets | 14 synthetic targets |
| Production carry / recovery verified | No / No |

This loss change is diagnostic, not evaluated against an approved tolerance. Fixed top-2 cloning can change selected parent families. Passing tests expose state resets; they do not count them as production carry. Full config, state hashes and measured values: [CPU result](expert_96_384_cpu.json).

## Pending and remaining

1. Point to the production 96-to-384 conversion/carry implementation or interface: expert/router mapping and which buffers/counters copy, scale or reset.
2. KE2 proxy config/checkpoint, evaluation pin and tolerance; clarify first return versus the update-200 endpoint. Both will be recorded meanwhile.
3. Implement confirmed carry with strict tensor/counter checks, use a trained proxy source with pinned inputs, and retain the complete 200-update loss trace.

**Needs GPU run** for proxy recovery. Current proof is CPU preflight only. Existing training/conversion behavior is unchanged. The audit takes models, optimizers and a receipt; production interface alignment will be checked. Plans do not set model scale; runs use the production scale TSAI sets.

## Reproduce

```text
python -B -m pytest teams/05-architecture/tests/test_expert_growth_closure.py -q -s -p no:cacheprovider --disable-warnings
96 -> 384: 1152 expert matrices mapped; unchanged buffers copied exactly; 1152 expert + 1 router states reset. Production carry NOT verified.
4 passed in 5.90s
```

The tests also reject incorrect, missing and duplicate mappings.

```text
python -B teams/05-architecture/lab5/readiness_r2/expert_closure.py --out teams/05-architecture/lab5/readiness_r2/expert_96_384_cpu.json
```

No data, checkpoints, credentials or machine details are uploaded.
