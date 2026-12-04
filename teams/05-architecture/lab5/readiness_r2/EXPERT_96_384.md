# Expert growth closure: 96 to 384

**Draft, IN PROGRESS.** Due Sun 6 Dec 2026, 12:00 IST. Builds on merged #1299. This PR prepares the closure gate; it does not claim optimizer carry or proxy recovery is complete.

## Existing behavior proved on CPU

The test uses the real lab model, `growth_experts` strict conversion and `migrate_optimizer_state`. Actual expert counts are 96 and 384; tiny placeholders are one layer, width 8, expert width 4, shared count 1, top-2, vocabulary 31, sequence length 4, FP32, seed 1234. These are not approved proxy dimensions.

Every source optimizer buffer is populated through one real optimizer step using explicit synthetic gradients. This is a state-audit fixture, NOT a trained parent checkpoint. Zero perturbation is a mapping sanity check, not an approved production expansion policy.

- Existing map is child modulo 96, four children per parent. All 1,152 routed gate/up/down matrices are covered exactly once.
- Unchanged-role Muon buffers and AdamW state copy exactly, without tensor aliasing or source mutation.
- All 1,152 expanded expert matrix states and one router state reset. **Production optimizer carry is NOT verified.** Passing tests assert this known gap rather than treating resets as carry.
- A diagnostic step-zero loss is measured, but no recovery or production parity claim follows. Fixed top-2 cloning can alter family selection.

## Decisions requested

1. KE2 proxy configuration/checkpoint, data/evaluation pin and recovery tolerance.
2. First return within 200 updates versus remaining within tolerance at update 200.
3. Production 96-to-384 expert/router mapping, perturbation and top-k.
4. Optimizer policy for copied parents/new child experts/router rows: which buffers and counters are copied, scaled or reset.

No policy is silently selected. Existing training/conversion behavior is unchanged. The audit functions take model, optimizer and conversion receipt interfaces; the review repository had no growth interface when #1299 was prepared. Production interface alignment will be checked before carry implementation.

## Remaining delivery

- Apply the confirmed expansion and optimizer-state mapping, with exact tensor/counter assertions and strict loading.
- Use a trained proxy source with populated optimizer state and pinned inputs.
- Record parent/grown step-zero loss, absolute/relative changes, seed, dtype and configuration.
- Continue through 200 updates, retaining both first-return and final-loss measurements until the recovery criterion is confirmed.
- Run the required CPU/GPU checks and publish exact commands/output. **Needs GPU run** for the proxy recovery; the current proof is CPU preflight only.

The existing #1299 comparator/recovery checker will be reused. Plans do not select production model scale; implementation runs at the production scale TSAI sets.

## CPU command and output

```text
python -B -m pytest teams/05-architecture/tests/test_expert_growth_closure.py -q -s -p no:cacheprovider --disable-warnings
96 -> 384: 1152 expert matrices mapped; unchanged buffers copied exactly; 1152 expert + 1 router states reset. Production carry NOT verified.
4 passed in 6.36s
```

Reproduce the detailed state/loss preflight without downloading data:

```text
python -B teams/05-architecture/lab5/readiness_r2/expert_closure.py --out expert-preflight.json
```

The state priming and placeholder shape must not be described as trained proxy evidence. No external data, credentials or machine details are included.
