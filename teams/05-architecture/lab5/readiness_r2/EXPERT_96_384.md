# Expert growth closure: 96 to 384

**Draft, IN PROGRESS.** Due Sun 6 Dec 2026, 12:00 IST. KE2 owns production expansion with optimizer carry (tracker C16), expected Sat 5 Dec early morning. TSAI will post the merged function. This PR owns the gate; it does not duplicate or claim that production implementation.

## Confirmed contract from TSAI

After 96-to-384 expansion, each new expert and router row copies its parent weights and parent optimizer momentum. Every expert's Muon state stays per expert and is never reset. The gate checks step-zero loss change, nonempty carried state for every expert, and recovery to pre-growth loss within 200 updates at proxy size. Use #1299's checker.

This expert-count transition differs from the separate dense-to-MoE upcycling recipe in #1299. Its 1% perturbation, epsilon-0.1 routed W_down and fresh router are NOT silently reapplied here. No further carry-policy question is open; C16 supplies the actual function and parent mapping. KE2's proxy config/checkpoint, evaluation pin and tolerance remain to be supplied. Both first recovery and the update-200 endpoint are retained.

## Gate interfaces

- `verify_expert_carry`: read-only checks for parent weight/router/momentum copies, populated per-expert Muon state, and independent grown expert/router storage. The producer supplies each layer's parent map. Normalized expert records are keyed by `(layer, expert_id, gate/up/down)` and contain actual weight/state tensor views; router records contain the weight matrix and state. Expose real Muon momentum as `buf`, without cloning the audit views. Disjoint slices of contiguous or strided batched buffers pass; overlapping/broadcast buffers fail.
- `lab_carry_records` / `verify_lab_carry`: adapter for the existing lab model/optimizer. A thin adapter can expose C16's real batched buffers to the same interface when its function is posted. No production function name/signature is invented.
- `run_proxy_gate`: receives an already grown model and its carried optimizer. It verifies carry BEFORE any loss/training, measures step zero, invokes the supplied training step for all 200 updates and reuses #1299's scorer/checker. It never constructs or resets the optimizer. It verifies that the frozen parent is unchanged and all expert momentum is still present/independent after training. A production adapter may supply `state_presence_check`.
- `evaluate_recovery_trace`: reports first observed return and loss at 200 separately. Unknown tolerance/criterion or missing updates yield `gate_pass: null`. Once confirmed, supply `atol`, `rtol` and `first_return` or `at_200`. Keep all updates 0..200 for this closure record. This trace decision does not itself establish production identity or carry.

For in-place expansion, freeze the parent model/state snapshot before invoking C16. Keep training/evaluation data pinned and attach proxy config, dtype, seed, hashes and commands to the gate result. The gate accepts callbacks so it uses the production training/scoring path rather than a new optimizer implementation.

## CPU proof and its limits

The tests use actual 96 and 384 expert counts at placeholder one layer, width 8, expert width 4, one shared expert, top-2, vocab 31, length 4, FP32, seed 1234, PyTorch 2.14.1+cpu. These are NOT the approved proxy dimensions.

Source buffers are primed through one real optimizer step with synthetic gradients. A test-only copy-parent implementation in the TEST FILE supplies expected carried state to exercise the gate. It is not the production expansion. Tests verify 384 experts, 1,152 copied independent Muon states and 384 copied router rows, and reject missing/wrong momentum, wrong weights, wrong router state and sibling aliases. A genuine 200-update CPU loop keeps the SAME carried optimizer and all 384 experts' state. That loop reuses synthetic fixture batches for training/evaluation: it is software contract proof, NOT trained-proxy recovery evidence. No recovery threshold is asserted as production-approved.

The old lab migration is also tested as a NEGATIVE control: it resets 1,152 expanded expert states and one router state, and the confirmed gate refuses it before any scoring/training. Unchanged legacy-role state copies exactly in 12 parameters. Its diagnostic losses remain in [legacy CPU preflight](expert_96_384_cpu.json): parent 3.534312384469, grown 3.543299538749, change +0.008987154279, relative 0.002542829638, 14 synthetic targets. These measurements do not satisfy trained-proxy acceptance.

## Exact command/output

```text
python -B -m pytest teams/05-architecture/tests/test_expert_growth_closure.py teams/05-architecture/tests/test_growth_step0_loss.py -q -s -p no:cacheprovider --disable-warnings
96 -> 384: 1152 expert matrices mapped; unchanged buffers copied exactly; 1152 expert + 1 router states reset. Production carry NOT verified.
Reference-fixture contract PASS: 384 experts, 1152 independent Muon states, 384 copied router rows. C16 production function not exercised.
CPU reference fixture: 200 real updates, same carried optimizer, 384 experts retain state; NOT trained-proxy/production recovery evidence.
36 passed in 41.39s
```

Eighteen closure checks and eighteen inherited R2 checks pass. Test-only state transforms/trace values are not production policy recommendations.

Reproduce the legacy diagnostic fixture:

```text
python -B teams/05-architecture/lab5/readiness_r2/expert_closure.py --out teams/05-architecture/lab5/readiness_r2/expert_96_384_cpu.json
```

Evaluate a future proxy trace JSON with `parent_loss` and `observations` (step/loss pairs or objects):

```text
python -B teams/05-architecture/lab5/readiness_r2/expert_closure.py --trace proxy-trace.json --out recovery-evaluation.json
```

Default acceptance remains pending. Add `--recovery-atol`, `--recovery-rtol` and `--criterion` only with confirmed values.

## Remaining delivery

1. Bind the gate to KE2's merged C16 function and actual optimizer buffers; do not call the legacy reset path.
2. Load the KE2 proxy/checkpoint and pinned data/evaluation configuration and tolerance.
3. Run the actual trained-proxy 96-to-384 gate, record loss change and the full 200-update trace, and publish commands/logs. **Needs GPU run** for that proxy.

Existing training/conversion behavior is unchanged. Plans do not set production scale; runs use the production scale TSAI sets. No data, checkpoints, credentials or machine details are uploaded.
