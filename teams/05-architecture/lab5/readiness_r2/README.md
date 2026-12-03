# T05 R2: Growth loss change and recovery

## Current acceptance gate (TSAI clarification)

Record the step-zero loss change, then require the grown model to recover to its immediate pre-transition evaluation loss within 200 updates. Exact parity is not the gate for perturbed upcycling or copied depth growth. At epsilon zero, the full shared clone must preserve loss to an absolute 1e-6. The historical parity probes below remain diagnostics, not the current production acceptance rule.

Production upcycling uses half-width dense partitions as routed experts, 1% seeded perturbation, a full cloned shared expert and a fresh router. The adapter reuses the existing audited full-shared converter and strict loader, removes its expert-count down-projection scaling, then scales routed W_down by the configurable epsilon. It leaves the shared clone intact. No training default or existing converter is changed. The measured tiny configuration has two routed experts, one shared expert and top-1; production shape remains at the production scale TSAI sets.

```powershell
python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --recovery --epsilon 0 0.1 --recovery-steps 200 --device cpu --out recovery.json --sample-zip "$env:R2_SAMPLE_ZIP" --tokenizer "$env:R2_TOKENIZER" --byte-table "$env:R2_BYTE_TABLE"
```

The recovery check uses zero slack: evaluation mean NLL must be no greater than the immediate parent loss. It evaluates the same separate frozen validation batches after every update, stops at the first recovery and reports an unrecovered complete trace as FAIL. It rejects nonfinite losses and unordered steps. Recovery at update 200 passes; first recovery at update 201 fails. A truncated trace is incomplete, not a pass.

The rehearsal cycles two frozen training batches and uses two separate validation batches. It is a mechanics check of the gate and conversion, not quality training or a production readiness guarantee. After a successful upcycle recovery gate, a separate copied-depth 2-to-3 transition uses its own parent baseline. A failed upcycle blocks that downstream depth transition. Epsilon zero is a conversion sanity check, not the proposed training setting.

The old 0.014/0.008 sparse losses below did not use this complete production recipe and must not be presented as evidence for its epsilon=0.1 behavior.

## Current recovery results

The updated regression suite passes **69 tests and 31 subtests**. The recovery runner correctly returns a nonzero exit status when a transition fails. A passing unit suite is not a claim that every trained recovery passed.

CPU synthetic rehearsal: epsilon-zero upcycling passes both seeds; copied depth recovers at step 1 for seed 1234 but fails by 200 for seed 1235. Epsilon 0.1 starts below the parent for seed 1234, but fails recovery for seed 1235. Published-sample CPU recovery was stopped before completion and is not claimed; the completed sample recovery evidence below is GPU FP32.

GPU published-sample rehearsal:

| Seed | Epsilon | Transition | Step-zero loss change | Recovery |
| --- | --- | --- | --- | --- |
| 1234 | 0.0 | production_partitioned_upcycle | 0 | step 0 |
| 1234 | 0.0 | copied_depth_2_to_3 | -0.0003933906555 | step 0 |
| 1234 | 0.1 | production_partitioned_upcycle | 0.0005359649658 | FAIL by step 200 |
| 1235 | 0.0 | production_partitioned_upcycle | 0 | step 0 |
| 1235 | 0.0 | copied_depth_2_to_3 | 0.02543735504 | FAIL by step 200 |
| 1235 | 0.1 | production_partitioned_upcycle | 0.002826690674 | FAIL by step 200 |

Depth after an epsilon-0.1 upcycle failure is blocked, not counted as a passing depth result. Both epsilon-zero sample conversions have exactly zero loss change. The epsilon-0.1 initial changes are small, but both sample seeds fail the recovery gate at this miniature configuration and fixed mechanics optimizer. We retain these negative results without loosening the threshold or choosing an LR retrospectively. Production-config recovery is not demonstrated.

The full traces, immediate parent baseline, exact configs and final losses are in `recovery_cpu` and `recovery_gpu` inside [combined evidence](cpu_report.json). Exact commands and outputs are in [combined output](cpu_output.txt). The old diagnostic records remain separately labelled.

## Historical step-zero diagnostic proof


This adds the missing loss-parity proof to the merged G5 growth implementation. It does not change growth, routing, optimizer or training defaults. Production shape and sequence length remain inputs to be set by TSAI.

## Historical diagnostic tolerance (not the recovery gate)

Before the recovery clarification, the diagnostic CPU FP32 check used `atol=1e-6`, `rtol=1e-6`:

`abs(grown_loss - parent_loss) <= atol + rtol * abs(parent_loss)`

This allows small floating-point reduction differences in algebraically equivalent conversions. It is not a loss-recovery allowance. Both tolerances are configurable. These historical diagnostic values do not define the current recovery threshold. Non-preserving conversions are reported as failures at this same tolerance, not rescued with a looser value.

## What is tested

The comparator receives frozen batches and the existing `scored_ntp_loss` summed next-token NLL scorer. It compares token-weighted mean NLL and every batch separately, so opposite discrepancies cannot cancel. Both models run in eval mode, with no child updates. Ignored targets and document masks are exercised. Model state, module modes and Torch RNG are preserved.

The runner uses actual `LanguageModel`, strict conversion loaders and hybrid optimizer. Parent checkpoints receive two mechanics updates. The native path uses `growth_native.convert_native_stage`, the implementation called by `prepare_growth_stage.py`, and restores the converted checkpoint before measuring. The template starts at step zero. These are tiny CPU mechanics checks, not quality training or production-scale acceptance.

| Transformation | Expected behavior at step zero |
| --- | --- |
| Dense FFN partition with all experts active and matching output scaling | Function-preserving reference, up to rounding. This is not sparse compute and does not prove a production sparse transition. |
| Exact uniform expert clones, top-1, zero perturbation | Preserves the selected parent expert if its winning parent is unchanged. Cross-parent ties and numerical ranking changes prevent a universal guarantee. |
| Partitioned sparse upcycling | Generally changes the function because only a subset contributes. |
| Full or selected shared expert plus routed output | Additive computation changes the whole model even when shared weights are inherited. |
| Perturbed expert clones | Intentionally changes weights/routing; exact parity is not promised. |
| Fixed top-2 expert duplication | Sibling selection can displace another parent family; not generally preserving. |
| Terminal or interior depth mapping | Copying another residual block changes the composed function; terminal preservation alone is not loss parity. |

A strict successful checkpoint load is necessary but does not establish loss parity. The diagnostic failures keep these boundaries visible. This PR does not implement a new preserving sparse/depth operator or claim the full production growth chain is cleared.

## Reproduce on CPU

Run from the repository root, with dependencies already installed:

```powershell
python -B -m pytest teams/05-architecture/tests/test_growth_step0_loss.py -q -p no:cacheprovider --disable-warnings
python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --out r2-report.json --atol 1e-6 --rtol 1e-6 --device cpu --autocast none --seeds 1234 1235 --heads dense kas_v2
```

The default fixtures use vocab 31, width 16, two layers, four attention heads, two KV heads, FFN width 32 and length 8. Unit tests also exercise width/length inputs 8/4 and 24/10. The real public KAS codec is used with synthetic unit-test counts, without mocking the head. Weights are FP32; the fixed KAS codec retains its normal dtype. Exact source/grown configs, seeds, dtype, tolerance, parent/grown losses, differences and source hashes are recorded in JSON.

## Published sample rehearsal

Optional, using the supplied ZIP locally without downloading or redistributing it:

```powershell
python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --out r2-sample-report.json --atol 1e-6 --rtol 1e-6 --device cpu --autocast none --seeds 1234 1235 --heads dense kas_v2 --sample-zip "$env:R2_SAMPLE_ZIP" --tokenizer "$env:R2_TOKENIZER" --byte-table "$env:R2_BYTE_TABLE"
```

Set these variables to your local published sample, p1536 tokenizer and matching byte-table files. The ZIP hash and all 240 shard-file hashes are verified. README and code attribution remain with the temporary extraction. The normal G6 mixture loader and G5 adapter provide two separate train and validation batches. This rehearsal uses English-only sampling, length 8, one row and 16 scored validation targets per seed. It is not the production mixture. Only hashes and measurements are retained here, not data or checkpoints.

## Status

CPU results and commands are recorded alongside this note. Positive checks establish only their measured configurations. Sparse/depth mismatches are explicit diagnostic failures. Production shape, the final tolerance and any required accelerator precision check remain unconfirmed. The local FP32 GPU rehearsal is complete for the same tiny configurations; production-shape and BF16 checks remain unperformed. The runner supports `--device cuda` and optional `--autocast bf16`. Do not reuse FP32 CPU tolerances as approved BF16 values.

## Recorded CPU results

Related regression suite: **66 passed, 31 subtests passed**, with one existing warning. Across 52 parity probes, all 14 expected-preserving probes passed; maximum absolute mean-NLL difference was `2.54313151e-7`. All 38 diagnostic non-preserving probes failed the same provisional tolerance. See [test output](cpu_tests.txt), [runner output](cpu_output.txt) and [full measurements](cpu_report.json).

Published sample, actual native conversion entry point:

| Seed | Conversion | Parent NLL | Grown NLL | Absolute difference | Relative difference | Parity |
| --- | --- | --- | --- | --- | --- | --- |
| 1234 | native_upcycle | 11.0230617523 | 11.0370116234 | 0.01394987106 | 0.001265516911 | FAIL |
| 1234 | native_experts | 11.1114783287 | 11.1114783287 | 0 | 0 | PASS |
| 1235 | native_upcycle | 10.9980354309 | 10.9895811081 | 0.008454322815 | 0.0007687120912 | FAIL |
| 1235 | native_experts | 11.0376868248 | 11.0376868248 | 0 | 0 | PASS |

The sample dense/sparse/grown parameter counts are 8,590,993 / 8,591,025 / 8,594,161. Most parameters belong to the vocabulary head; this is an operator rehearsal, not a production growth-factor benchmark. The sparse parent is trained for two further mechanics updates before expert expansion; each comparison uses its own immediate parent, not the original dense loss.

**Historical interpretation superseded:** these parity mismatches are expected for function-changing operators. Current acceptance is the recovery gate above. Production-shape execution remains unproven.


## Local GPU FP32 proof

The same runner completed on CUDA with FP32 weights, no autocast and TF32 disabled, using both seeds and the published sample. All 14 expected-preserving probes pass; maximum absolute mean-NLL difference is 1.2715657549122739e-07. All 38 diagnostic non-preserving probes remain outside tolerance. See the `gpu_rehearsal` section in [combined measurements](cpu_report.json) and the GPU section in [combined command/output](cpu_output.txt). The runner prints a hard-coded "CPU mechanics proof PASS" completion label; the JSON device is cuda and this log is the GPU run.

This closes the missing GPU rehearsal for these tiny FP32 configurations. It does not establish production-shape or BF16 parity. No AWS operation or historical Dry Run 2 checkpoint is needed for this frozen-input comparison.


| Seed | GPU conversion | Parent NLL | Grown NLL | Absolute difference | Parity |
| --- | --- | --- | --- | --- | --- |
| 1234 | native_upcycle | 11.0234069824 | 11.0377087593 | 0.01430177689 | FAIL |
| 1234 | native_experts | 11.0539531708 | 11.0539531708 | 0 | PASS |
| 1235 | native_upcycle | 10.9749011993 | 10.9642038345 | 0.01069736481 | FAIL |
| 1235 | native_experts | 11.0772705078 | 11.0772705078 | 0 | PASS |

CPU and GPU parents are trained independently on their respective devices. Compare each grown loss to its own immediate parent; cross-device parent losses are not a parity assertion. The archived `needs_gpu_run: true` inside the original CPU record describes that CPU-only run; the separate `gpu_rehearsal` record has device cuda and `needs_gpu_run: false`.


## Recovery diagnosis and one matched follow-up

![Recovery diagnostic curves](recovery_diagnostics.svg)

The original GPU epsilon-0.1 traces end at validation NLL 24.02 and 19.58, compared with parent baselines 11.02 and 10.97. They diverge rather than slowly approach recovery. Original training losses and gradient norms were not recorded, so those historical training curves cannot be reconstructed.

Audit: the original rehearsal built a fresh optimizer and took constant peak-LR steps. Although the config said WSD, its fractions were zero and the mechanics loop did not call the main schedule helpers. The parent had only two updates, and two training batches were repeated. That was a mechanics rehearsal, not the main stage recipe. Fresh state also discards parent momentum; this follow-up controls that policy but does not prove production optimizer-state migration.

One follow-up was frozen before training, with no LR or seed search:

- Same two seeds, epsilon 0.1, model shape, FP32 precision and exact validation batch hashes.
- 128 unique frozen training batches rather than two; 256 parent updates (two passes), then 200 updates for each paired continuation.
- Same peak Muon LR 0.006 and AdamW LR 0.001. WSD comes from `configs/arms/dryrun2.yaml`: 5% warmup, 10% decay, final scale zero. Calls the main `lr_scale` and `set_lr_scale` at every update, restarting WSD at the new stage.
- Unchanged dense control and upcycled model start from the same parent, use the same training order and stochastic seed, and both receive fresh optimizer state. No production momentum migration is claimed.
- Full 200-step curves are retained even after first recovery, with training loss, preclip gradient norm, effective LR scale and validation loss recorded. The strict recovery threshold is unchanged.

This changes parent exposure, data variety and scheduling together. It tests the combined setup, not which individual factor caused the earlier failures. A longer-trained parent is not automatically a better parent; its validation trajectory is shown in the figure.

| Seed | Arm | Parent NLL | Step-zero NLL | First recovery | Final NLL at 200 |
| --- | --- | --- | --- | --- | --- |
| 1234 | dense_control | 11.71343899 | 11.71343899 | 0 | 16.61805010 |
| 1234 | epsilon_0.1 | 11.71343899 | 11.73472023 | 2 | 15.01543236 |
| 1235 | dense_control | 10.85986233 | 10.85986233 | 0 | 9.98754978 |
| 1235 | epsilon_0.1 | 10.85986233 | 10.86390018 | 2 | 9.95712090 |

Both grown runs recover at update 2 and pass the stated recovery gate for these inputs. The dense control starts at its own baseline, so its step-zero pass is expected and is not a recovery achievement. Seed 1234 later worsens in both arms while training loss falls, consistent with overfitting or continuation instability on this tiny setup; this does not establish the exact cause. Seed 1235 ends below baseline in both arms. Recovery once does not establish sustained quality or production stability.

The original failed traces remain intact. The matched follow-up is in `matched_followup` inside [combined evidence](cpu_report.json); its predeclared plan is embedded there. Exact command/output is in [combined output](cpu_output.txt). The validation set still has only 16 targets, so no quality ranking or production-scale conclusion is supported. Depth-growth production recovery remains unproven.

Reproduce the one matched run:

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --followup --device cuda --out matched_followup.json --sample-zip "$R2_SAMPLE_ZIP" --tokenizer "$R2_TOKENIZER" --byte-table "$R2_BYTE_TABLE"
```

Rebuild the figure (optional matplotlib dependency):

```text
python -B teams/05-architecture/lab5/readiness_r2/check_step0.py --plot-evidence teams/05-architecture/lab5/readiness_r2/cpu_report.json --out teams/05-architecture/lab5/readiness_r2/recovery_diagnostics.svg
```
