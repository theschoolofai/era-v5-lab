# T05 R2: Growth step-zero loss parity

This adds the missing loss-parity proof to the merged G5 growth implementation. It does not change growth, routing, optimizer or training defaults. Production shape and sequence length remain inputs to be set by TSAI.

## Acceptance and numerical tolerance

TSAI requested the same loss at step zero within tolerance, but has not specified the acceptance value. The provisional CPU FP32 check uses `atol=1e-6`, `rtol=1e-6`:

`abs(grown_loss - parent_loss) <= atol + rtol * abs(parent_loss)`

This allows small floating-point reduction differences in algebraically equivalent conversions. It is not a loss-recovery allowance. Both tolerances are configurable. TSAI must confirm the acceptance values before production sign-off. Non-preserving conversions are reported as failures at this same tolerance, not rescued with a looser value.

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

**R2 remains IN PROGRESS for production acceptance:** the test and CPU evidence are prepared, but existing sparse upcycling and depth growth do not meet loss parity. TSAI must confirm the intended growth transformation, production configuration and acceptance tolerance. These results must not be labelled a passing production growth chain. Draft PR #1299 records the unresolved acceptance boundary.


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
