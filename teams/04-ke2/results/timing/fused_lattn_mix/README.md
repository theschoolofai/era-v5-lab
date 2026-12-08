# Fused layer-attention mix prototype

This experiment evaluates a stack-free Triton implementation of the single-head, full-width RMS `lattn_mix` path. The pinned reference stacks earlier deltas as `[B,T,K,D]`; the candidate reads deltas directly through a device pointer table and fuses normalization, score, softmax and weighted mixing. It runs through the sequence-chunking adapter and does not change the surrounding residual or training model.

## Validation

- The CPU oracle keeps computations in fp64. Its manually derived backward is checked against autograd, `torch.autograd.gradcheck` checks the reference formula, and a separate test compares with pinned `lattn_mix`.
- The recorded CUDA run passed fused-BF16 versus reference-BF16 output and gradient parity in all five cases; each repeated fused result was bit-equal. It also recorded the reference's BF16-vs-FP32 errors. The direct fused-BF16-vs-FP32 comparison was added to the benchmark after that run and still needs a CUDA rerun; no result for that comparison is claimed here.
- The recorded fused-vs-reference maximum absolute error was 0.03125. Zero failures under `rtol=0.02, atol=0.02` is consistent with that maximum: `torch.isclose` allows `atol + rtol * abs(reference)`, so the permitted error grows with the reference magnitude.
- Parity compares the output and every input gradient: `grad_x`, `grad_y`, and `grad_delta_i` for each earlier-layer delta. These checks run in the parity jobs; the timing runs measure speed and memory.
- In the recorded #1684 run, s8192 parity used the chunked reference with chunk size 128 and checkpointing because the native reference OOMed. The timing runs use chunk size 512, so that run did not validate parity at the timed s8192 chunk size. The updated notebook now runs s8192 parity at both 128 and 512; the 512 result remains pending a CUDA rerun. The earlier #1655 run at 512 is separate evidence, not a parity result for this run. Outputs and gradients are moved to CPU between evaluations to stay under the allocator cap. The other parity cases use the native reference.
- The pinned reference's own BF16-vs-FP32 maximum absolute errors were 0.02763 at s4096, 0.03426 at s8192, and 0.03517 at w2048_s2048_r4.
- CUDA timings use synthetic BF16 inputs, 40 warm-ups and 20 measured steps, with a 90% allocator cap. Compilation is excluded. The native s8192 reference OOMed at block 15; the chunked and fused arms completed.

## Timing and memory

Times are sums of per-block medians for the full sequence of blocks. Peak values are peak allocated memory. Speed and memory comparisons use the chunked reference as baseline.

| Shape | Arm | Time (ms) | Speed vs chunked | Peak allocated (MiB) | Peak vs chunked | Coverage |
|---|---|---:|---:|---:|---:|---|
| s4096 | Native reference | 2602.80 | 1.02x | 8432.63 | 42.5% more | 23/23 |
| s4096 | Chunked reference | 2643.37 | 1.00x | 5917.10 | baseline | 23/23 |
| s4096 | Fused chunked | 791.63 | 3.34x | 2496.18 | 57.8% less | 23/23 |
| s4096 | Fused chunked + recompute | 964.01 | 2.74x | 2496.18 | 57.8% less | 23/23 |
| s8192 | Native reference | 2185.69 partial | - | 11088.72 at OOM | - | OOM at block 15; 14/23 |
| s8192 | Chunked reference | 5280.70 | 1.00x | 11474.11 | baseline | 23/23 |
| s8192 | Fused chunked | 1577.82 | 3.35x | 4992.18 | 56.5% less | 23/23 |
| s8192 | Fused chunked + recompute | 1931.04 | 2.74x | 4992.18 | 56.5% less | 23/23 |
| w2048_s2048_r4 | Native reference | 1215.39 | 1.03x | 5616.75 | 32.7% more | 15/15 |
| w2048_s2048_r4 | Chunked reference | 1251.17 | 1.00x | 4233.28 | baseline | 15/15 |
| w2048_s2048_r4 | Fused chunked | 387.08 | 3.23x | 1736.48 | 59.0% less | 15/15 |
| w2048_s2048_r4 | Fused chunked + recompute | 450.96 | 2.77x | 1736.48 | 59.0% less | 15/15 |

The recompute arm was 16.5% to 22.4% slower than fused chunking and did not reduce peak allocation further. It is retained as a negative control, not recommended by these measurements.

## Per-chunk launch profile

CUDA-event mean time per invocation in milliseconds, profiled at the deepest block for each shape. Each kernel stage runs once per chunk; the call count is shown. Pointer-table setup/copy is reported separately from the four Triton kernels in each direction.

| Shape | Calls | Fwd pointer | Fwd inv_rms | Fwd scores | Fwd softmax | Fwd mix | Bwd pointer | Bwd grad_p | Bwd grad_scores | Bwd grad_delta | Bwd grad_x |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s4096 | 8 | 0.0414 | 0.0660 | 0.7513 | 0.0064 | 0.4943 | 0.0446 | 0.7770 | 0.0057 | 1.5332 | 0.4175 |
| s8192 | 16 | 0.0428 | 0.0700 | 0.7553 | 0.0067 | 0.4931 | 0.0460 | 0.7769 | 0.0068 | 1.5295 | 0.4237 |
| w2048_s2048_r4 | 4 | 0.0479 | 0.0815 | 0.9536 | 0.0112 | 0.6254 | 0.0453 | 0.9467 | 0.0101 | 1.9405 | 0.5691 |

## Scope and reproduction

This is a synthetic-input CUDA prototype of one layer-attention mix, not a model-quality measurement or the fused KAS v2 output head. No held-out loss result is claimed. The run used PyTorch 2.11.0+cu130, generic CUDA GPU hardware, pinned public lab commit `e07341f6b6f5ddbf78a3dc6f54acd38071e9ebc5`, and chunk size 512 for timing arms. The benchmark reads the pinned module's `lattn.RN_EPS[0]` and passes its effective FP32 epsilon into the Triton function; `None` resolves to `torch.finfo(torch.float32).eps`, matching the pinned reference's FP32 RMSNorm default. The epsilon used is recorded in each new parity and timing result.

The CUDA run checks repeatability twice within one process. It does not establish cross-process determinism, cover a sequence shorter than a Triton tile, or provide a proof mapping the experimental backward kernel to the production KAS v2 head. Those production-kernel checks are outside this prototype's scope. The per-case JSON reports output and all input-gradient comparisons plus per-kernel event times. Local log paths and device-capacity details are omitted from the shareable JSON.

Open `teams/04-ke2/jobs/fused_lattn_cuda.ipynb` in a CUDA notebook runtime and run all cells from the top. The notebook installs its embedded benchmark helper into the pinned checkout before collecting the oracle tests. The sanitized output is `teams/04-ke2/results/timing/fused_lattn_mix/cuda_summary.json`.

The CUDA run's source hashes identify the exact files used for that run, including the then-current test file (`8b0d9692…`). Afterward, the CPU oracle suite was expanded with D=37 and K=1 cases and passed locally: `8 passed in 1.58s` with PyTorch 2.14.0; that updated test file has hash `835e4245…`, recorded separately under `post_cuda_cpu_test_update` in `cuda_summary.json`. The notebook embeds the updated test source for a fresh run; it is not an exact snapshot of the earlier CUDA run's test file. The benchmark changes adding direct fused-vs-FP32 reporting, s8192 parity at chunk size 512, and explicit epsilon propagation all require a CUDA rerun before those results can be reported.
