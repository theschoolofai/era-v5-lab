# Fused layer-attention mix prototype

This experiment evaluates a stack-free Triton implementation of the single-head, full-width RMS `lattn_mix` path. The pinned reference stacks earlier deltas as `[B,T,K,D]`; the candidate reads deltas directly through a device pointer table and fuses normalization, score, softmax and weighted-mix work. It runs through the sequence-chunking adapter and does not change the surrounding residual or training model.

## Review fixes and current validation

- The CPU oracle now preserves fp64 throughout. Its manual backward is checked against autograd, and `torch.autograd.gradcheck` exercises the reference formula. A separate test compares the oracle directly with the pinned public `lattn_mix` implementation.
- The s8192 parity case uses chunk size 128 and checkpointing. The reference BF16 and FP32 outputs/gradients, and then the fused outputs/gradients, are moved to CPU between arms so only one result set stays on the GPU. An initial checkpoint-off attempt and a checkpoint-on attempt at chunk size 512 hit the 90% cap.
- N is passed as a runtime kernel argument. T, K and D remain compile-time specializations. Compilation is excluded from timed samples; the benchmark warms every measured specialization first.
- The prototype supports a single width block only, with `D <= 4096`. It rejects tensors whose maximum element offsets exceed signed int32.
- `--profile-kernels` adds CUDA-event timing for the four Triton launches plus pointer-table setup/copy in each direction. The pointer-table operation is reported separately from Triton kernels; each stage includes its call count, total event time and mean time per call. The notebook profiles one representative block at each R1 shape.
- The optional fused+recompute arm is retained as a negative control. In the prior run it added 17–21% time and saved no additional memory; it is not recommended by these measurements.

CPU validation command:

```bash
cd teams/04-ke2
PYTHONPATH=src python -B -m pytest -q -p no:cacheprovider tests/test_fused_lattn_oracle.py
```

Result: `3 passed in 1.44s` (PyTorch 2.14.0).

## Prior CUDA results (superseded pending rerun)

The table below records the earlier CUDA run against the preceding source revision. It is retained as historical evidence and does not validate the review changes above. Run the updated notebook before using these as current measurements. The current committed JSON is marked historical and records that rerun requirement.

| Shape | Arm | Sum of block medians (ms) | Peak allocated (MiB) | Coverage |
|---|---|---:|---:|---|
| s4096 | Reference | 2614.31 | 8432.63 | 23/23 blocks |
| s4096 | Chunked reference | 2656.49 | 5917.10 | 23/23 blocks |
| s4096 | Fused chunked | 787.50 | 2496.18 | 23/23 blocks |
| s4096 | Fused chunked + recompute | 955.87 | 2496.18 | 23/23 blocks |
| s8192 | Reference | 2201.84 partial | 11088.72 | OOM at block 15; 14/23 |
| s8192 | Chunked reference | 5311.49 | 11474.11 | 23/23 blocks |
| s8192 | Fused chunked | 1569.61 | 4992.18 | 23/23 blocks |
| s8192 | Fused chunked + recompute | 1902.68 | 4992.18 | 23/23 blocks |
| w2048_s2048_r4 | Reference | 1220.50 | 5616.75 | 15/15 blocks |
| w2048_s2048_r4 | Chunked reference | 1263.40 | 4233.28 | 15/15 blocks |
| w2048_s2048_r4 | Fused chunked | 387.51 | 1736.48 | 15/15 blocks |
| w2048_s2048_r4 | Fused chunked + recompute | 453.20 | 1736.48 | 15/15 blocks |

In that prior run, fused chunking was 3.26–3.38× faster than the chunked reference and used 56.5–59.0% less peak allocated memory across complete runs. At s8192 the unchunked reference OOMed, so its partial time is not a complete comparison. Fused+recompute was 17–21% slower and had no additional peak-memory reduction.

## Scope and reproduction

This is a synthetic-input CUDA implementation and performance-parity prototype, not a quality measurement. The prior run used BF16, seed 0, chunk size 512, 40 warm-ups, 20 measured steps, and a 90% allocator cap. The updated notebook reports reference BF16-vs-FP32 numerical error next to fused-vs-reference parity and records a per-stage launch profile. No model-quality or held-out loss result is claimed.

Pinned public reference commit: `e07341f6b6f5ddbf78a3dc6f54acd38071e9ebc5`. The benchmark reads its `lattn_mix` directly. The experiment remains scoped to one head and full-width normalization; it is not yet validated on a compatible trained checkpoint. The lab's 49M `layerattn` arm uses another module and is not a substitute.

Open `teams/04-ke2/jobs/fused_lattn_cuda.ipynb` in a CUDA notebook runtime and run every cell from the top. It stops on a failed CPU derivation, CUDA parity or repeatability gate. Download the new `/kaggle/working/lattn-fused-cuda-summary.json` after the run. The summary omits device model and memory size.

Source hashes for the prior CUDA run (the implementation and benchmark hashes will change after the updated notebook is rerun):

| File | SHA-256 |
|---|---|
| `src/timing/fused_lattn_triton.py` | `8be5aea3b81d711c6bc3dbebb6b9c34048b609303a50ef1810177d109ed3ec2b` |
| `src/timing/bench_fused_lattn.py` | `132cf7368fa3f6fd6ef976972d26122e983bb50b49ac28225507122ab215342f` |
| `src/timing/fused_lattn_oracle.py` | `dff787b234140bc54cfce6d38dd864199b1675dd450a8b3e820718100f927138` |

The exact source hashes for the new run are emitted by the notebook into its JSON summary.
