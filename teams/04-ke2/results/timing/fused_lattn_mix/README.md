# Fused layer-attention mix prototype

This experiment evaluates a stack-free Triton implementation of the
single-head, full-width RMS `lattn_mix` path. The reference stacks earlier
deltas as `[B,T,K,D]`; the candidate reads them directly through a device-side
pointer table and fuses normalization, scoring, softmax, and weighted mixing.
It is called through the existing sequence-chunking adapter. It does not alter
the surrounding layer-attention residual or the training model.

## Validation

- CPU oracle: manual backward equations compared with PyTorch autograd in
  fp32 and bf16 (`tests/test_fused_lattn_oracle.py`). This checks the gradient
  derivation, not the Triton kernel.
- CUDA: the notebook runs output and every-input-gradient parity against the
  pinned reference, then repeats the fused calls to check bit-repeatability.
  All six parity cases passed with zero elements outside `rtol=0.02,
  atol=0.02`.
- CUDA timing: each arm ran in a fresh process with a 90% allocator cap,
  40 warm-ups, and 20 measured forward/backward calls per block. Results are
  sums of per-block medians and peak allocated memory is the maximum across
  timed blocks. Inputs are synthetic bf16 tensors; this is not a full model
  training-step measurement.

## Results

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

Against the chunked reference, the fused path was 3.26–3.38× faster and used
56.5–59.0% less peak allocated memory across all three complete runs. At
s8192, the unchunked reference OOMed, so its partial time is not a complete
comparison. Recompute added 16.9–21.4% time without lowering peak allocation
in these runs.

## Scope and limitation

This is a CUDA performance and implementation-parity prototype for synthetic
inputs. It supports one attention head, full-width RMS normalization, and
fp32/bf16 tensors, but the reported runs cover bf16 only. It is not yet
validated for model quality: the repository has no compatible trained
checkpoint using this exact layer-attention implementation. No held-out loss
or bits-per-byte result is claimed. The 49M `layerattn` arm uses a different
module and is not a valid substitute.

The run used public lab commit
`e07341f6b6f5ddbf78a3dc6f54acd38071e9ebc5`, PyTorch 2.11.0, a CUDA GPU,
chunk size 512, and a 90% memory cap. The raw Kaggle summary is intentionally
not committed; `cuda_summary.json` is the sanitized result. The notebook is
`teams/04-ke2/jobs/fused_lattn_cuda.ipynb`.

This PR branch is based on current public `main` at
`6916942ff90e02a3f960c1b96e403686ba4ec7d7`. The benchmark's pinned reference
files (`kegram_gate/`, `src/timing/chunked_lattn.py`, and `src/run_capped.py`)
are unchanged between that base and the measured commit `e07341f`.

Source hashes recorded by the run:

| File | SHA-256 |
|---|---|
| `src/timing/fused_lattn_triton.py` | `8be5aea3b81d711c6bc3dbebb6b9c34048b609303a50ef1810177d109ed3ec2b` |
| `src/timing/bench_fused_lattn.py` | `132cf7368fa3f6fd6ef976972d26122e983bb50b49ac28225507122ab215342f` |
| `src/timing/manual_oracle.py` | `dff787b234140bc54cfce6d38dd864199b1675dd450a8b3e820718100f927138` |

To run the CPU oracle and its pytest coverage:

```bash
cd teams/04-ke2
PYTHONPATH=src pytest -q -p no:cacheprovider tests/test_fused_lattn_oracle.py
```

Validated locally with PyTorch 2.14.0: `2 passed in 1.62s`.

To reproduce the CUDA run, open the notebook in a CUDA notebook runtime and
run every cell from the top. It stops before timing if the smoke or parity
gate fails.

Artifact hashes: `cuda_summary.json` SHA-256
`0f23a42140572d2c4737c466f04aa9a43228cde639e6be503943af2b37fd96d0`; the
executed notebook SHA-256 is `d41a8b4ba8c4021abc04a3288b7a466fb300ce85311a2fdec63af7f5dfe7830c`.
