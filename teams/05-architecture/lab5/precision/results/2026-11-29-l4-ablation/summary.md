# L4 ablation: per-tensor fp8 speedup over bf16, whole expert

NVIDIA L4 (compute capability 8.9, 72 W), torch 2.14.1+cu130, torchao 0.18.0, Colab, 29 Nov 2026. Produced by
`colab_fp8_sweep.ipynb`. bf16 median time / fp8 median time for one SwiGLU expert (gate + up + down), forward + backward.

- Columns 1 to 4: `bench_expert_fp8.py`, static compile, L2 flushed, 5 interleaved rounds of 20 repetitions; one
  directory per variant with `rows.jsonl` and `env.json`.
- `pr1015`: #1015's `fp8_bench.py` (sha256 in `pr1015/script_sha256.txt`), static compile, one fresh process per shape
  and M, CUDA-graph GPU time; whole expert = 2 x up + down linear.
- `gemm_only_ceiling`: #1015's GEMM level, the three GEMMs per linear with operands already in fp8 (fast accumulation in
  the per-tensor forward GEMM, as torchao runs it).
- `invalid_nonfinite`: the fp8 step returned non-finite values; not a result. In this script's rows the non-finite
  values were in the gate weight gradient in all three checking passes (`nonfinite_per_pass`); in #1015's row the
  `finite_*` fields are false for the up linear; its script wrote `status: ok`, changed here to `invalid_nonfinite`
  (the original value is kept as `status_as_written`).
- `preflight.json`: which arms run on this GPU and library versions (rowwise now compiles on the L4; blockwise and
  grouped need compute capability 9.0).

| shape | M | whole_expert_fp32_weights | per_linear_fp32_weights | whole_expert_bf16_weights | per_linear_bf16_weights | pr1015 | gemm_only_ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 4096 | 1.07 | 1.01 | 1.12 | 1.04 | invalid_nonfinite | 1.69 |
| A1 | 16384 | 1.16 | 1.05 | 1.20 | 1.08 | 1.10 | 2.01 |
| dsv3 | 4096 | 1.40 | invalid_nonfinite | 1.52 | invalid_nonfinite | 1.44 | 2.14 |
| dsv3 | 16384 | 1.42 | 1.27 | 1.43 | 1.31 | 1.37 | 1.66 |
