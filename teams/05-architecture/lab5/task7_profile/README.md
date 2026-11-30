# Task 7 Monday checkpoint

Single Tesla T4, FP32, synthetic padded batches, batch size 1 and length 128. The comparison uses two seeds, three warm-up steps and ten timed steps per arm. See [timings and numerical results](evidence/comparison/REPORT.md) and [gradient coverage](evidence/comparison/gradient_coverage.json).

The combined gate/up projection had the lowest median on both seeds. Its advantage over eager was 2.7 to 4.8 ms. KAS head forward used 6.12 ms (2.62% of the 233.46 ms traced eager step). These are short single-device measurements.

## Trace interpretation
     
The SDPA trace contains `aten::_scaled_dot_product_attention_math`. This run tested the SDPA option and observed the math fallback. The gate/up arm combined two expert projections. A second executed fusion or overlap remains open.

In the eager comparison trace, optimizer activity accounted for 66.29% of summed GPU activity. The optimizer host wall share was 10.16%. The estimated GPU activity gap was 68.63 ms; its cause is unresolved. The trace includes host/device transfers. Inter-GPU communication was unmeasured on this single T4. See [the per-category breakdown](evidence/comparison/profile.json).

Peak allocated memory rounded to 1,345 MiB across all arms. The report lists scored tokens/s separately from positions/s. Coverage matched eager for both seeds; the named zero-gradient exceptions and routing counts are in [the audit](evidence/comparison/gradient_coverage.json). The experiment used synthetic inputs and establishes no held-out quality or distributed throughput claim.

## Reproduce

Run these commands from this directory in a CUDA-enabled Python environment with PyTorch, NumPy and the pinned harness dependencies installed. Use a separate clean checkout of the benchmark source.

```bash
git clone https://github.com/theschoolofai/era-v5-lab.git /tmp/era-task7-source
git -C /tmp/era-task7-source checkout --detach faf2730060c498969a83179a692da50856354dfa
python profile_step.py --repo /tmp/era-task7-source --device cuda --seeds 1234 1235 --warmup 3 --steps 10 --out /tmp/task7-comparison
```

The runner applies the gate/up patch to a temporary model copy. The comparison manifest records the source hashes and runtime versions. Raw profiler traces are generated in the output directory.
