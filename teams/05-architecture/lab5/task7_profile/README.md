# Task 7: Training-step profiling and projection fusion

The effect on training-step time is inconclusive for this single-T4 FP32 workload. In an interleaved comparison, both projection variants had small favorable median paired differences on both seeds. Individual blocks favored both directions. These measurements support further testing at the intended training shape.

## Workload

One Tesla T4 ran the 50.37M-parameter Team 5 model in FP32 with the KAS v2 output head and a 131,072-token vocabulary. Each step used one padded sequence of 128 positions. Within each seed, all variants received the same synthetic next-token batches. The original comparisons used three warm-up steps and ten timed steps per arm and seed. Scored tokens/s counts only positions contributing to the loss.

## Interleaved comparison

Each seed used one shared eager baseline, 16 warm-up steps per arm, and 24 two-step blocks per arm (48 timed steps). Each of the four arms occupied each position six times. For each block, the runner paired the candidate and eager mean step times at the same training steps and on the same inputs. The table reports the median of those 24 differences in milliseconds. Negative values favor the candidate.

| Candidate | Seed 1234 | Seed 1235 |
|---|---:|---:|
| Combined gate/up | −1.33 | −1.28 |
| Combined QKV | −2.75 | −2.37 |
| SDPA | +0.09 | −0.17 |

All paired update, gradient-coverage, and baseline resume checks passed. QKV produced four combined calls in the traced forward. The SDPA trace contains `aten::_scaled_dot_product_attention_math`. All four models were resident in this rerun, so its peak memory describes the entire process. [Full results and ranges](evidence/interleaved/REPORT.md) · [SDPA operator event](evidence/interleaved/1234/sdpa_trace_events.json#L10)

## Original short comparisons

| Experiment | Variant | Median ms, seed 1234 | Median ms, seed 1235 | Scored tokens/s, seed 1234 | Scored tokens/s, seed 1235 |
|---|---|---:|---:|---:|---:|
| Expert projections and SDPA | Eager baseline | 194.98 | 196.37 | 536.9 | 481.5 |
| | SDPA | 194.61 | 192.92 | 539.3 | 488.4 |
| | Combined expert gate/up | 192.25 | 191.61 | 541.3 | 486.3 |
| Attention projections | Eager baseline | 193.90 | 192.82 | 535.6 | 484.0 |
| | Combined QKV | 190.53 | 191.28 | 551.0 | 496.1 |

Peak allocated memory rounded to 1,345 MiB for every variant. The QKV trace recorded four combined projections, one per transformer layer, and zero in its eager baseline. The projection timings include the cost of concatenating the weights. [Expert and SDPA results](evidence/comparison/REPORT.md) · [QKV results](evidence/qkv_comparison/REPORT.md) · [QKV trace summary](evidence/qkv_comparison/profile.json)

## Where the step spent time

In the first experiment's eager trace, the optimizer accounted for 109.25 ms, or 66.29% of summed GPU activity. The traced step took 233.46 ms wall time and scored 107 targets. KAS head forward used 6.12 ms of GPU time (2.62% of step wall time). Token-loss forward used a further 6.43 ms (2.75%). These measurements cover the forward calls only.

The trace breaks out matrix multiplication, attention, elementwise operations, loss, optimizer, and transfers. It contains a 68.63 ms gap in captured GPU activity whose cause remains unresolved. The single-device workload measures host/device transfers. Inter-GPU communication, real-shard throughput, and the effect of combining both optimizations in one run remain unmeasured. [Step profile](evidence/comparison/profile.json)

## Correctness

For each seed and variant, the runner performed a forward and backward pass and compared the trainable parameter names and the missing and all-zero gradient lists with eager. The coverage checks passed. The audit files record each zero-gradient exception and the scored-token routing counts. The paired update checks and benchmark-local baseline checkpoint/resume checks also passed. [Expert and SDPA gradient audit](evidence/comparison/gradient_coverage.json) · [QKV gradient audit](evidence/qkv_comparison/gradient_coverage.json) · [Expert and SDPA numerical checks](evidence/comparison/checks.json) · [QKV numerical checks](evidence/qkv_comparison/checks.json)

## Reproduce

Run from this directory with Git, CUDA-enabled PyTorch, NumPy, PyYAML, and `tokenizers==0.23.3` installed (the version the lab's images pin; tokenizers 1.0 removes `Tokenizer.encode`, #2242). Use a separate clean checkout for the pinned trainer. Each runner applies its patch to a temporary copy. Choose fresh output directories for each invocation.

```bash
git clone https://github.com/theschoolofai/era-v5-lab.git /tmp/era-task7-source
git -C /tmp/era-task7-source checkout --detach faf2730060c498969a83179a692da50856354dfa

python profile_interleaved.py --repo /tmp/era-task7-source --out /tmp/task7-interleaved

python profile_step.py --repo /tmp/era-task7-source --out /tmp/task7-expert-sdpa \
  --device cuda --size pilot --length 128 --seeds 1234 1235 --warmup 3 --steps 10

python profile_qkv.py --repo /tmp/era-task7-source --out /tmp/task7-qkv \
  --device cuda --size pilot --length 128 --seeds 1234 1235 --warmup 3 --steps 10
```

Each output directory contains the run manifest, timings, trace summary, gradient audit, numerical checks, report, and raw profiler traces. The committed manifests record the GPU, runtime, model settings, input hashes, and profiling source hashes. [Expert and SDPA manifest](evidence/comparison/manifest.json) · [QKV manifest](evidence/qkv_comparison/manifest.json)

In the committed manifests, the runner, trainer checkout, and output paths in `args` are normalized for portability. The commands above show how to supply those paths locally.
