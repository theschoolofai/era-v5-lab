# Task 7 measured results

Device: cuda. Pin: faf2730060c498969a83179a692da50856354dfa. Synthetic inputs; FP32.

| Seed | Arm | Median step ms | Positions/s | Scored tokens/s | Peak allocated MiB | Step speedup | Paired update |
|---:|---|---:|---:|---:|---:|---:|---|
| 1234 | baseline | 193.90 | 659.8 | 535.6 | 1345.0 | 1.000× | pass |
| 1234 | qkv | 190.53 | 678.8 | 551.0 | 1345.0 | 1.018× | pass |
| 1235 | qkv | 191.28 | 674.1 | 496.1 | 1345.0 | 1.008× | pass |
| 1235 | baseline | 192.82 | 657.7 | 484.0 | 1345.0 | 1.000× | pass |

Rule 6 gradient coverage passed for each measured arm and seed (gradient_coverage.json).
All numerical checks including benchmark-local resume passed: True.
Review profile.json for the optimizer share and trace breakdown. Inspect all failed checks before interpretation.
Checkpoint I/O, evaluation, distributed communication and data preparation are outside the timed window.
