# Task 7 measured results

Device: cuda. Pin: faf2730060c498969a83179a692da50856354dfa. Synthetic inputs; FP32.

| Seed | Arm | Median step ms | Positions/s | Scored tokens/s | Peak allocated MiB | Step speedup | Paired update |
|---:|---|---:|---:|---:|---:|---:|---|
| 1234 | baseline | 194.98 | 661.5 | 536.9 | 1345.0 | 1.000× | pass |
| 1234 | sdpa | 194.61 | 664.4 | 539.3 | 1345.0 | 1.002× | pass |
| 1234 | gate_up | 192.25 | 666.9 | 541.3 | 1345.0 | 1.014× | pass |
| 1235 | gate_up | 191.61 | 660.8 | 486.3 | 1345.0 | 1.025× | pass |
| 1235 | sdpa | 192.92 | 663.6 | 488.4 | 1345.0 | 1.018× | pass |
| 1235 | baseline | 196.37 | 654.3 | 481.5 | 1345.0 | 1.000× | pass |

Rule 6 gradient coverage passed for each measured arm and seed (gradient_coverage.json).
All numerical checks including benchmark-local resume passed: True.
Review profile.json for the optimizer share and trace breakdown. Inspect all failed checks before interpretation.
Checkpoint I/O, evaluation, distributed communication and data preparation are outside the timed window.
