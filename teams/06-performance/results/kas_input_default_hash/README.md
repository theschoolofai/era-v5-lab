# KASInput default layout: same sha256 on class main and on this branch (TSAI, #1799)

TSAI asked: the PR refactored the default forward and bag paths (`_lookup`, `pos_major`, `input_weight`), so show with a
hash that the default layout gives the same outputs and gradients as main (forward and forward_bags, fixed seed).

`head_v5/kas_input_hash_probe.py` builds the default-layout KASInput (no `layout` argument, so it runs on main's
`embedding_head.py` too) from a fixed seed, runs forward and forward_bags, backpropagates a fixed upstream gradient, and
prints the sha256 of every output and parameter gradient. Cases: codec onehot8192 (forward_bags takes the identity fast
path) and a random codec with C = 16 (the einsum path), each with the input residual off and on. Every value is on the
command line (first line of each log) and in `values_used`. CPU, `torch.use_deterministic_algorithms(True)`.

`<main>` is a checkout of class main `fed6faa57222457d384336973867e893d88911ef` (`head_v5/embedding_head.py` sha256
`9560967f…`); the branch runs used this branch's file (sha256 `20d46fc1…`, unchanged since `15d8ea12`).

| Run | V | width | dtype | main | branch |
|---|---|---|---|---|---|
| small | 4,096 | 256 | fp32 | `5c941e89…` | `5c941e89…` |
| small | 4,096 | 256 | bf16 | `34d6635d…` | `34d6635d…` |
| real size | 1,288,064 | 4,096 | fp32 | `2c8c9da5…` | `2c8c9da5…` |

(Combined hash over all cases; each log lists every output and gradient hash, and every one is equal.) A control:
scaling the default lookup by 1 + 2^-20 changes the hashes. `correctness/test_kas_input_layout.py::
test_default_layout_hash_probe_equals_main` runs the same comparison against main's file from git (fp32 and bf16).
