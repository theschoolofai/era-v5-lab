# T04 R1: KE-gram gate at the production config (CPU), and the per-step timer

Production readiness task 1 (TSAI, 3 Dec): *KE-gram g2 and g3 and layer attention: a CPU test in era-v5-lab that checks shapes,
dtypes and gradients at the production config, and a speed number per step on one GPU.* This folder is the KE-gram half. It adds
to #1303 (Avnish), which holds the depth-attention module, the two-rank mask check and a first set of KE-gram checks at a small
synthetic table; the two do not overlap in files. What this folder adds:

- **numbers, not only shapes**: memory, gate increment and every gradient are compared with an independent float64 implementation
  of the formula in the `kegram.py` docstring (advanced indexing, no `embedding_bag`), and five positions are re-derived with plain
  Python loops;
- **the production table and codec**: the p1536 raw byte table (131,072 ids, 32 byte positions, sha256 `e19a6cae…`) and
  onehot8192 (G = I(256), Phi = I(32), D = 8,192), not a toy table;
- **self-contained**: a read-only pinned copy of the published `kegram.py` (`v5_pin/`, sha256 in `PIN.json`, commit `f4af28c`) runs
  when no review checkout is set, so the test never skips; set `KE2_V5_REVIEW` to test a live checkout instead;
- **the join**: `block_input()` is the `pre_spread` interface model.py needs (block in `kegram_layers` → `h + gate(h, memory)`,
  every other block → `h`), and the gate checks that only block 1 changes;
- **a timer that also runs on CPU** (`bench_kegram_step.py`), so the GPU run is one command.

Production settings used (TSAI, 3 Dec): `kegram_n=3`, `kegram_layers=(1,)`, `kegram_join="pre_spread"`, `hash_slots=0`.
Width and depth are **inputs** (`--d-model`, `--n-layer`; the briefing on 5 Dec sets them). The runs below use 1,024 and 16 as
placeholders.

## Files

| File | What |
|---|---|
| `kegram_gate.py` | the gate: `run(GateConfig) -> report`, CLI with `--json`; `block_input()` = the pre_spread join |
| `bench_kegram_step.py` | ms per KE-gram step (memory + gate, forward and backward) on `--device cuda` or `cpu`; `needs GPU run` without CUDA; reports the hardware type only (GPU memory class), `--device-name` adds the product name |
| `v5_pin/` | pinned copy of `v5/model/kegram.py` and `norms.py` from `theschoolofai/era-v5-review-team-04@f4af28c`, read-only fallback |
| `results/kegram_gate_p1536_d1024_cpu.json` | the full report of the run below |
| `results/bench_kegram_step_cpu_d1024.json` | the CPU timing below |
| `../tests/test_kegram_gate.py` | pytest: n = 2 and 3 at a synthetic table, and the p1536 table at `KE2_KEGRAM_D_MODEL` / `KE2_KEGRAM_N_LAYER` |

## Checks

| Check | Passes when |
|---|---|
| `source` | which `kegram.py` ran, its sha256, whether it equals the pin; the table and its sha256 |
| `config` | n, L, C = 256, D = 8,192, no hash parameters, `scale = 1/sqrt(2 n_layer)` |
| `shapes` | `tables.cell`, `tables.w` [V, 32]; `cells()` [n·256·32, d]; memory, increment, block input [B, T, d]; all finite |
| `dtype_fp32` | int64 cells, fp32 weights, memory, increment, parameters |
| `dtype_bf16_model` | after `model.to(bf16)`: parameters bf16, `tables.w` **fp32**, `cells()` and memory **fp32**, increment bf16 |
| `dtype_autocast` | CPU autocast bf16 with fp32 parameters: memory fp32 and bitwise equal to the plain run; increment in the hidden dtype |
| `grads_fp32`, `grads_bf16_model` | every parameter (G, Phi, W, Wk, s) and the hidden state get a finite, non-zero gradient |
| `parity_memory`, `parity_gate`, `parity_grads` | relative error vs the float64 reference < 1e-4 (observed 1e-7 to 1e-5); loops vs vectorised reference < 1e-9 |
| `doc_reset` | a packed row [doc A \| doc B] is bitwise equal to the two documents run separately; without `doc_ids` it differs |
| `placement` | with `kegram_layers=(1,)` only block 1 changes its input, by exactly the gate increment, in the hidden dtype |
| `determinism` | two identical forward calls are bitwise equal |
| `edges` | T = 1, T < n, B = 1, the largest id: right shape, finite, parity < 1e-4; **T = 0 is reported, not gated** (raises at f4af28c, fixed in review PR #1) |
| `speed_cpu` | informational: ms per step on this CPU |

## Run

```sh
RUN="uv run --python 3.11 --with-requirements teams/04-ke2/src/requirements.txt --with pytest python"
$RUN teams/04-ke2/kegram_gate/kegram_gate.py --d-model 1024 --n-layer 16 --batch 2 --seq 256 \
     --json teams/04-ke2/kegram_gate/results/kegram_gate_p1536_d1024_cpu.json
$RUN -m pytest teams/04-ke2/tests/test_kegram_gate.py -q
$RUN teams/04-ke2/kegram_gate/bench_kegram_step.py --device cpu --d-model 1024 --n-layer 16 --batch 2 --seq 256   # CPU dry check
$RUN teams/04-ke2/kegram_gate/bench_kegram_step.py --device cuda --d-model <width> --n-layer <depth> --batch 8 --seq 2048 --dtype bf16   # needs GPU run
```

## Output (CPU, torch 2.14.1, 3 Dec)

```text
PASS source            {"source": "pinned copy (v5_pin)", "kegram_sha256": "259c8be8…a4500c", "pin_commit": "f4af28c", "matches_pin": true, "table": "raw_table_P32.npz", "sha256": "e19a6cae…a39b0", "V": 131072, "P": 32}
PASS config            {"d_model": 1024, "n_layer": 16, "kegram_n": 3, "kegram_layers": [1], "kegram_join": "pre_spread", "hash_slots": 0, "L": 32, "batch": 2, "seq": 256, "D": 8192, "has_hash_params": false, "scale": 0.1767766952966369}
PASS shapes            {"tables.cell": [131072, 32], "tables.w": [131072, 32], "cells": [24576, 1024], "memory": [2, 256, 1024], "increment": [2, 256, 1024], "block_input": [2, 256, 1024]}
PASS dtype_fp32        {"tables.cell": "torch.int64", "tables.w": "torch.float32", "cells": "torch.float32", "memory": "torch.float32", "increment": "torch.float32"}
PASS grads_fp32        {"h_grad": "torch.float32"}
PASS parity_memory     {"rel_err": 3.44e-07, "loop_vs_vectorised_abs": 2.08e-17, "positions_checked_by_loops": [[0, 0], [0, 1], [1, 255], [0, 128], [0, 129]], "tol": 0.0001}
PASS parity_gate       {"rel_err": 4.34e-07, "rn_eps": 1.1920928955078125e-07, "tol": 0.0001}
PASS parity_grads      {"rel_err": {"G": 4.53e-06, "Phi": 1.42e-05, "W": 4.62e-07, "s": 2.60e-07, "Wk.weight": 9.52e-07, "hidden": 1.24e-07}, "tol": 0.0001}
PASS doc_reset         {"packed_equals_separate_bitwise": true, "max_abs": 0.0, "without_doc_ids_differs": true, "first_token_of_doc_B_reads_only_itself": true}
PASS placement         {"blocks_changed": [1], "kegram_layers": [1], "join": "pre_spread"}
PASS determinism       {"memory_bitwise": true, "increment_bitwise": true}
PASS dtype_bf16_model  {"tables.w": "torch.float32", "cells": "torch.float32", "memory": "torch.float32", "increment": "torch.bfloat16", "memory_rel_err_vs_fp32": 0.00203, "increment_rel_err_vs_fp32": 0.00634}
PASS grads_bf16_model  {"h_grad": "torch.bfloat16"}
PASS dtype_autocast    {"memory": "torch.float32", "increment_for_fp32_hidden": "torch.float32", "increment_for_bf16_hidden": "torch.bfloat16", "memory_rel_err_vs_no_autocast": 0.0}
PASS edges             {"T=1": [2, 1, 1024], "T<n": [2, 2, 1024], "B=1": [1, 256, 1024], "largest_id": [1, 3, 1024], all finite, parity < 4e-7; "T=0": raises at f4af28c (informational)}
INFO speed_cpu         {"hardware": "cpu, 6 threads", "torch": "2.14.1", "tokens_per_step": 512, "ms_per_step_median": 101.1, "cells_build_ms_forward_only": 37.5}
KEGRAM_GATE_PASS
```

pytest: `3 passed` (n = 2 and n = 3 at the synthetic table; the p1536 table at width 256, depth 8 by default).

The same gate run with `--review` pointed at review PR #1's head (`41b6262`): `KEGRAM_GATE_PASS`, and T = 0 then returns `[2, 0, d]`.

## Speed

| Hardware type | Mode | Tokens per step | ms per KE-gram step (median of 10) | of which cell-table build (forward) |
|---|---|---:|---:|---:|
| CPU, 6 threads | fp32 | 512 | 102.2 | 36.0 |
| GPU | bf16 | production batch | **needs GPU run** | |

Scope: KE-gram memory + gate at one block, forward and backward; not a full model or optimizer step. The cell-table build
(`cells()`: two einsums over G, Phi, W, about 2·3·256·256·32·d flops) is paid once per step whatever the token count, so at the
production tokens per step it amortises; at 512 tokens it is a third of the time.

## Not covered

The fused CUDA kernels and the model's own `pre_spread` code are not in the review repository; `block_input()` is the interface
this gate assumes. Depth attention ("layer attention") is in #1303.
