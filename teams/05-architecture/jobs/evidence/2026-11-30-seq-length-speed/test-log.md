# Test log: the sequence-length speed check (jobs/2026-11-30-seq-length-speed.md)

Laptop CPU, 29 Nov. Both arms went through the script the job request names, with the real dry run 2 model (176.4M parameters), packed rows, SDPA with the document mask, the frozen p1536 tokenizer and the raw P32 byte table. The shape is cut to fit a CPU with `--smoke --smoke-seq-len`, keeping the 2:1 ratio of the job: 4 rows of 64 against 2 rows of 128, fp32 (the smoke resolution), seed 1234, 4 steps. Training text: 400 English documents (the Colab screens' file); held-out text: the first 30 documents of `heldout_v1.jsonl`. **No speed result is claimed:** at 64 and 128 positions the attention is a negligible part of the step, and a CPU is not the job's machine.

```
PYTHONPATH=teams/07-infrastructure python teams/05-architecture/harness/train_week2.py \
  --config teams/05-architecture/configs/arms/seq_length/<arm>.yaml --runtime teams/05-architecture/configs/runtime.yaml \
  --resolution teams/05-architecture/configs/small/smoke_resolution.yaml --tokenizer-release frozen-p1536 \
  --tokenizer <p1536 tokenizer.json> --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --train-data <400 documents> --heldout-data <30 held-out documents> --device cpu --seed 1234 \
  --smoke --smoke-seq-len <64 | 128> --smoke-steps 4 --out <dir>
```

## 1. Both arms, 4 steps each

| Arm | Rows x length on CPU | Scored tokens per step | Loss (next-token), steps 1 to 4 | Held-out bpb, step 0 / step 4 |
|---|---|---:|---|---|
| `speed_2048.yaml` | 4 x 64 | 256 | 10.4601, 9.9716, 9.3284, 8.7821 | 3.2000 / 2.7184 |
| `speed_4096.yaml` | 2 x 128 | 256 | 10.0261, 9.7426, 9.4079, 9.4207 | 3.1907 / 2.7106 |

- **Both arms run** through the job's script on packed rows.
- **The same positions per step:** 256 scored tokens per step in both (every position a real token), as the job requires (8,192 on the GPU).
- The losses differ from step 1 because the rows hold different text (longer rows, fewer of them); this check is about the path, not the numbers.

## 2. The reading script

`lab5/sequence_length/speed_check.py <speed_2048>/metrics.jsonl <speed_4096>/metrics.jsonl --from-step 2` reads both runs and prints R2, R4, the slowdown, the estimate for this model (+16.0% to +27.5%) and the verdict line. It ran on these CPU runs end to end (its numbers here mean nothing, as above). On the GPU it reads from step 21.

## 3. Unit tests

- `tests/test_seq_length_numbers.py`: 3 passed (the quoted numbers; the cost estimates for design A1, +7.3% to +13.6%, and for dry run 2's model, +16.0% to +27.5%).
- Team 5 suite on this branch after merging #890's branch: 335 passed, 12 skipped, 1 failed. The failure, `test_week2_kas_terms.py::test_confirmed_parameter_names_are_grouped_with_the_output_head`, fails the same way on main and is fixed in #919.

## 2. Kaggle T4s, 30 Nov: the speed check, two attempts

Notebook `t2_speed_check_kaggle.ipynb` (two T4s side by side, two rounds with the GPUs swapped): dry run 2's model (176.4M), packed rows, the arm files `speed_2048.yaml` and `speed_4096.yaml` with `run.dtype: fp32`, 200 steps of dry run 2's 1,221-step schedule (`--smoke --smoke-steps 1221 --stop-after 200`), seed 1234, held-out evaluation at step 0 only. Real tokens per second from step 21 (`speed_check.rate`). Metrics and logs: `kaggle-30nov/attempt1/` (commit 1b62d5f4) and `kaggle-30nov/attempt2/` (commit 85d9b5bd, `run.head_chunk: 1024` in both arms, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

| Attempt | Run | Result |
|---|---|---|
| 1 | 2,048, GPU 0 / GPU 1 | 1,279 / 1,163 real tokens per second (6.32 / 6.95 s per step), 180 timed steps each |
| 1 | 4,096, both rounds | out of memory at step 1, in the KAS v2 head (`torch.OutOfMemoryError ... Tried to allocate 2.00 GiB ... 13.88 GiB memory in use`) |
| 2 | 2,048, GPU 0 / GPU 1 | 1,034 / 1,050 real tokens per second (7.81 / 7.70 s per step) |
| 2 | 4,096, both rounds | out of memory at step 1, in the head's first pieces (`Tried to allocate 512.00 MiB ... 14.10 GiB memory in use`) |

No slowdown is measured from these: the 4,096 side never trained. Run A measures it on T4's 82M model.

## 3. Kaggle T4s, 30 Nov: run A, 2,048 against 4,096 on T4's 82M model

Notebook `t2_quality_runA_kaggle.ipynb` at 85d9b5bd: T4's 82M model (dry run 2's design, 6 routed experts), packed rows, 4 &times; 2,048 (GPU 0) against 2 &times; 4,096 (GPU 1), 500 steps, seed 1234, fp32, `run.head_chunk: 1024` in both. At the end both final models re-scored on held-out (`t2_rescore.py`): both at a 2,048 window, the 4,096 model also at 4,096. Files in `kaggle-30nov/runA/`.

| Run | Wall time | Held-out bpb at step 0 / 250 / 500 | Re-scored at 2,048 | Re-scored at 4,096 | Train loss, steps 451 to 500 | Median real tokens/s | Clipped steps |
|---|---|---|---|---|---|---|---|
| 2,048 | 3,163 s | 2.177 / 2.349 / 2.270 | 2.2701 | | 6.081 | 1,477 | 500 of 500 |
| 4,096 | 3,312 s | 2.177 / 2.398 / 2.237 | 2.2375 | 2.2372 | 6.163 | 1,402 | 500 of 500 |

Both arms trained to step 500 with no memory error. Every step was clipped at 1.0 in both arms (a short run: the model is early in training throughout, see #893's session 2).

## 4. Colab T4, 30 Nov: the third arm, 2,048 then 4,096 (#825's plan)

Notebook `t2_switch_colab.ipynb` at 65411178, one Colab T4: run A's settings (T4's 82M model, packed rows, seed 1234, 500 steps, fp32, `run.head_chunk: 1024`, held-out every 250 steps). Phase 1: `quality_2048_t4.yaml`, `--stop-after 400`, a Team 7 checkpoint at step 400 (2,864 s). Phase 2: `quality_4096_t4.yaml`, `--resume-committed --resume-allow-change` through `t2_switch_launch.py` (copied here). Its log:

```
LENGTH SWITCH: the saved data order is for 11596 windows, this length has 10450: a new pass at seq_len 4096
LENGTH SWITCH: probe-loss check skipped once (its probe batch is cut at the old length); probe now 402e564ce0000000, saved 402e564ce0000000
LENGTH SWITCH: next-batch check skipped once (the data order is new at this length)
RESUME ACROSS A CHANGE: checkpoint identity 7f148da3..., this run 69a2bb1b... (--resume-allow-change)
```

The launcher was checked first on CPU (a small version: 128 then 256 positions; both phases ran, the final checkpoint re-scored at both windows).

| | Steps 1 to 400 (2,048) | Steps 401 to 500 (4,096) |
|---|---|---|
| Training loss, steps 351 to 400 / 451 to 500 | 6.243 (run A's 2,048 arm: 6.241) | 6.050 (2,048 arm 6.081, 4,096 arm 6.163) |
| Median real tokens per second | 1,271 (steps 21 to 400) | 1,060 (steps 406 to 500) |
| Held-out bpb | 2.177 at step 0, 2.339 at 250 | 2.260 at 500 |

Re-scored at the end (`t2_rescore.py`): 2.2603 at a 2,048 window, 2.2604 at 4,096. Every step clipped at 1.0 (500 of 500), as in run A.
