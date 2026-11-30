# Test log: T4 recipe tests (jobs/2026-11-29-recipe-tests.md)

Laptop CPU, 29 Nov. Each GPU arm went through the same script the job request names, with the real 82.0M model (the trainer counts 81,986,081 parameters for every arm), the frozen p1536 tokenizer and the raw P32 byte table. The shape is cut to fit a CPU: `--smoke --smoke-seq-len 64`, fp32 (the smoke resolution), seed 1234. Training text: the first 400 documents of the Colab screens' file (`t3_train_en10k.jsonl`, English). Held-out text: the first 30 documents of `heldout_v1.jsonl` (the full set's evaluation takes too long on a CPU). No result at the job's length or on its machine is claimed.

```
PYTHONPATH=teams/07-infrastructure python teams/05-architecture/harness/train_week2.py \
  --config teams/05-architecture/configs/arms/recipe/<arm>.yaml --runtime teams/05-architecture/configs/runtime.yaml \
  --resolution teams/05-architecture/configs/small/smoke_resolution.yaml --tokenizer-release frozen-p1536 \
  --tokenizer <p1536 tokenizer.json> --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --train-data <400 documents> --heldout-data <30 held-out documents> --device cpu --seed 1234 \
  --smoke --smoke-seq-len 64 --smoke-steps 4 --out <dir>
```

## 1. The three GPU arms, 4 steps each

| Arm | Positions per step | Scored tokens per step | Loss (next-token), steps 1 to 4 | Mean z, step 1 | z-loss term, step 1 | Gradient norm, step 1 | Held-out bpb, step 0 / step 4 |
|---|---:|---:|---|---:|---:|---:|---|
| `control.yaml` | 192 (3 rows x 64) | 192 | 10.4839, 10.1876, 9.4548, 9.0774 | 15.018 | 0 | 22.664 | 3.2117 / 2.7379 |
| `z_loss.yaml` | 192 | 192 | 10.4839, 10.1875, 9.4552, 9.0784 | 15.018 | 0.02255 | 22.701 | 3.2117 / 2.7377 |
| `batch_8rows.yaml` | 512 (8 rows x 64) | 512 | 10.5342, 9.5921, 9.0237, 9.0942 | 15.080 | 0 | 20.284 | 3.2117 / 2.6821 |

What this shows:
- **Every arm runs** through the job's script on packed rows, with the mean-z log on (`train/z_mean`, `train/z_loss`).
- **The rows are packed as set:** 3 rows of 64 positions in the control and z-loss arms, 8 in the 8-row arm, every position a real token.
- **The z-loss term is the PaLM penalty at weight 1e-4:** at step 1, mean z is 15.018 and the term is 0.02255 = 1e-4 x 15.018 squared (225.5), to four digits. It is small against the loss (about 0.2%), as intended at this weight.
- **It acts through the gradient:** the step-1 loss is the same as the control's (the penalty is computed alongside it and the weights are the same before step 1), and the step-1 gradient norm differs (22.701 against 22.664). From step 2 the losses part in the fourth decimal.
- **Same start:** every arm scores 3.2117 bits per byte at step 0 (same model, seed and data).
- Gradient clipping applies at every step here, as in dry run 2's start (norms 10 to 23 against a cap of 1.0).

## 2. Checkpoint averaging, end to end

1. The control for 8 steps with `--weight-snapshots 4:8:1`: weight-only snapshots `step-00004.pt` to `step-00008.pt` (no optimizer state).
2. `lab5/recipe_and_gates/average_weights.py <the five snapshots> --out avg.pt`: "averaged 5 snapshots (step-00004.pt to step-00008.pt)".
3. Each scored through the trainer's step-0 evaluation with `--init-weights` (smoke runs that start fresh only):

| Weights | Held-out bpb at step 0 |
|---|---:|
| The step-8 snapshot | 2.6218 |
| The average of steps 4 to 8 | 2.6466 |
| For reference: the same training run's own evaluation at step 8 | 2.6218 |

- **The path is exact:** the step-8 snapshot, loaded back through `--init-weights`, scores 2.6218, the same as the trained model at step 8. So the snapshot holds the full weights and the scoring is the trainer's own.
- **The average is worse here, which is expected:** at steps 4 to 8 the loss is still falling fast, so averaging pulls in earlier, worse weights. Averaging is meant for the late flat phase and the decay, which is where the job request takes its snapshots (steps 1,001 to 1,221). This check tests the path, not the method.

## 3. Unit tests

- `tests/test_recipe_switches.py`: 15 passed, including `test_packed_rows_pass_their_segments`. It was added after merging #890's branch exposed that the z-loss path did not pass the packed rows' document ids and positions to the model; the fix is in `train_week2.py` (`scored_ntp_and_z`).
- Team 5 suite after the merge: 346 passed, 12 skipped, 1 failed. The failure, `test_week2_kas_terms.py::test_confirmed_parameter_names_are_grouped_with_the_output_head`, fails the same way on main alone (d3fb672b).
