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
