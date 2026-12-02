# Short SFT comparison and DT-then-RL rehearsal on a small public model

**Model:** `/kaggle/tmp/g10_short/inputs/model`. **Data:** databricks/databricks-dolly-15k (CC BY-SA 3.0 (Hugging Face dataset card of databricks/databricks-dolly-15k)), 2000 train and 200 eval rows, seed 1. public stand-in for the OCR-2 slice: general instructions, no code and no Indic share. **Settings:** 150 equal optimizer steps per arm (batch 8), learning rates {'full': 2e-05, 'lora': 0.0002, 'dt': 0.0005}; RL 30 steps of objective_v1 on the toy task, lr 1e-05, k 8. Short runs, one seed: they show that the loop works end to end, not which method is better.

## SFT arms

| Arm | Loss first / last | Mean loss first 20 / last 20 | Eval target NLL (change vs base) | Text bpb (change vs base) | Checks passed | Optim share | Peak CUDA MB |
|---|---|---|---|---|---|---|---|
| base | - | - | 2.6133 | 1.0080 | - | - | - |
| full | 2.5877 / 3.1508 | 2.3929 / 2.2910 | 2.2476 (-0.3657) | 1.0467 (+0.0387) | 2 of 2 | 0.0953 | 12772.3 |
| lora | 2.5877 / 3.1901 | 2.4623 / 2.3587 | 2.3151 (-0.2982) | 1.0107 (+0.0028) | 3 of 3 | 0.0037 | 8680.8 |
| dt | 2.6284 / 3.2248 | 2.4356 / 2.3903 | 2.3528 (-0.2605) | 1.0097 (+0.0018) | 4 of 4 | 0.0262 | 9475.6 |

Checks per arm (from the trainer): full: reload_parity, writeback_step1; lora: frozen_weights_unchanged, reload_parity, writeback_step1; dt: bake_parity, frozen_weights_unchanged, reload_parity, writeback_step1

DT: 191,685 of 104,595,456 targeted gate_proj weights deleted at init (0.183%), 370,076 at the end (0.354%), as reported by the trainer; the baked mask gives the same logits (bake_parity).

## RL from each arm (two legs: stop at half, resume from the saved state)

| Start from | Held-out reward start / end | Paired change (95% interval) | Resumed at step (leg 1 ended at) | Router | Trainable params | Seconds |
|---|---|---|---|---|---|---|
| base | 0.529 / 0.520 | -0.010 [-0.080, +0.060] | 15 (15) | dense model: no router | 44,067,840 | 53.0 |
| full | 0.566 / 0.557 | -0.010 [-0.065, +0.045] | 15 (15) | dense model: no router | 44,067,840 | 57.6 |
| lora | 0.535 / 0.529 | -0.006 [-0.062, +0.053] | 15 (15) | dense model: no router | 44,067,840 | 54.5 |
| dt | 0.543 / 0.527 | -0.016 [-0.074, +0.043] | 15 (15) | dense model: no router | 44,067,840 | 52.4 |

DT then RL: the saved DT model has 370,076 exact zeros in 104,595,456 gate_proj weights (0.354%). RL trains only `self_attn` weights, so no gate_proj weight can move; the deleted weights stay zero by construction.

## Exact reproduction

```bash
python /kaggle/tmp/g10_short/code/run_short_chain.py --g10 /kaggle/tmp/g10_short/era-v5-lab/teams/10-post-training --model /kaggle/tmp/g10_short/inputs/model --tokenizer /kaggle/tmp/g10_short/inputs/model/tokenizer.json --slice-dir /kaggle/tmp/g10_short/slice --out /kaggle/tmp/g10_short/chain --text /kaggle/tmp/g10_short/inputs/wikitext_test.jsonl --device cuda --steps 150 --batch 8 --max-tokens 512 --micro-tokens 2048 --seed 1 --rl-steps 30 --g10-commit 08092b4f7608e002b4e1bd08f2dfb49496f8781c
```
Trainers: Team 10's `sft/bench/train.py` and `rl-loop/train.py` at commit `08092b4f7608e002b4e1bd08f2dfb49496f8781c`. Inputs, slice and the model are produced by `fetch_inputs.py` and `make_dolly_slice.py` (hashes in `inputs_manifest.json` and `slice_manifest.json`); the Kaggle notebook `g10_short_chain.ipynb` runs all of it.


## What this does not show

- **No router freeze test:** the model is dense. The RL loop records `dense model: no router`; a MoE stand-in is needed for the freeze check.
- **Public stand-in data:** general instructions (no code, no Indic), a small slice; not the OCR-2 SFT slice, and the toy RL task is not a code or math task.
- **Short runs, one seed:** differences between arms are not significant claims. Text bpb is WikiText-2 test, not G5's private held-out v1.
