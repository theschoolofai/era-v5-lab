# Short SFT comparison and DT-then-RL rehearsal on Qwen2.5-Coder-0.5B (Team 12 for Team 10, TSAI's 30 Nov task)

**Scope and limits:** a short end-to-end rehearsal on a small public model, not a result about which method is better and not the dry run 2 comparison: Qwen2.5-Coder-0.5B, a 2,000-row Dolly slice in Qwen's chat template (public stand-in: no code, no Indic), 150 equal optimizer steps per arm, one seed, each arm at its own learning rate, an RL run of 30 steps on the toy verifiable task from each arm. Team 10's own trainers (`sft/bench/train.py`, `rl-loop/train.py`, commit `08092b4f7608e002b4e1bd08f2dfb49496f8781c`); the glue and the notebook are in https://github.com/saitej123/era-v5-lab/pull/216. For the RL-method comparison on real math, see saitej123/era-v5-lab#199.

## What the numbers say

- **Every arm learns the slice.** Held-out target NLL, base 2.6133: full 2.2476 (-0.3657), lora 2.3151 (-0.2982), dt 2.3528 (-0.2605). The mean training loss over the first 20 and the last 20 of full 2.3929 to 2.2910; lora 2.4623 to 2.3587; dt 2.4356 to 2.3903 (150 equal steps each). The single-step first and last losses in the table are single batches and noisy: use the means and the held-out NLL.
- **Forgetting check (WikiText-2 bits per byte against the base model's 1.0080):** full +0.0387, lora +0.0028, dt +0.0018. Full fine-tuning moved it most. The arms used different learning rates and learned different amounts, one seed, one text: read it as a direction, not a test.
- **Cost on one T4 (fp32, micro-batches of up to 2048 tokens):** peak CUDA memory full 12.8 GB, lora 8.7 GB, dt 9.5 GB; the optimizer's share of the step full 9.5%, lora 0.4%, dt 2.6%; training time full 270 s, lora 201 s, dt 208 s.
- **DT:** 191,685 of 104,595,456 targeted gate_proj weights deleted at init (0.183%) and 370,076 after 150 steps (0.354%).
- **Harness checks:** every trainer check passed for every arm (reload parity: the saved model reloads bit for bit; frozen weights unchanged for LoRA and DT; bake parity for DT); RL: every run resumed from its saved state at the step where leg 1 ended.
- **RL (toy verifiable task, 30 objective_v1 steps):** held-out reward change base -0.010, full -0.010, lora -0.006, dt -0.016; no interval excludes zero, so no measurable change in any arm. The rewards are near the toy task's chance level; this run shows that the loop, the checkpoint and the resume work, not that RL helps here.
- **No router freeze test:** the model is dense, so the RL loop records `dense model: no router`; a MoE stand-in is needed for that check.

## The generated report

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
