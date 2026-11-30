# T4 recipe tests: z-loss and batch size on packed rows (lead addition 10, #893)

**NOT REQUESTED (30 Nov).** TSAI does not fund these runs (05 Architecture, 30 Nov); the two tests ran as early screens on Kaggle and Colab instead (`lab5/recipe_and_gates/README.md`, section 4; `jobs/evidence/2026-11-30-recipe-screens/`). Kept as the written plan of a team-GPU run. No approval and no run result on the team GPU is claimed.

```text
Team:            05-architecture
Owner:           Deepjyoti Saha (@deepjyotisaha)
Lead approval:   pending review by shivman (Shivanshu Thapliyal)
TSAI approval:   pending. The author does not approve this file.
Question:        Two items of the training recipe (lead addition 10), on dry run 2's recipe and packed rows: (1) does an output z-loss of 1e-4 (PaLM) reduce clipping and early gradient spikes without costing held-out bits per byte? (2) with packed rows, should a step keep dry run 2's 8 rows (2.4 times its real tokens, the same learning rates) or take 3 rows (about its real tokens per step)?
Script:          teams/05-architecture/harness/train_week2.py from #893's branch, which carries #890 (packed rows). Depends on #890: run after #890 merges, or from #893's branch head. Add teams/07-infrastructure to PYTHONPATH, as for dry run 2.
Command (arm A, seed S): PYTHONPATH=teams/07-infrastructure python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/recipe/<A>.yaml --runtime teams/05-architecture/configs/runtime.yaml --resolution ./inputs/resolution.yaml --tokenizer-release frozen-p1536 --tokenizer ./inputs/tokenizer_p1536.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --train-data ./inputs/train.jsonl --heldout-data ./inputs/heldout_v1.jsonl --heldout-sources ./inputs/heldout_v1_sources.jsonl --heldout-sha256 ./inputs/heldout_v1.sha256 --heldout-report ./inputs/heldout_report.json --device cuda --seed <S> --run-id recipe-<A>-<S> --checkpoint-store /shared/ckpt --checkpoint-interval-s 600 --checkpoint-at-start --expert-load-every 50 --weight-snapshots 1001:1221:20 --out ./out/recipe-<A>-<S>
Config:          teams/05-architecture/configs/arms/recipe/: control.yaml, z_loss.yaml, batch_8rows.yaml. control.yaml inherits configs/arms/dryrun2.yaml and changes: 6 routed experts instead of 16 (82.0M parameters, 44.2M per token; D7), packed rows (run.pack, pack_pool 16) with 3 rows per step (D11), SDPA with the document mask, and the mean-z log on (z_loss_weight 0.0, no penalty). z_loss.yaml: control + run.z_loss_weight 1e-4. batch_8rows.yaml: control + run.batch_size 8. Everything else is dry run 2's: Muon 0.006, AdamW 0.001, WSD 5% / 10% to 0, clip 1.0, bias gamma 0.001, KAS v2 head, 1,221 steps.
Inputs:          the same TSAI-staged inputs as dry run 2 (./inputs/train.jsonl from the 41 sample-v0 shards, heldout_v1, frozen p1536 tokenizer e6b93a93..., raw P32 table). Packed rows end each training document with EOS, the rule TSAI accepted on #890; held-out evaluation is unchanged.
Hardware:        1 GPU with native bf16, as dry run 2 (one run at a time)
Max time:        90 minutes per run (the runtime cap). Dry run 2 took 79.8 minutes on a larger model (176.4M, 16 experts) with 8 padded rows and eager attention; these runs have 82.0M parameters and SDPA. Not measured on the team GPU.
Precision:       bf16, as dry run 2
Measures:        Training loss and gradient norm before clipping at every step (clipped steps before and after step 200, largest norm); mean z per step (train/z_mean) and the z-loss term (train/z_loss); held-out val/bpb and per-slice bpb at the runtime's eval steps; real tokens per second and peak GPU memory; expert_load every 50 steps; weight-only snapshots every 20 steps over the late flat phase and the decay (steps 1,001 to 1,221; the decay starts at step 1,100) for checkpoint averaging, scored afterwards at no extra training.
Expected result: no outcome is assumed. A run that stops early is INCOMPLETE_NOT_A_RESULT; a NaN or inf voids the run.
Outputs:         per run, in ./out/recipe-<A>-<S>/: metrics.jsonl, manifest.json, summary.json, losses.txt (well under 50 MB; dry run 2's were 0.7 MB); snapshots/ (12 weight-only files of about 330 MB each; keep on the job machine or the shared store; only the scores are reported). Checkpoints go to the checkpoint store, only to resume a run that stops.
Test log:        teams/05-architecture/jobs/evidence/2026-11-29-recipe-tests/test-log.md (every arm through this script on a laptop CPU at a short context; the averaging path end to end)
```

## Six runs

| Arm | Config | Seeds | Steps | Output directories |
|---|---|---|---:|---|
| Control | `recipe/control.yaml` | 1234, 1235 | 1,221 | `./out/recipe-control-1234/`, `./out/recipe-control-1235/` |
| Test 1: z-loss | `recipe/z_loss.yaml` | 1234, 1235 | 1,221 | `./out/recipe-z_loss-1234/`, `./out/recipe-z_loss-1235/` |
| Test 2: 8 packed rows | `recipe/batch_8rows.yaml` | 1234, 1235 | 1,221 | `./out/recipe-batch_8rows-1234/`, `./out/recipe-batch_8rows-1235/` |

One command per run, no shell pipe. Order: the two control runs first, then z-loss, then 8 rows.

## Where each setting comes from

| Setting | Value | Source |
|---|---|---|
| Model | Dry run 2's T2 shape with 6 routed experts: 82.0M total, 44.2M per token | Team 5 decision D7 (29 Nov): inside TSAI's 49M to 100M for recipe tests; the same work per token as dry run 2, so its learning rates apply |
| Rows per step | 3 packed rows of 2,048 (about 6,110 real tokens; dry run 2: about 6,880 in 8 padded rows) | Team 5 decision D11 (29 Nov); packed fill 99.5% on the 41 sample-v0 shards (#890) |
| Attention | SDPA with the document mask | #890: the same logits and gradients as eager, 1.29 times eager's speed on a T4 |
| z-loss weight | 1e-4 | PaLM (Chowdhery et al., 2022) |
| Learning rates, schedule, clip, balancer | Dry run 2's | TSAI, 22 Nov (rates and WSD); #713; `t2.yaml` (clip 1.0); TSAI, 23 Nov (bias gamma 0.001) |
| Seeds | 1234, 1235 | Two seeds, TSAI's rule for architecture experiments |
| Length | 1,221 steps | Dry run 2's schedule |

## How the runs are read

- **Test 1:** z-loss against the control, per seed and on average: clipped steps and the largest gradient norm (before and after step 200), mean z, and held-out bits per byte.
- **Test 2:** 8 packed rows against 3, with the same learning rates: held-out bits per byte at the same step and at the same real tokens seen, and real tokens per second.
- A change is adopted if it helps on its measure without making held-out bits per byte worse by more than the gap between the two seeds.
- These are 1,221-step runs at 82M: they rank options at this size and do not show the recipe's behaviour at the main-run size.
- **Token count, below TSAI's protocol:** each run sees about 7.5M real tokens (control and z-loss: 3 rows × about 2,038 real tokens × 1,221 steps) or about 19.9M (8 rows). TSAI's protocol for recipe tests is 100M to 500M tokens. Team 5 chose dry run 2's length for this lab (decision D8) so the six runs fit in about 9 GPU hours; a run at 100M tokens would take about 48 GPU hours and is named as the follow-up. If you want the 100M-token length instead, the same arms run with a longer schedule; tell us and we will resize the request.

## What I ran before filing

See the test log: every arm through this script on a laptop CPU (fp32, a 64-token context, a few steps) and the averaging path end to end. No result at this length or on this machine is claimed.
