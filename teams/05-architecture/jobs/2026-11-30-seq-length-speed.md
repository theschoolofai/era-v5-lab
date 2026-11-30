# Sequence length (T2): how much slower is a token at 4,096 than at 2,048, with packed rows? (NOT REQUESTED)

**NOT REQUESTED (30 Nov).** TSAI does not fund GPU runs for these questions (05 Architecture, 30 Nov) and a request may be at most 60 minutes with a Run ID, Devices and what stops a stuck step; the Kaggle T4 measurements are in the README. Kept as the written plan of a bf16 measurement on the team GPU.

No lead approval and no run result is claimed.

```text
Team:            05-architecture
Owner:           Deepjyoti Saha (@deepjyotisaha)
Lead approval:   pending review by shivman (Shivanshu Thapliyal)
Question:        With packed rows (#890), how much slower is a token at a sequence length of 4,096 than at 2,048 on the team GPU? T2 (#891) proposes training the main run at 4,096 from the start, because packing removed the padding cost behind #825's 2,048 start and a cost estimate gives design A1 only +7% to +14% per token. This measures the real number (Revant's R2 and R4, #825 step 2) and checks the estimate.
Script:          teams/05-architecture/harness/train_week2.py from #891's branch (#890's packed rows merged in), dry run 2's command (jobs/2026-11-22-dryrun2.md) with --config set to each arm and --stop-after 200. Both arms on one commit; the manifest records it.
Command (arm X): PYTHONPATH=teams/07-infrastructure python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/seq_length/<arm>.yaml --runtime teams/05-architecture/configs/runtime.yaml --resolution ./inputs/resolution.yaml --tokenizer-release frozen-p1536 --tokenizer ./inputs/tokenizer_p1536.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --train-data ./inputs/train.jsonl --heldout-data ./inputs/heldout_v1.jsonl --heldout-sources ./inputs/heldout_v1_sources.jsonl --heldout-sha256 ./inputs/heldout_v1.sha256 --heldout-report ./inputs/heldout_report.json --device cuda --seed 1234 --run-id seqlen-<arm>-1234 --stop-after 200 --out ./out/seqlen-<arm>-1234
Config:          teams/05-architecture/configs/arms/seq_length/speed_2048.yaml (4 packed rows of 2,048 per step) and speed_4096.yaml (2 packed rows of 4,096): 8,192 positions per step in both. Both inherit configs/arms/dryrun2.yaml: dry run 2's model (176.4M parameters, 8 layers, width 512, 16 routed experts + 1 shared, top-2), recipe and data, with SDPA and the document mask (#890). The only differences: the row length and the rows per step.
Inputs:          the same TSAI-staged inputs as dry run 2.
Hardware:        1 GPU with native bf16, as dry run 2 (one run at a time)
Max time:        15 minutes per run (200 steps at dry run 2's about 3 s per step is 10 minutes, plus start-up and the held-out evaluations); under 1 GPU hour for both
Precision:       bf16, as dry run 2
Measures:        perf/step_ms and train/scored_tokens per step (real tokens per second = their sums, from step 21); the result line printed by lab5/sequence_length/speed_check.py
Expected result: no outcome is assumed. The cost estimate (lab5/sequence_length/seq_numbers.py) predicts +16% to +27% per token for this model; a run that stops early is INCOMPLETE_NOT_A_RESULT; a NaN or inf voids the run.
Outputs:         per run, in ./out/seqlen-<arm>-1234/: metrics.jsonl, manifest.json, summary.json (under 1 MB each). No checkpoints: a stopped run simply restarts (about 10 minutes).
Test log:        teams/05-architecture/jobs/evidence/2026-11-30-seq-length-speed/test-log.md (both arms through the script on CPU)
```

## Why the team GPU, not Kaggle or Colab

- **Precision and speed class.** A T4 (Kaggle, Colab) has no fast bf16, so our runs there are fp32, and dry run 2's step took about 9.2 s on a T4 against about 3.0 s on the team GPU (#892's request). Attention's share of the step, and so the 4,096 against 2,048 ratio, depends on the kernels and precision; a T4 ratio does not transfer.
- **Revant's method asks for it:** "a short, separate 2K/4K run on the intended hardware and software stack" (#825, `docs/long_context_plan.md`, step 2).
- **An indicative T4 check runs on Kaggle on Mon 30** (T4's 82M model, fp32, 2 &times; 2,048 against 1 &times; 4,096). It tests the estimate on a T4; it does not replace this run.

## Why dry run 2's model, not the main-run design

Design A1 (29.7B parameters, #906) cannot run in today's trainer, which is one process on one GPU (about 6B parameters at most with Muon, #944). So this run measures dry run 2's model and checks the **cost estimate** against it; the estimate then gives A1's number.

| Model | Estimate: a token at 4,096 against 2,048 | Source |
|---|---|---|
| Dry run 2's model (this run) | +16% to +27% | `seq_numbers.py`: 6 &times; 44.2M active, plus attention 3 &times; 8 layers &times; 4 &times; L &times; 512 |
| Design A1 (the main run) | +7% to +14% | the same formula: 6 &times; 2.55B active, plus 3 &times; 32 &times; 4 &times; L &times; 3,072 |

The low end assumes the attention kernel skips the masked half; the high end that it computes the full masked matrix. Attention is a larger share of a small model's compute, so this model's slowdown is larger than A1's.

## How the result will be read

`python teams/05-architecture/lab5/sequence_length/speed_check.py ./out/seqlen-speed_2048-1234/metrics.jsonl ./out/seqlen-speed_4096-1234/metrics.jsonl`

- **The measured slowdown is at or below +27%:** the estimate holds, A1 is at +7% to +14%, under the plan's 15% line: **the main run trains at 4,096 from the start** (if Revant and TSAI agree, #891).
- **It is above +27%:** the estimate is low by that factor; A1's upper estimate is scaled by the same factor. Still at or under 15%: 4,096 from the start. Over: **the fallback**, 2,048 then 4,096 (80/20, Revant's method).

## TSAI's rules

| Rule | Status |
|---|---|
| One file per job, every template line filled | Follows |
| One question | Follows: the cost of 4,096 against 2,048 with packed rows |
| One-line command, 1 GPU, no network, outputs to ./out/ | Follows, as dry run 2 |
| Test log | Follows: both arms through the script on CPU |
| Outputs 50 MB or less | Follows: under 1 MB per run |
| One change at a time | Follows: the arms differ only in row length and rows per step (the same positions per step) |
| Seeds | One: a speed measurement, not a quality result; 180 timed steps per arm |
| 49M to 100M parameters | Not met, by choice: the question is about dry run 2's setup and its cost estimate; 176.4M total, 44.2M per token |
| Depends on #890 | The arms need packed rows; #890's branch is merged into #891's branch. Merge #890 first; until then its commits show in #891 |
