# Design task 4: architecture discovery at 49M, free-GPU screen

FREE GPU (Kaggle), NOT A LAB-QUEUE REQUEST. TSAI does not fund runs of this size and caps a lab-queue request at 60
minutes (30 Nov, #1098 and Team 5's #892); TSAI's ruling on #1098 sets the screen used here for this 49M model.

```text
Team:            04-ke2
Owner:           dattatreyamanjunath
Lead approval:   swatibansal assigned design task 4 in G4 (29 and 30 Nov)
Question:        At 49M, on the KE2/KAS v2 model, does any of these, one change at a time, lower heldout_v1 bits per
                 byte against base without costing half the speed: vocabulary dropout 0 / 10 / 20% (base 5%), an n-gram
                 memory on the input side (n = 2, 3, 4), attention across earlier layers' outputs, a shared MTP block?
Script:          teams/04-ke2/src/arch49m/screen_arch.py (one process per run: run_arch.py, which runs Team 5's
                 train_week2.py unchanged with the arm's patch installed); launcher kaggle_screen.sh
Command:         !git clone -q -b ke2-task4-arch49m https://github.com/dattatreyamanjunath/era-v5-lab.git /tmp/repo
                 && bash /tmp/repo/teams/04-ke2/src/arch49m/kaggle_screen.sh
Config:          teams/05-architecture/configs/arms/ke2_arch49m/base.yaml = #1098's u49m_screen.yaml (6 layers, width 384,
                 8 routed + 1 shared experts top-2, KAS v2 head and input, p1536, Muon 0.006 / AdamW 0.001, WSD, fp32).
                 Arms: teams/04-ke2/src/arch49m/arms.py.
Inputs:          p1536 tokenizer (sha256 e6b93a93...); byte table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz;
                 training text: Team 3's public stand-in (build_public_sample.py via #1098's public_text.py, 200 MB,
                 29,382 docs, sha256 557d6a1f988c038fa7bd572dec1048402b8b7c369e1f8dec1321cd5287813c81, 0 heldout_v1
                 matches), the text TSAI confirmed for #1098's screen; held-out: heldout_v1 (1,059 docs).
Hardware:        two Kaggle sessions, 2 x T4 (16 GB) each, one run per GPU, fp32 (no bf16 on a T4)
Steps:           3,663 per run (8 x 1,024 x 3,663 = 30.0M tokens), held-out eval at 1,221 / 2,442 / 3,663 (10M/20M/30M)
Kill rule:       a run more than 0.004 bpb behind base (same seed) at 20M stops there: a negative result. Base and the
                 dropout arms are exempt and keep their final checkpoints (design task 3 reuses them).
Seeds:           1234 (every arm, first session) and 1235 (every arm, second session); the brief asks for 2.
Head:            Team 4's fold head (#1069/#1070: exact, same state_dict as KASHead) for every arm. Measured on the
                 Kaggle T4s, 30 steps of base: fold 2.35 s/step, gather 3.00 s/step (1.28x). The planned rule was
                 "fold only if 1.5x faster"; at 3.1 h per run the gather head fits about 7 of the 9 runs per session
                 before 7:00 AM, the fold head all 9, so the fold head is used.
Measures:        val/bpb and the three groups at 10M/20M/30M, tokens/s, bytes/s, peak GPU memory, optimizer share of
                 the step (optim_time.jsonl), final_model_sha256
Expected result: none assumed. A run that stops early is INCOMPLETE_NOT_A_RESULT unless the kill rule stopped it.
Outputs:         /kaggle/working/arch49m: screen.json, screen.md, per run metrics.jsonl, manifest.json, summary.json,
                 arch_arm.json, optim_time.jsonl; checkpoints only for base and dropout arms (not in the PR).
Test log:        teams/04-ke2/jobs/evidence/2026-12-01-arch49m/smoke.log (every arm through the runner on CPU)
```

## Queue

Order in each session: `base, drop00, drop10, drop20, ngram3, layerattn, mtp, ngram2, ngram4` (dropout first: design
task 3, `subramanyanaik`, waits on those checkpoints).

* Session 1, seed 1234: Kaggle notebook version 2, started 1 Dec about 16:55 IST (version 1, started 16:42 with the
  timing, was cancelled to switch to the fold head).
* Session 2, seed 1235: a second Kaggle account, the same launcher with `QUEUE` set to the nine seed-1235 runs.

## Cost

Measured (Kaggle T4, fp32, 30 steps of base, median from step 21): fold head 2.35 s/step, so 2.4 h per 30M-token run;
gather head 3.00 s/step, 3.1 h. Nine runs on two T4s: about 11 h per session, plus three held-out evaluations per run.
The estimate before measuring (1.7 h fold, 4.3 h gather, scaled from Team 5's logged Kaggle T4 run) was low for the fold
head and high for the gather head. Kaggle stops a session at 12 hours; runs not finished by Wed 2 Dec, 7:00 AM IST are
reported as NOT RUN with their place in the queue.

## What this screen cannot tell

30M tokens against the protocol's 100M to 500M; one or two seeds; fp32 on a T4, not bf16; a public stand-in text, not
TSAI's bundle; one size (49M) and depth (6 layers). An arm that leads goes into a follow-up at the brief's protocol
(100M tokens, seeds 1234 and 1235), proposed for TSAI to decide on, as its #1098 ruling says.
