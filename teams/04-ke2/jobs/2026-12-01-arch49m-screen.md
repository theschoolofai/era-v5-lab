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
Config:          teams/05-architecture/configs/arms/ke2_arch/base.yaml = #1098's u49m_screen.yaml (6 layers, width 384,
                 8 routed + 1 shared experts top-2, KAS v2 head and input, p1536, Muon 0.006 / AdamW 0.001, WSD, fp32).
                 Arms: teams/04-ke2/src/arch49m/arms.py.
Inputs:          p1536 tokenizer (sha256 e6b93a93...); byte table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz;
                 training text: Team 3's public stand-in (build_public_sample.py via #1098's public_text.py, 200 MB,
                 29,382 docs, sha256 557d6a1f988c038fa7bd572dec1048402b8b7c369e1f8dec1321cd5287813c81, 0 heldout_v1
                 matches), the text TSAI confirmed for #1098's screen; held-out: heldout_v1 (1,059 docs).
Hardware:        Kaggle, 2 x T4 (16 GB), one run per GPU, fp32 (no bf16 on a T4)
Steps:           3,663 per run (8 x 1,024 x 3,663 = 30.0M tokens), held-out eval at 1,221 / 2,442 / 3,663 (10M/20M/30M)
Kill rule:       a run more than 0.004 bpb behind base (same seed) at 20M stops there: a negative result. Base and the
                 dropout arms are exempt and keep their final checkpoints (design task 3 reuses them).
Seeds:           1234 for every arm, then 1235 in the same order while the session lasts (the brief asks for 2).
Head:            Team 4's fold head (#1069/#1070: exact, same state_dict as KASHead) if a 30-step timing shows it at
                 least 1.5x faster per step than Team 5's gather head; otherwise the gather head. Same head for every arm.
Measures:        val/bpb and the three groups at 10M/20M/30M, tokens/s, bytes/s, peak GPU memory, optimizer share of
                 the step (optim_time.jsonl), final_model_sha256
Expected result: none assumed. A run that stops early is INCOMPLETE_NOT_A_RESULT unless the kill rule stopped it.
Outputs:         /kaggle/working/arch49m: screen.json, screen.md, per run metrics.jsonl, manifest.json, summary.json,
                 arch_arm.json, optim_time.jsonl; checkpoints only for base and dropout arms (not in the PR).
Test log:        teams/04-ke2/jobs/evidence/2026-12-01-arch49m/smoke.log (every arm through the runner on CPU)
```

## Queue (Kaggle session started 1 Dec, about 17:15 IST)

`base, drop00, drop10, drop20, ngram3, layerattn, mtp, ngram2, ngram4` at seed 1234, then the same at 1235. Dropout
first because design task 3 (`subramanyanaik`) waits on those checkpoints.

## Cost

Measured rate: see the timing lines in the session log (filled in below once measured). Estimate before measuring: about
1.7 T4-hours per 30M-token run with the fold head, about 4.3 with the gather head (scaled from Team 5's logged Kaggle T4
run, `teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/A0/metrics.jsonl`, 9.95 s/step at 16,384
positions). Kaggle stops a session at 12 hours, so not every seed-1235 run fits before Wed 2 Dec, 7:00 AM IST; runs not
finished are reported as NOT RUN with their place in the queue.

## What this screen cannot tell

30M tokens against the protocol's 100M to 500M; one or two seeds; fp32 on a T4, not bf16; a public stand-in text, not
TSAI's bundle; one size (49M) and depth (6 layers). An arm that leads goes into a follow-up at the brief's protocol
(100M tokens, seeds 1234 and 1235), proposed for TSAI to decide on, as its #1098 ruling says.
