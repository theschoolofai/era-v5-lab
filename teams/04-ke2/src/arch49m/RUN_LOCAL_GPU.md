# Design task 4 screen on a local GPU machine

The same screen as the two Kaggle sessions (`teams/04-ke2/jobs/2026-12-01-arch49m-screen.md`): #1098's 49M KE2
model (#1098, fp32), 30M tokens per run, held-out bits per byte at 10M/20M/30M, the fold head, the same public
stand-in text (sha256 `557d6a1f…`). Everything is one script, `local_screen.sh` (the local twin of the Kaggle
launcher). The "Context" section explains where the task comes from and why every choice was made; sections 1 to 7
say which runs to take, how to start them, how to watch them and what to send back.

## Context: read this first (for a person or an agent picking this up)

### Where the task comes from

* **Course:** ERA V5 (The School of AI), Capstone Lab 5, on the Axiom learning site (axiom.theschoolofai.in). Team
  chats are under CAP; Team 4 (KE2) is the group **G4 ("04 KE2")**.
* **TSAI's brief (28 Nov, in G4):** Team 4's design task 4 is *"Architecture discovery at 49M: an n-gram memory on the
  input side (n = 2, 3, 4), attention across earlier layers' outputs, a shared multi-token-prediction block, vocabulary
  dropout rates."* Protocol for every architecture experiment: 49M to 100M parameters, 100M to 500M tokens, the same
  data order, at least 2 seeds, one change at a time; report bits per byte on the same held-out bytes, tokens/s and peak
  memory; "a change that helps bits per byte and costs half the speed is not a win"; write down negative results and
  what the small test cannot tell. Evidence: tables per method and a recommendation with the deciding numbers.
* **Optimizer rule (TSAI, 28 Nov):** Muon on every 2D weight (including head matrices and embedding projections),
  AdamW only on the 1D group, chosen by tensor shape; do not hard-code AdamW; save and restore Muon momentum; report the
  optimizer's share of step time.
* **Assignment:** the team lead (`swatibansal`) gave task 4 and Team 7 restart support to `dattatreyamanjunath`
  (29 and 30 Nov). `subramanyanaik` (design task 3) wants the vocabulary-dropout checkpoints, which is why the
  dropout arms run first and keep their final checkpoints.
* **Deadline:** Wed 2 Dec 2026, **7:00 AM IST**, everything with evidence (PR link, log or file hash). TSAI checks
  from 7:00 AM Wed to 7:00 AM Thu and accepts no new work in that window.

### Why the budget is 30M tokens, not 100M

* TSAI does not fund lab-GPU runs of this size and caps a lab-queue request at 60 minutes (30 Nov; on #1098 and on
  Team 5's #892). For this same 49M model TSAI ruled on #1098: *students use free GPUs (Colab, Kaggle)*; prove it first
  with a screen of **30M tokens**, held-out bpb at 10M/20M/30M, **stop at 20M if more than 0.004 bpb behind**; if it wins
  clearly, bring it back and TSAI decides on a longer run. Task 4 uses exactly that screen.
* The full protocol (9 arms x 2 seeds x 100M tokens) is about 100 T4-hours even with the fast head; it does not fit
  free GPUs before the deadline. Arms that lead go into a follow-up request at the protocol (100M tokens, 2 seeds),
  "proposed, not requested", for TSAI to decide on.

### Repositories

| Repository | What it is | Used for |
|---|---|---|
| `github.com/theschoolofai/era-v5-lab` | the lab repo, branch `main`; team folders `teams/01-…` to `teams/12-…`; PRs go here | everything below lives in it |
| `github.com/dattatreyamanjunath/era-v5-lab` | the owner's fork; branch **`ke2-task4-arch49m`** = upstream `main` + #1098's head + this work | what every session clones |
| same fork, branch `ke2-task4-restart` | Team 7 restart support (Part A), finished: `teams/04-ke2/handoff/kas_v2_restart/` | not needed here |
| `github.com/mukund-23/era-v5-lab`, branch `ke2-units` = PR **#1098** (approved, not merged on 1 Dec) | Team 4's 49M model config `teams/05-architecture/configs/arms/ke2_units/u49m*.yaml` and the free-GPU screen pattern (`teams/04-ke2/src/units/`) | merged into the branch above |
| `github.com/theschoolofai/kronecker-embeddings` | the public KE embedding library | not needed by the trainer |
| `theschoolofai/era-v5-ke2` | Team 4's private repository | not used (not visible to the owner's login) |

Files in the lab repo that matter:

* `teams/05-architecture/harness/train_week2.py` and `week2/*`: **Team 5's trainer and model, imported, never edited.**
  `week2/kas_v2.py` holds `KASHead` (`tok_dropout = 0.05` is the "vocabulary dropout": row dropout on `tok_u`).
* `teams/04-ke2/handoff/kas_v2_fold/kas_fold.py`: Team 4's exact **fold head** (same parameters and `state_dict` as
  `KASHead`, one GEMM instead of a byte gather; TSAI made fold + Team 6's CE the production default on 30 Nov).
* `teams/07-infrastructure/ckpt/`: Team 7's checkpoint store and supervisor (Part A only).
* `teams/03-tokenizer/release/`: the frozen p1536 tokenizer's README; `tokenizer.json` itself is downloaded (6 MB,
  Google Drive link in that README, sha256 `e6b93a93…`, checked by `verify_release.py`).
* `teams/03-tokenizer/harness/build_public_sample.py` (via `teams/04-ke2/src/units/public_text.py`): builds the
  training text from Hugging Face (FineWeb-Edu English + FineWeb-2 for 11 Indic languages and Sanskrit, 200 MB). TSAI
  confirmed this public stand-in as the screen text on #1098 (1 Dec), because TSAI's staged bundle is not shared.
* `teams/05-architecture/heldout_v1/data/heldout_v1.jsonl`: the lab's frozen held-out set (1,059 docs), in the repo.
* `teams/04-ke2/lab5_evidence.md` (#1113): Team 4's evidence list; task 4 is row 4, restart support is row T2.

### What this branch adds (`teams/04-ke2/src/arch49m/`)

| File | Role |
|---|---|
| `arms.py` | the 9 arms; each non-base arm differs from `base` in one field |
| `install.py` | patches Team 5's module globals for one arm (model class, fold head, MTP loss, optimizer timing); **one arm per process** |
| `run_arch.py` | `run_arch.py --arm NAME [--head fold|gather] -- <train_week2.py args>`: one run |
| `ngram.py`, `layer_attn.py`, `shared_mtp.py` | the three new modules |
| `screen_arch.py` | the queue driver: arm:seed runs over GPUs, eval points, kill rule, `screen.json`/`screen.md` |
| `kaggle_screen.sh` | Kaggle launcher (**do not edit**: the running Kaggle sessions execute it and pull before each run) |
| `local_screen.sh` | this machine's launcher |
| `elsewhere.txt` | runs another session has taken (skipped by a default queue; explicit `QUEUE`s ignore it) |

Arms (base = `KASHead` defaults): `base`; `drop00`, `drop10`, `drop20` (vocabulary dropout 0 / 10 / 20%, base is 5%);
`ngram2/3/4` (hashed n-gram table 65,536 x 64 plus a zero-initialised projection added to the input embedding; windows
that leave the row or a document contribute zero); `layerattn` (each block reads a softmax mix of all earlier residual
states, one learned query per layer); `mtp` (one shared dense block, 2 depths predicting t+2 and t+3 through the main
KAS head, weight 0.3, plain loss in evaluation). Model: 6 layers, width 384, 8 routed + 1 shared experts top-2, KAS v2
input and head, p1536 (131,072 ids), Muon 0.006 / AdamW 0.001, WSD, fp32, batch 8 x 1,024. Base has 60,275,617
parameters.

### Decisions already made, and why

* **Fold head for every arm.** Measured on a Kaggle T4 (30 steps of base): fold 2.35 s/step, Team 5's gather head
  3.00 s/step. The planned rule asked for 1.5x before switching; at 3.1 h per run the gather head fits about 7 of the
  9 runs per 12-hour session, the fold head all 9. Cost: base is not bit-comparable with #1098's gather-head A0.
* **Seeds split across two Kaggle accounts:** seed 1234 on the owner's account, seed 1235 on a second account, each with
  an explicit `QUEUE` (all 9 arms, same order: base, drop00, drop10, drop20, ngram3, layerattn, mtp, ngram2, ngram4).
* **Kill rule** compares an arm with base at the same seed in the same output folder; base and the dropout arms are
  exempt (their checkpoints are needed). A machine that runs no base never kills.
* **Colab** was tried: the free tier had no GPU ("No backend with GPU available"). fp16 is not used: Team 5's trainer
  accepts fp32 or bf16 only, T4s have no bf16, and fp16 would break comparability with #1098's fp32 screen.
* **Restart support (Part A) is done:** a SIGKILL restart of Team 5's `kas_v2` trainer under Team 7's supervisor gives
  1 restart (rc -9), loss bits equal 12/12 and all 122 model and optimizer tensors bit-equal; a zeroed-momentum
  negative control fails as it should. Branch `ke2-task4-restart`.

### State on 1 Dec, 18:05 IST

* Kaggle session 1 (owner's account, seed 1234, fold head): version 2 running since about 16:55 IST; `base:1234` and
  `drop00:1234` started at 16:56. Expected run ends: base and drop00 about 19:30, drop10 and drop20 about 22:10, ngram3
  and layerattn about 00:50, ngram2 about 03:30, mtp about 04:30 IST. `ngram4:1234` would start about 03:30 with
  about 1 h of the session left, so the time guard declines it. The session should end about 04:30 IST.
* Kaggle session 2 (second account, seed 1235): submitted about 17:15 IST, then waiting in Kaggle's GPU queue. If it
  started by about 17:30, its runs end about 35 minutes after session 1's; `ngram4:1235` is declined the same way.
* So `ngram4` (both seeds) is the first job for a local GPU machine.
* Per run on a T4: about 2.4 h of training plus about 10 to 15 minutes of held-out evaluation; `mtp` not yet timed on a
  GPU (it scores three heads per step; estimate 3.5 h).

### Safeguards in the code (added 1 Dec, about 18:00 IST)

* **12-hour cap:** on Kaggle, `run_arch.py` declines a run that cannot finish inside 11.75 h of the session (exit 4,
  `not_run_no_time` in `screen.json`; `mtp` is budgeted at 3.6 h, every other arm at 2.75 h), so the queue drains and the
  notebook ends on its own with `/kaggle/working` saved. Off Kaggle (no `kaggle_screen.log`) there is no cap.
* **Slow runs:** a run that did start also gets the trainer's own time limit (`run.max_time_min`) lowered to the
  session time left minus 20 minutes; the trainer then stops itself cleanly (`timed_out` in its summary, the evaluations
  done so far kept), so even a slower-than-expected run cannot push the notebook into Kaggle's cap.
* **Progress:** the driver prints `progress <arm:seed> step N/3663 s/step X Y h left bpb@10M …` every 10 minutes for each
  running run (sessions started after this change; Kaggle session 1 only prints started/complete).

### Rules for anyone continuing this work

* Do not edit Team 5's or Team 7's code; patches go in `teams/04-ke2/src/arch49m/` and apply per process.
* Do not edit `kaggle_screen.sh` while Kaggle sessions run (bash reads it while it runs; every run pulls the branch).
* Do not use the lab GPU queue. Do not change the config, text, token budget or seeds of a queued run: every arm must
  match base in everything but its one change.
* Do not open pull requests to `theschoolofai/era-v5-lab` without the owner's OK. In repo files and PRs: GitHub
  handles, not full names; no personal paths (`<local>/`) and no e-mail addresses; no checkpoints or data files
  (pr-guard rejects them and files over 5 MB).
* Results go back to the owner (section 7), who merges them into `teams/04-ke2/results/arch49m/` and writes
  `teams/04-ke2/arch49m.md` with the table, the recommendation and what the screen cannot tell.

## 1. Which runs this machine takes

The two Kaggle accounts each have 9 runs on 2 T4s (about 12 hours, at Kaggle's 12-hour limit). The run most likely to
be cut off is the last one in each queue. Take them here, from the end of the queues backwards:

| Priority | Runs | Why |
|---|---|---|
| 1 | `ngram4:1234,ngram4:1235` | last in both Kaggle queues: started around 10.5 h in, so cut off at 12 h |
| 2 | `ngram2:1235,mtp:1235` | next to last in the later (seed 1235) session |
| 3 | `ngram2:1234,mtp:1234` | next to last in the first session |

Set `QUEUE` to what this machine can finish by **Wed 2 Dec, 6:00 AM IST** (results are due at 7:00 AM). Per run, on
one GPU: measure it first (step 4). On a Kaggle T4 a run is about 2.6 h (`mtp` is likely slower, about 3.5 h). One run
per GPU at a time; list every GPU in `GPUS`.

If a Kaggle session also finishes one of these runs, both copies are kept and compared; nothing is overwritten.

## 2. What the machine needs

* Linux with an NVIDIA GPU of 16 GB or more (the vocabulary-wide logits of one step take about 4 GB in fp32), a CUDA
  driver, and about 10 GB of free disk.
* Python 3.10 or newer; `git`, `curl`, `sha256sum`; internet access to github.com, huggingface.co and Google Drive (the
  tokenizer).
* A CUDA build of PyTorch (2.11 or newer; the Kaggle runs used 2.11.0+cu130) and:

```bash
python -m venv ~/ke2-venv && source ~/ke2-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # or the CUDA version your driver supports
pip install numpy pyyaml tokenizers pyarrow huggingface_hub
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

The last line must print `True` and the number of GPUs.

## 3. Get the code

```bash
git clone -b ke2-task4-arch49m https://github.com/dattatreyamanjunath/era-v5-lab.git ~/ke2-screen
cd ~/ke2-screen
```

## 4. Inputs (about 2 minutes)

```bash
cd ~/ke2-screen
PREPARE_ONLY=1 OUT=~/ke2-out bash teams/04-ke2/src/arch49m/local_screen.sh
```

It downloads and checks the tokenizer (sha256 `e6b93a93…`, Team 3's release README), builds the training text from
Hugging Face into `/tmp/train_public.jsonl` (200 MB) and prints its sha256. It must be
`557d6a1f988c038fa7bd572dec1048402b8b7c369e1f8dec1321cd5287813c81`, the Kaggle sessions' text; if the script prints a
WARNING instead, stop and tell `dattatreyamanjunath`: the runs would not be comparable.

## 5. Measure the speed (about 10 minutes), then start the runs

```bash
python teams/04-ke2/src/arch49m/screen_arch.py --out ~/ke2-out/timing --gpus 0 --head fold --queue ngram4:1234 \
    --timing-steps 30 --poll-s 10 --train-data /tmp/train_public.jsonl \
    --tokenizer teams/03-tokenizer/release/tokenizer.json
```

It prints `TIMING ngram4:1234 (fold head): X s/step -> Y h per 30M-token run`. With Y, pick `QUEUE` from section 1 (runs
per GPU that end by 6:00 AM IST), then start:

```bash
HEAD=fold OUT=~/ke2-out GPUS=0 QUEUE=ngram4:1234,ngram4:1235 \
    nohup bash teams/04-ke2/src/arch49m/local_screen.sh > ~/ke2-out.log 2>&1 &
```

* `GPUS=0,1` (or `0,1,2,3`) uses more GPUs: each takes the next run in `QUEUE`.
* `HEAD=fold` skips the launcher's own fold-vs-gather timing; every Kaggle run uses the fold head too.
* `nohup … &` keeps it running after you log out. The script pulls the branch before each run.

## 6. Watch it

```bash
tail -f ~/ke2-out.log                       # "started ngram4:1234 on GPU 0", then "ngram4:1234: complete"
cat ~/ke2-out/arch49m/screen.md             # table: bpb at 10M/20M/30M, s/step, tokens/s, peak GB, optimizer share
tail -2 ~/ke2-out/arch49m/ngram4-1234/metrics.jsonl    # the current step of one run
nvidia-smi                                  # both GPUs busy
```

`screen.md` and `screen.json` are rewritten after every change. A held-out evaluation takes several minutes and shows
as no new steps; that is normal.

**If the machine or the script stops**, start the same command again with the same `OUT`: finished runs are skipped,
an interrupted run starts again from step 0 (its old folder is renamed `*.interrupted-<time>`).

## 7. What to send back

When every run in `QUEUE` shows `complete` in `screen.md` (or at 6:00 AM IST, whatever is done):

```bash
cd ~/ke2-out && tar czf ke2-local-results.tgz train_public.sha256 local_screen.log arch49m/screen.json \
    arch49m/screen.md arch49m/*-*/metrics.jsonl arch49m/*-*/manifest.json arch49m/*-*/summary.json \
    arch49m/*-*/arch_arm.json arch49m/*-*/optim_time.jsonl arch49m/*.log
```

Send `ke2-local-results.tgz` (a few MB). No checkpoints: the n-gram and MTP runs do not write them.

## Notes

* Speeds from this machine are not comparable with the T4 rows (another GPU); bits per byte is, since every run is
  fp32 on the same text, data order, config and seed.
* The kill rule (stop at 20M if more than 0.004 behind base) needs base's run in the same output folder; this machine
  runs no base, so its runs always go to 30M.
* Questions: the G4 channel, or the job file `teams/04-ke2/jobs/2026-12-01-arch49m-screen.md`.
