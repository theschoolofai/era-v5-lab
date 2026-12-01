# Design task 4 screen on a local GPU machine

The same screen as the two Kaggle sessions (`teams/04-ke2/jobs/2026-12-01-arch49m-screen.md`): Mukund's 49M KE2
model (#1098, fp32), 30M tokens per run, held-out bits per byte at 10M/20M/30M, the fold head, the same public
stand-in text (sha256 `557d6a1f…`). Everything is one script, `local_screen.sh` (the local twin of the Kaggle launcher); this page says which runs to take, how to start them, how
to watch them and what to send back.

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
WARNING instead, stop and tell Dattatreya: the runs would not be comparable.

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
