# Team 09-evaluation

Put your work in a **topic folder**: `teams/09-evaluation/<topic>/<file>`, for example `teams/09-evaluation/harness/run.py`.
Team documents named in the week plan (for example `benchmarks_v1.md`) may sit directly in the team folder. The team lead decides the topic names. Do not make personal folders. Do not make new folders under `teams/`.
Open a pull request; the lead reviews and merges it. The pr-guard check must pass.

## Stage values (TSAI's rule, 6 Dec)

Every stage value (steps, rows, sequence length, batch, ...) is a config or command-line value, with no default fixed in
the code. Code and tests must run for any value, and every report says which values it used. In Team 9's code:

| Tool | Value | Where it comes from |
|---|---|---|
| `val_bpb.py`, `verify_bpb_scorer.py`, `lm_eval_lab.py`, `minibench_lab.py`, `minibench_gguf.py`, `in_run_eval/lab_factory.py` | sequence length | the run's model config (`block_size`) |
| `in_run_eval.py` | window, batch | `window=` and `batch=` (`--window`, `--batch`): required, no default. Every row records `inrun/window` and `inrun/batch` |
| `harness_lab/tokenizer_units.py` | window | `--window`: required to measure or write a segmentation; `--check-segmentation` takes it from the file |
| `harness_lab/heldout_lengths.py` | lengths to count | `--lengths`: required |
| `val_bpb.py` | reference step | `--reference-step`: required with `--reference-metrics` |
| `val_bpb.py`, `minibench_lab.py`, `rollout_scorer.py` | scoring batch | `--max-batch-tokens`. Without it: Team 5's `EVAL_BATCH_TOKENS` (4096) or `block_size`, whichever is larger, so a full window always fits |

Kept as they are, because they are not stage values:
- Eval settings: `lm_eval_lab.py --max-batch-tokens` 16384 (a longer row gets a pass of its own), the watcher's
  `--every`, timeouts and retries, the in-run 540 s budget, and the item counts, shots and seeds in the eval yaml files.
- `run_lab_ckpt.py --steps` 200 for `--scorer smoke`: the step count of Team 7's restore test, a CPU pipeline test.
- Scripts and logs under `results/`: records of finished runs.
