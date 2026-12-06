# R1 rerun with the shape as a variable

The admin (Team 4 channel, 6 Dec): "For the R1 rerun you do not wait for stage shapes. Take the shape as a variable (--set
or the stage list), use any realistic value, and print the values used in your report. TSAI passes the real ones in at
run time."

`src/r1_rerun.py` takes the shape from a stage list, from `--set key=value`, or from both. It prints every value used
before any timer runs, then runs #1329's timers for each stage and writes `r1_rerun.json` and `r1_rerun.md` here.

| Item | Value |
|---|---|
| Code | main 0b72b61b plus 95a555e4. Every file here was written by one run from 95a555e4; `r1_rerun.md` and every log name it |
| Hardware type | one CUDA GPU, 16 GiB. The timers print it as `cuda gpu, 16 GiB` and `CUDA GPU (17 GB VRAM)`, the same card in GiB and in decimal GB |
| torch | 2.14.1+cu130 |
| Production sources | review repo 402885f: `kegram.py` 259c8be8, `lattn.py` 7d32fb36. Both match the pins in `kegram_gate/v5_pin` |
| Byte table | p1536 `raw_table_P32.npz`, as in #1329: file sha256 e19a6cae, content sha256 21072027. The final dictionary's table is not public yet. A KE-gram step's work per token (32 byte positions) does not depend on the number of rows |
| Settings | warm-up 40, timed steps 20, every timer |
| Scope | component forward plus backward; not a model or optimizer step |

## Shape values used

From `stages_used.json`. s4096 is #1329's shape, kept for comparison.

| stage | width | seq_len | rows | layers | lattn_heads | kegram_n | hash_slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| s4096 | 4096 | 4096 | 1 | 24 | 1 | 3 | 0 |
| s8192 | 4096 | 8192 | 1 | 24 | 1 | 3 | 0 |
| w2048_s2048_r4 | 2048 | 2048 | 4 | 16 | 1 | 3 | 0 |

## Results

Times are median ms per forward and backward step. fp32 and bf16 times are reported separately and never added.

**fp32, #1303 timer (`src/bench_arch_step.py`)**

| stage | kegram_g2 | kegram_g3 | production layer attention, deepest block |
|---|---:|---:|---:|
| s4096 | 75.2 | 86.4 | 83.3 |
| s8192 | 123.0 | 139.9 | OOM |
| w2048_s2048_r4 | 48.7 | 56.3 | 54.9 |

**bf16, #1304 timer (`kegram_gate/bench_kegram_step.py`) and #1321 timer (`kegram_gate/bench_lattn_step.py --all-blocks`)**

| stage | KE-gram step | KE-gram peak MiB | layer attention, sum over blocks | deepest block | layer attention peak MiB |
|---|---:|---:|---:|---:|---:|
| s4096 | 66.3 | 2,330 | 1,375.4 | 103.6 | 8,401 |
| s8192 | 99.1 | 3,186 | OOM | | |
| w2048_s2048_r4 | 49.3 | 1,627 | 640.8 | 71.0 | 5,585 |

The bf16 layer attention per block, in ms:

| stage | block 1 | block 6 | block 12 | block 15 | block 18 | block 23 |
|---|---:|---:|---:|---:|---:|---:|
| s4096 | 13.8 | 35.0 | 59.3 | 72.8 | 82.2 | 103.6 |
| w2048_s2048_r4 | 13.1 | 33.9 | 57.8 | 71.0 (deepest) | | |

**OOM at s8192.** On this 16 GiB card, the layer attention at 8,192 tokens does not fit under the 90% cap. The fp32
deepest block and the bf16 all-blocks timer stop with out-of-memory after reaching 12.32 and 12.02 GiB allocated. The
KE-gram timers fit at that length. These are statements about this card, not about the shape: a larger card would time
them.

**s4096 against #1329's provisional numbers** (same card and settings):

| | #1329 | this run |
|---|---:|---:|
| fp32 kegram_g2 / g3 / layer attention | 75.1 / 85.9 / 83.2 | 75.2 / 86.4 / 83.3 |
| bf16 KE-gram step, 1 x 4096 | 66.3 | 66.3 |
| bf16 layer attention sum / block 23 | 1,390.2 / 106.1 | 1,375.4 / 103.6 |
| bf16 layer attention peak MiB | 8,401 | 8,401 |

## How the timers run

- **One process per timer.** A timer that runs out of memory stops only itself, and the next one starts on a clean GPU.
  The fp32 timer runs twice, once with `--components kegram` and once with `--components layer_attention`, so an OOM in
  layer attention does not lose the KE-gram times.
- **Every timer runs through `src/run_capped.py`,** with PyTorch's allocator capped at 90% of the card. Without the cap,
  a shape that does not fit can run from shared system memory instead of failing, many times slower and with nothing in
  the output to say so (#1329). An uncapped first run of this script did exactly that for the fp32 layer attention at
  s8192; that run is not kept. With the cap, such a shape is recorded as OOM. The cap's peak line is kept for every timer,
  in `r1_rerun.md` and `r1_rerun.json`.
- **No local paths.** The logs and JSON show the review checkout as `<review>`, the output folder as `<out>`, and other
  paths relative to the lab root.

## Passing the real shape at run time (from the lab root)

```
python -B teams/04-ke2/src/r1_rerun.py --review-root <review checkout at 402885f> --out <folder> \
    --set width=<W> seq_len=<T> rows=<B> layers=<L> [lattn_heads=1 kegram_n=3 hash_slots=0]
python -B teams/04-ke2/src/r1_rerun.py --review-root <review checkout at 402885f> --out <folder> \
    --stages <stage list .json> [--set key=value ...]      # --set then applies to every stage
```

A stage list is a JSON list of stages, or an object with a `stages` list, as in `stages_used.json`. Keys may also be
spelled `d_model` or `model_width`, `seq` or `sequence_length`, `batch` or `batch_size`, and `n_layer` or `n_layers`.
Unknown keys, a key given twice with different values, values that are not whole numbers, and repeated stage names are
refused. This run used:

```
python -B teams/04-ke2/src/r1_rerun.py --review-root <review> --out teams/04-ke2/results/timing/r1_rerun \
    --stages teams/04-ke2/results/timing/r1_rerun/stages_used.json --warmup 40 --steps 20
```

## Files

- `r1_rerun.md`: the shape values used, the results and the peaks, as written by the run.
- `r1_rerun.json`: the same, with every timer's command, status, result and memory line.
- `<stage>/`: `arch_config.json` (the fp32 timer's config, #1329's format), plus each timer's own JSON (when it finished)
  and log.
- `stages_used.json`: the stage list.
