# Mixture loader proofs (Lab 5 Task 2), 29 Nov 2026

What was run to show that `dataio.mixture` gives Team 5's packed rows (#890), holds the always-on share in every
batch, meets Team 7's loader contract, and resumes exactly, on one machine, across world sizes and across
machines. Usage: `docs/MIXTURE_LOADER.md`.

Git SHA: `d2f9b4e9` (clean checkout). Final runs there: `proofs` pass on synthetic and on sample-v0 with equal and
skewed weights (contract and its CLI; resume same world, 4 -> 2, 2 -> 4; Indic worst batch 0.057 points with
equal weights). Team 7's checks through the real Checkpointer (#1002's scripts) pass on sample-v0: kill and
resume with AdamW and Muon, restore 2 -> 1 and 2 -> 2. Batches are the same as at the earlier SHAs, and the same
on macOS and Linux (logs in the PR's gist).

## Environments

| Where | Machine | Python | numpy | torch |
|---|---|---|---|---|
| Laptop | macOS arm64, CPU | 3.12.14 | 2.5.4 | 2.14.1 |
| Modal | Linux x86_64, 20 CPUs, no GPU | 3.12.16 | 2.5.4 | 2.14.1+cpu |

Data: the sample-v0 shard set (shard-v1, tokenizer p1536), shard-list sha256 `67ccf1ba...e6b6d`, read with
`--fix-lanes general_language` (its manifests say `general_language` for English and Indic) and
`--allow-missing` (it has no code-adjacent shards). Batch 32 rows x 4096. Weights `weights_equal.yaml` (lanes
equal, always-on native Indic 8% split by `indic_share_v1.csv`) and `weights_skewed.yaml`.

## Commands

```bash
cd teams/06-performance && export PYTHONPATH=$PWD
python -m pytest -q correctness/test_mixture_loader.py correctness/test_mixture_determinism.py \
    correctness/test_mixture_cli.py
python -m dataio.mixture --data <sample-v0 shards> --weights equal --fix-lanes general_language --allow-missing \
    --batches 40 same
python -m dataio.mixture --data <sample-v0 shards> --weights equal --fix-lanes general_language --allow-missing \
    --batches 40 proofs                                   # writes <work>/proofs/proofs.json, composition.jsonl
python -m dataio.mixture --data <sample-v0 shards> --weights equal --fix-lanes general_language --allow-missing \
    --seq-len 2048 --rows 32 --shard en-fineweb-edu-train-000000 pieces
python ../05-architecture/lab5/packed_rows/piece_check.py --shard <shards>/en-fineweb-edu-train-000000.bin \
    --byte-table ../04-ke2/results/tables/p1536-s0/raw_table_P32.npz --seq-len 2048 --check <work>/pieces.json
```

Cross-machine check: the same synthetic corpus and config on both machines; the laptop writes the sha256 of
batches 0-19 and its state after batch 8; the Linux machine compares its own batches and resumes from that state.

## Results

| Check | Result |
|---|---|
| Loader tests, laptop | 36 passed |
| Loader tests, Modal Linux | 35 passed, 1 skipped (the read-only cache folder test: root can write it) |
| Full `teams/06-performance` suite, laptop | 596 passed, 0 failed |
| Same config, two processes (`same`) | batches identical; random access = reading in order; 2 and 4 ranks rebuild the same global batch |
| Same config, laptop vs Linux | 20/20 batches identical; same shard-list sha256 and `config_sha256` |
| State saved on the laptop, resumed on Linux | 12/12 batches identical to the laptop's run |
| Team 7's `loader_contract.py` | pass at world 1, 2, 4 and through its CLI (world 8 also passes in the tests) |
| Resume in new processes, at batch 25 of 40 | same world, 4 -> 2 and 2 -> 4: byte-identical to the straight run; state identical on every rank |
| Native Indic 8%, every batch (40 batches) | worst batch 0.057 points off (equal weights), 0.070 (skewed); mean error 0.00001 points; tolerance 0.25 |
| Lanes over the run | code 23.00%, english 22.99%, math 23.03%, science 22.97% (targets 23%); indic 8.00% |
| Packs | each within 1.3 windows of its share of the tokens read |
| Fill | 99.64% of positions are real tokens at 4096 (99.3% at 2048) |
| Team 5's `piece_check.py` (#890 rule from the shard alone) | all pieces match: L 2048 and 4096, English, Hindi, Tamil, code, science, maths shards |
| Training loop (tiny model, checkpoint at step 3, resume) | 6/6 steps bit-identical loss to the run without the stop |
| Speed | 2-5 ms per 32 x 4096 global batch; logging on rank 0 adds 4-6 ms |
| Start-up on the sample | 6.4 s without the index cache, 0.06 s with it (first start 1.0 s; 4.0 s with `verify: full`) |

## Refusals (each checked with its message)

| Case | Message |
|---|---|
| Resume with another seed | `the saved run's config differs from this loader's: seed: 1234 -> 99` |
| Resume with another packing value | `... packing.pool: 16 -> 8` |
| Resume with another weights file | `... the per-pack shares (weights file, split CSV or packs read) changed` |
| Resume on another shard set | `state manifest ... is not this loader's shard list` |
| Resume on code or a config that lays out batches differently | `this loader lays out batch N differently from the saved run` |
| Stage changed before the saved batch | `stages before position N differ from the saved run's` |
| Old-format or edited state | `state: missing [...], unknown [...]` |
| `total_batches` beyond the caps | `total_batches=... exceeds the caps (batch N: source ... at 3 passes ...)` |
| Run reaches a cap | `next()` raises `CapReached` naming it |
| Unknown or missing config key | `config: missing [...], unknown [...]` |
| Unset environment variable in a path | `... uses an environment variable that is not set` |
| Doc without EOS, wrong sizes or sha | `shard ...: <the check that failed>` |
| Second writer on the composition log | `another process (pid@host) writes this log` |

## Index cache, stale or broken

Each case gives the batches of a loader without the cache, or the right error:

| Case | Result |
|---|---|
| Epoch file of the wrong length | rebuilt with a warning (before the fix: the loader never returned) |
| Loader code changed after caching | old files not read, as the key holds the code's sha256 (before: the old doc order was used) |
| Table file cut short, or not a `.npy` | rebuilt with a warning (before: crash) |
| Shard `.bin` rewritten with its mtime put back | checked again: `a document does not end with EOS` (before: not caught) |
| Cache folder not writable | warning, run goes on without it (before: crash) |
| Half-written temp file left over | ignored |

## Limits

- The sample has no code-adjacent shards; that lane was dropped (`--allow-missing`) and the others renormalised.
- `indic_share_v1.csv` is not final (v2 due Wed); the three translated `sangraha-s` packs in the sample are not in
  v1's split and were not read.
- The real Checkpointer restart and the 2 -> 1 world resume are Team 7's runs on the candidate SHA.
- Random access to a batch from a fresh loader replays the plan from batch 0 (about 2 ms per batch); training
  resumes from the state.
