# Mixture loader (G6, Lab 5 Task 2)

`dataio/mixture/` reads shard-v1 shards and gives each training step a batch of full rows in Team 5's packed-row
format (#890), with chosen data held at an exact share of every batch (8% native Indic in this run), caps per
source, and a state that resumes the same data at any world size.

Run every command from `teams/06-performance` with `PYTHONPATH=$PWD`.

## 1. Look at the data

```bash
python -m dataio.mixture --data synthetic --weights skewed                    # batch 0 of synthetic shards
python -m dataio.mixture --data <shard dir> --weights equal --allow-missing  # batch 0 of real shards
python -m dataio.mixture --data <shard dir> --weights equal --allow-missing summary   # shares, caps, sources
```

- `--weights`: `equal`, `skewed` (both in `configs/mixture/`) or a weights file.
- `--allow-missing`: drop packs or lanes the shards lack (listed in the notes); without it they are an error.
- `--fix-lanes general_language`: for the sample-v0 shards, whose manifests say `general_language` for English and
  Indic (the shard spec says `english` / `indic`); the lane is taken from the manifest's `domain`.
- `--seq-len N --rows R`: another batch shape. `--config`: another base config (default `stage1_placeholder.yaml`).
- `--work DIR`: where the resolved config, cache and outputs go (default: one reused folder per set of arguments).

## 2. Check it

```bash
python -m dataio.mixture --data <shards> --weights equal --allow-missing same     # determinism, PASS / FAIL
python -m dataio.mixture --data <shards> --weights equal --allow-missing proofs   # contract, resume, shares
python -m dataio.mixture --data <shards> --weights equal --allow-missing --seq-len 2048 --rows 32 \
    --shard en-fineweb-edu-train-000000 pieces                                     # pieces for Team 5's check
python ../05-architecture/lab5/packed_rows/piece_check.py --shard <shards>/en-fineweb-edu-train-000000.bin \
    --byte-table ../04-ke2/results/tables/p1536-s0/raw_table_P32.npz --seq-len 2048 --check <work>/pieces.json
```

| Command | Checks | Output |
|---|---|---|
| `same` | two processes (other hash seeds) give the same batches; random access = reading in order; 2 and 4 ranks rebuild the same global batch; resume at batch N/2 continues the same | one PASS / FAIL line each |
| `proofs` | Team 7's `loader_contract.py` (its CLI and world 1, 2, 4); resume in new processes at the same world and 4 -> 2, 2 -> 4; every always-on entry within 0.25 points of its share in every batch | `<work>/proofs/proofs.json`, `composition.jsonl` |
| `pieces` + `piece_check.py` | every piece of a shard's docs matches the #890 rule built from the shard alone | `document N: matches` per doc |

Team 7's contract on its own: `G6_MIXTURE_CONFIG=<config.yaml> python ../07-infrastructure/ckpt/loader_contract.py
--factory dataio.mixture:make_loader`.

Always-on share per batch, from any composition log:

```python
import json
lines = [json.loads(x) for x in open("<work>/proofs/composition.jsonl")]
for x in lines[1:]:                                           # line 0 is the header
    for name, v in x["always_on"].items():
        print(x["batch"], name, f"{v['share']:.4%} (target {v['target']:.2%})")
```

A row as text (the tokenizer is not needed: Team 4's byte table holds each token's bytes):

```python
import numpy as np
from dataio.mixture import MixtureLoader, fields
loader = MixtureLoader("<work>/config.yaml")
f = fields(loader.global_batch(0))
t = np.load("../04-ke2/results/tables/p1536-s0/raw_table_P32.npz")
text = b"".join(t["bytes"][i, :t["lengths"][i]].tobytes() for i in f["targets"][0].tolist() if i >= 0)
print(text.decode("utf8", "replace")[:500])
```

## 3. Use it in training

```python
from dataio.mixture import MixtureLoader, fields

loader = MixtureLoader(config_path, dp_rank=dp_rank, dp_world=dp_world)   # the data-parallel rank and world
if resuming:
    loader.load_state_dict(checkpoint["loader"])        # refuses a state it cannot continue exactly
for step in range(steps):
    f = fields(loader.next())                          # this rank's rows of the next global batch
    # f["input_ids"], f["targets"], f["byte_lengths"]: int64 [rows, L]; f["doc_ids"], f["pos_ids"]: int32
    mask = causal & (f["doc_ids"][:, :, None] == f["doc_ids"][:, None, :])  # a piece sees only itself
    logits = model(f["input_ids"], pos_ids=f["pos_ids"], mask=mask)        # positions restart per piece
    loss_sum = F.cross_entropy(logits.flatten(0, 1), f["targets"].flatten(), ignore_index=-100, reduction="sum")
    bits_per_byte = loss_sum / (math.log(2) * f["byte_lengths"].sum())   # padding and EOS carry 0 bytes
    ...
    if checkpoint_now:
        save({"model": ..., "optimizer": ..., "loader": loader.state_dict()})   # about 1 KB of JSON
```

- One row is several pieces end to end; a piece is a window of at most L targets of one document. Its first input
  is BOS (130725) at a document start, else the token before the window; EOS is the document's last target
  (byte length 0). The rest of a row is padding: input PAD, target -100, bytes 0, doc_id 0, pos_id 0.
- Pass the data-parallel rank and world, not the global rank: every GPU of one model replica gets the same rows.
  The rows of a batch must divide by the world size.
- `state_dict()` is the same on every rank (one global ledger); a resume at another world size continues the same
  global batch. The trainer must give the Checkpointer the loader (or forward next / add_skip / state_dict /
  load_state_dict / manifest to it).
- Composition log: `MixtureLoader(cfg, ..., log_path=...)` on one process only (the global rank 0).

## 4. Config

`configs/mixture/stage1_placeholder.yaml` is the full example; every key is required (no defaults in code) and an
unknown key is refused.

| Section | Keys | Changes the batches |
|---|---|---|
| `seed` | | yes |
| `shards` | `roots`, `split`, `tokenizer_sha256`, `eos_id`, `bos_id`, `pad_id`, `verify` (`size` / `full`), `missing` (`error` / `renormalise`) | ids yes; the rest select and check |
| `stages` | `[{from_batch, seq_len, rows}]`; a later stage may be added on resume | yes |
| `weights` | `{file: ...}` or inline `{lanes, always_on}` | yes |
| `byte_table` | Team 4's raw byte table (bytes per token id) | yes (byte_lengths) |
| `packing` | `pool`, `always_on: {min_windows, max_windows, span_batches, max_wait_batches}` | yes |
| `runtime` | `snapshot_every`, `max_open_shards`, `resume_check_batches`, `index_cache_dir` | no |
| `caps` | `max_source_passes`, `max_dataset_epochs`, `prior_epochs` (optional) | the stop point |
| `sources_file`, `total_batches` | optional | no |

Weights file:

```yaml
lanes: {code: 1, code-adjacent: 1, english: 1, math: 1, science: 1}   # the rest of each batch, by weight
always_on:                                   # held at this share of EVERY batch's real tokens; 0, 1 or more entries
  - name: indic
    select: {lane: indic}                    # or {language: es} or {packs: [math-finemath, math-megamath]}
    share: 0.08
    split_csv: ../../../02-data-b/mix/indic_share_v1.csv    # optional: split by language inside the entry
```

Packing values and special ids are part of `config_sha256`, so a saved run resumes only with the same values;
`runtime` values can change at any time. `index_cache_dir` (a folder shared by the ranks of a node) makes the
shard checks, document tables and epoch orders a one-time cost: start-up on the 41 sample shards goes from about
6 s to 0.05 s.

## 5. When something is wrong

| Situation | What the loader does |
|---|---|
| Resume with another seed, weights or packing value | `ValueError: the saved run's config differs from this loader's: seed: 1234 -> 99` (names each change) |
| Resume on another shard set | `ValueError: state manifest ... is not this loader's shard list ...` |
| Resume on code, libraries or a config that lay batches out differently | `ValueError: this loader lays out batch N differently from the saved run ...` |
| Resume with a stage changed before the saved batch | `ValueError: stages before position N differ from the saved run's` |
| An old-format or edited state | `ValueError: state: missing [...], unknown [...]` or the layout error |
| `total_batches` beyond the caps | `ValueError: total_batches=... exceeds the caps (batch N: source ... at 3 passes (pack ...))` |
| A run reaches its caps | `next()` raises `CapReached` naming the cap |
| A typo or a missing key in the config | `ValueError: config: missing [...], unknown [...]` |
| An unset environment variable in a path | `ValueError: shards.roots: '$X/...' uses an environment variable that is not set` |
| A pack or lane in the weights but not in the shards | `ValueError: lane ...: no pack in the shard set` (unless `missing: renormalise`) |
| A shard whose doc does not end with EOS, wrong sizes, wrong sha (with `verify: full`) | `ValueError: shard ...: <the check that failed>` |
| A second process writing the same composition log | `ValueError: ... another process (pid@host) writes this log` |
| World size that does not divide the rows | `AssertionError` (Team 7's contract skips such a world size) |

## 6. Files

- Composition log (JSONL): a header line (no `batch` key: manifest, config, weights, caps, sources), then one line
  per batch: tokens and bytes per pack, lane, language, docs, pieces, padding, always-on share vs target, passes
  per pack and source, the batch's sha256. Reopened on a resume, it skips batches already written and cuts a
  half-written last line.
- Index cache: `verified/` (one marker per checked shard), `tables/` and `epochs/` (`.npy`, memory-mapped). Every
  key includes the sha256 of the loader's code and the numpy version, so files from other code are never read. A
  marker is tied to the shard file's path, size, mtime, ctime and inode, so any rewrite is checked again. A cached
  file that is unreadable or has the wrong shape or sums is rebuilt, with a warning. A folder that cannot be
  written gives a warning and the run goes on without the cache; the batches are the same either way. Old files
  are not deleted; the folder can be removed at any time.

## 7. Tests

`correctness/test_mixture_loader.py`, `test_mixture_determinism.py`, `test_mixture_cli.py` (synthetic shards, CPU,
about 10 s). Random access to a batch from a fresh loader replays the plan from batch 0 (about 2 ms per batch);
training resumes from the state and does not replay.
