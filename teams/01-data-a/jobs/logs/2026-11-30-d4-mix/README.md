# D4: a mix applied at read time over unchanged shards, with Team 6's loader (30 Nov 2026)

Evidence for D4 (`mix/mix_design.md`): Team 6's loader (`dataio.mixture`, #991, the loader of the main run) reads the
same shards with three weights files, takes each mix from the shard manifests' fields at read time, reads no validation
shard, enforces the repeat cap, gives the same batches on every run and after a resume, and writes nothing to the
shards. IDs, counts and hashes only, never text. **Mixes A
and B are illustrative, not a proposal; W1 is D6's predicted best mix (#1046), whose check runs are pending.**

## Input

The 38 train and 38 validation shards of the `smoke-corpus-v1-split-all` run (local, not in the repository): sample
v0's 38 packs, about 100 docs per part, 3,824,661 train tokens; the run of the B4 leak-check evidence
(`2026-11-29-b4-leak-check/`, whose `leak_summary.json` is read here). Tokenizer: G3's frozen p1536 (`e6b93a93…`);
`dataset_version` `corpus-v1`. Team 6's loader at #991's head `f25bac61` (its behaviour last changed at `d2f9b4e9`,
which Team 7 accepted). A small input for checking the method, not for rates.

## Commands (from the repository root)

```bash
R=$PWD/out/pipeline/smoke-corpus-v1-split-all/shards; E=$PWD/teams/01-data-a/jobs/logs/2026-11-30-d4-mix
L=$PWD/teams/01-data-a/jobs/logs/2026-11-29-b4-leak-check/leak_summary.json
git fetch https://github.com/theschoolofai/era-v5-lab pull/991/head && git archive f25bac61 teams | tar -x -C <scratch>/pr991
(cd $R && sha256sum *) > <scratch>/before.sha256
cd <scratch>/pr991/teams/06-performance
PYTHONPATH=$PWD python -I $E/g6_check.py --shards $R --leak-summary $L --batches 20 \
    --weights $E/weights_a.yaml $E/weights_b.yaml $E/weights_w1.yaml --work <scratch>/work --out $E > $E/g6_check.json
# determinism: Team 6's own check (two processes with other hash seeds, random access, 2 and 4 ranks, resume)
for m in a b w1; do echo "== weights_$m.yaml"; PYTHONPATH=$PWD python -m dataio.mixture same --data $R \
    --weights $E/weights_$m.yaml --seq-len 2048 --rows 32 --batches 20 --work <scratch>/same_$m | grep -E '^(PASS|FAIL)'
done > $E/same.txt
(cd $R && sha256sum *) > <scratch>/after.sha256 && cmp <scratch>/before.sha256 <scratch>/after.sha256
```

`g6_check.py` (sha256 `08cf9278…`) builds each loader config with Team 6's own CLI (`python -m dataio.mixture
summary`, 2,048 tokens × 32 rows per batch; everything else from its `stage1_placeholder.yaml`: seed 1234, caps 3 passes
per source and 4 epochs, `verify: full`), then reads 20 global batches per mix. AMD Ryzen 7 6800H, Python 3.12.15,
NumPy 2.5.2, PyTorch 2.14.1, 9 s in all.

## Results

| Check | Result |
|---|---|
| The mix comes from manifest fields | the loader read all 38 train shards and no validation shard (it selects `split: train`), grouped them by `pack_id`, `capability_lane` and `language`, and put each pack's tokens (`token_count`) behind its lane's weight: per-pack weights and supply in `header_{a,b,w1}.json`. No pack or lane was dropped (`notes` empty) |
| Lane weights, at read time | over 20 batches (about 1.3M real tokens each mix), every lane's share of the real tokens is within 0.0023 of its weight: largest gaps A science 0.15179 for 0.15, B science 0.20218 for 0.20, W1 english 0.33335 for 0.335 (`g6_check.json`) |
| Indic, 8% of every batch | per batch 7.83% to 8.24% (A), 7.77% to 8.14% (B), 7.86% to 8.13% (W1); all 22 Indic packs read (the weights here have no `split_csv`; Team 2's v1 CSV lists 15) |
| Repeats per source | a config asking for 100,000 batches is refused at start, naming the cap that binds: "source mlfoundations/dclm-baseline-1.0-parquet at 3 passes (pack en-dclm)", at batch 39 (A), 62 (B), 46 (W1). The loader caps 3 passes per source in a run and 4 epochs over all phases (D1 reads the rule as 4 reads: open in `mix_design.md`) |
| Pinned to the shards and the leak check | the loader state's `manifest` is `e38ac6e3…` for all three mixes: the leak check's train shard-list hash (B4, passed) for the same shards |
| Pinned to the mix | mix A's saved state loaded by mix B's loader is refused: "the per-pack shares (weights file, split CSV or packs read) changed" (`config_sha256` differs) |
| Deterministic, and a resume continues exactly | Team 6's `same` check, 20 batches per mix, PASS on all five for each of the three: two separate processes (other Python hash seeds) give the same batches; a batch read by random access is the one read in order; 2 and 4 ranks together give the same global batches; a loader resumed from the state saved at batch 10 gives batches 10 to 19 unchanged (`same.txt`). Through Team 7's Checkpointer (kill and restart, restore at 2 → 1), Team 7's own runs in #991 |
| No rewrite | the 458 files of the shard folder are byte-identical before and after (one `sha256sum` listing, `3cd571b1…` both times) |

## Files

- `weights_a.yaml`, `weights_b.yaml`: the illustrative mixes; `weights_w1.yaml`: D6's W1 (`mix/weights/W1.yaml` in
  #1046 at `4e1f5188`, sha256 `75758bec…`) with the same six numbers in Team 6's format
- `header_a.json`, `header_b.json`, `header_w1.json`: the loader's record of each mix (shard-list hash,
  `config_sha256`, seed, stages, packing, per-pack weights and supply, sources, caps), as its composition log starts
  with it; `runtime` (cache paths) left out
- `g6_check.json`: the checks above; `g6_check.py`: the script
- `same.txt`: Team 6's determinism check for each weights file

## Not in this run

- Corpus-v1: TSAI posts its manifests and path when the upload is done; the same commands on its shard folder, with
  its `leak_summary.json`.
- Training on the batches: Team 5's trainer wiring (#1006).
