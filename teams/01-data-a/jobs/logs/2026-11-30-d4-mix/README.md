# D4: a mix applied at read time over unchanged shards, with Team 6's loader (30 Nov 2026)

Evidence for D4 (`mix/mix_design.md`): Team 6's loader (`dataio.mixture`, #991, the loader of the main run) reads the
same shards with two weights files, takes each mix from the shard manifests' fields at read time, reads no validation
shard, enforces the repeat cap, gives the same batches on every run and after a resume, and writes nothing to the
shards; the shards are those of a passing B4 leak check. IDs, counts and hashes only, never text. **Mixes A and B are
illustrative, not a proposal** (choosing the weights is D6, #1046).

## Input

The 38 train and 38 validation shards of the `smoke-corpus-v1-split-all` run (local, not in the repository): sample
v0's 38 packs, about 100 docs per part, 3,824,661 train tokens; the run of the B4 leak-check evidence
(`2026-11-29-b4-leak-check/`, whose `leak_summary.json` is checked here). These are sample v0's packs, so the Indic
lane has 22 packs, `ind-hi-hplt` among them; corpus v1 stages 21 Indic packs (`ind-hi-hplt` is not staged:
`jobs/2026-11-19-first-training/staged_packs_33.json`, and Team 2's `staged_corpus_v1_indic.txt`, #1038). Tokenizer:
G3's frozen p1536 (`e6b93a93…`). Team 6's loader at #991's head `f25bac61` (its batches last changed at `d2f9b4e9`,
which Team 7 accepted). A small input for checking the method, not for rates.

## Commands (from the repository root)

```bash
R=$PWD/out/pipeline/smoke-corpus-v1-split-all/shards; E=$PWD/teams/01-data-a/jobs/logs/2026-11-30-d4-mix
L=$PWD/teams/01-data-a/jobs/logs/2026-11-29-b4-leak-check/leak_summary.json
git fetch https://github.com/theschoolofai/era-v5-lab pull/991/head && git archive f25bac61 teams | tar -x -C <scratch>/pr991
cd <scratch>/pr991/teams/06-performance
PYTHONPATH=$PWD python -I $E/g6_check.py --shards $R --leak-summary $L --batches 15 \
    --weights $E/weights_a.yaml $E/weights_b.yaml --work <scratch>/work --out $E > $E/g6_check.json   # exit 0: all pass
```

`g6_check.py` (sha256 `c1470d47…`) exits 0 only when every acceptance check below passes, and 1 naming the failed ones
(checked: a leak summary that did not pass, with leaking pairs or another validation hash, gives exit 1 and names those
three checks). It builds each config with Team 6's own CLI, with the shard folder as the root and the rest from
`stage1_placeholder.yaml`: 32 rows × 4,096 tokens per batch, seed 1234, caps 3 passes per source and 4 epochs,
`verify: full`. AMD Ryzen 7 6800H, Python 3.12.15, NumPy 2.5.2, PyTorch 2.14.1, 46 s in all.

## Results

All 24 checks pass (`g6_check.json`: `"passed": true`).

| Check | Result |
|---|---|
| The shards are a passing B4 result | the leak summary (sha256 `89fcab01…`) passed with 0 leaking pairs at every level (`doc_id`, `tokens`, `h1`); its train and validation shard-list hashes (`e38ac6e3…`, `755d252a…`) are those of the folder's train and validation manifests |
| The mix comes from manifest fields | for both mixes the loader read all 38 train shards and no validation shard (it selects `split: train`), left nothing out (`notes` empty), and put each pack's tokens (`token_count`) behind its lane's weight: per-pack shares and supply in `header_{a,b}.json` |
| Pinned to the shards | the loader state's `manifest` is `e38ac6e3…` for both mixes: the B4 train hash |
| Lane weights, at read time | over 15 batches (about 1.96M real tokens each), every lane's share is within 0.0018 of its weight (A: code 0.20095 for 0.20; B: code 0.29894 for 0.30); bound checked: 0.005 |
| Indic, 8% of every batch | per batch 7.97% to 8.03% (A), 7.96% to 8.04% (B); bound checked: 0.25 points (Team 6's `proofs` bound). The weights have no `split_csv`, so every Indic pack of these shards is read by its tokens |
| Repeats per source | a config asking for 100,000 batches is refused at start, naming the cap that binds: "source mlfoundations/dclm-baseline-1.0-parquet at 3 passes (pack en-dclm)", at batch 19 (A) and 31 (B). The loader caps 3 passes per source in a run and 4 epochs over all phases (D1 reads the rule as 4 reads: open in `mix_design.md`) |
| Deterministic, and a resume continues exactly | Team 6's `same` check, 15 batches, all five PASS for both: two processes with other Python hash seeds give the same batches; random access gives the batches read in order; 2 and 4 ranks together give the same global batches; a loader resumed from the state saved at batch 7 continues unchanged. Through Team 7's Checkpointer (kill and restart, restore at 2 → 1): Team 7's own runs in #991 |
| Pinned to the mix | `config_sha256` is `66ccf2b2…` (A) and `12b91886…` (B); mix A's saved state loaded by mix B's loader is refused: "the per-pack shares (weights file, split CSV or packs read) changed" |
| `config_sha256` has no paths | a copy of each weights file with other bytes (an added comment) in another folder, built in another work folder, gives the same `config_sha256` (its file sha256 differs) |
| No rewrite | the 458 files of the shard folder are byte-identical before and after (sha256 of the `sha256  name` listing, `3cd571b1…` both times) |

## Files

- `weights_a.yaml`, `weights_b.yaml`: the illustrative mixes, in Team 6's weights format
- `header_a.json`, `header_b.json`: the loader's record of each mix (shard-list hash, `config_sha256`, seed, stages,
  packing, per-pack shares and supply, sources, caps), as its composition log starts with it; `runtime` (cache paths)
  left out
- `g6_check.json`: every check, with its values; `g6_check.py`: the script

## Not in this run

- Corpus-v1: a follow-up, when TSAI posts its manifests and path (the same command on its shard folder, with its
  `leak_summary.json`).
- D6's W1: the one W1 file is D6's (#1046); it is not copied here.
- Training on the batches: Team 5's trainer wiring (#1006).
