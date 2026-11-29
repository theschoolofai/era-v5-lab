# Task 2: bits per byte on the validation shards, per pack and lane

Team 9, Lab 5. Owner: Sagar A Doshi, with Raghav Tayal (design 4, metric_v1, [#971](https://github.com/theschoolofai/era-v5-lab/pull/971)).
Status: draft. The scorer and its checks are done; the real numbers wait for the dry run 2 step 1,221 weights and for
the corpus-v1 validation shards.

## What it measures

metric_v1 (#971), as Rahul set it for task 2 in G9 on 28 Nov:

- **Bits** = the sum of −log2 p over every text token. BOS starts each document, the EOS is not scored, no context
  crosses documents, and long documents use Team 5's token windows of `block_size` tokens (`bpb@tokwin`).
- **Bytes** = the UTF-8 bytes of the text as stored, before the tokenizer's normalizer. In Team 1's B4 shards that is
  `n_raw_bytes`, not `n_bytes`.
- **Pack score** = pooled bits ÷ pooled bytes. **Lane score** = pooled over the lane's packs (main), with the
  unweighted mean of its pack scores beside it.
- Every score is reported with its bits, bytes, scored tokens and the hashes of the files it came from.

The scoring itself is Team 5's own code: `week2/data.py` `DocumentWindows` and `week2/evaluation.py` `evaluate`, the
path that gave dry run 2's `val/bpb` 2.0561. `val_bpb.py` only feeds it text or shard tokens and adds the totals.

## Files

| File | What it does |
|---|---|
| `val_bpb.py` | The scorer. `--packs` scores the held-out parquet parts of the sample packs; `--shards` scores B4 validation shards (their own tokens, over `n_raw_bytes`); `--jsonl` + `--sources` scores `heldout_v1` per slice and, with `--reference-metrics`, compares each slice with a run's `metrics.jsonl`. Writes `val_bpb.json` and `val_bpb.md` |
| `compare_runs.py` | Compares two runs pack by pack and lane by lane: docs, bytes, tokens, bits per byte and the differences (text vs shards: coverage and score) |
| `verify_heldout.py` | Checks the 38 held-out parts against the sample-v0 manifest: file size, sha256, rows, UTF-8 bytes of `text` |
| `check_test_pack.py` | Checks B4 shard files: manifest and file hashes, `.bin` header, index, `docs.parquet` columns, EOS, and (with the tokenizer) that decoded tokens give `n_bytes` |
| `tests/test_val_bpb.py` | 5 tests, no download or GPU needed: text and shard paths give identical bits on identical tokens, shard mode divides by `n_raw_bytes`, wrong `n_bytes` is refused, lane arithmetic, input discovery |
| `results/`, `logs/` | The runs below |

## How to run

Inputs: a lab checkout (Team 5's harness, the byte table, the pack table), the frozen p1536 `tokenizer.json`
(`e6b93a93…`, download line in `teams/03-tokenizer/release/README.md`), and the run's `manifest.json`
(dry run 2: `teams/05-architecture/results/dryrun2-1234/` in [#869](https://github.com/theschoolofai/era-v5-lab/pull/869)).

```bash
# held-out parts of the 38 sample packs: check, then score
python verify_heldout.py heldout_v0 --manifest <repo>/teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json
python val_bpb.py --packs heldout_v0 --model-config dryrun2/manifest.json --tokenizer tokenizer.json \
  --checkpoint <checkpoint.pt> --weights-sha256 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47 \
  --device cuda --out out_dryrun2_packs

# reference check: heldout_v1 against dry run 2's step 1,221 row
python val_bpb.py --jsonl <repo>/teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
  --sources <repo>/teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
  --reference-metrics dryrun2/metrics.jsonl --reference-step 1221 \
  --model-config dryrun2/manifest.json --tokenizer tokenizer.json --checkpoint <checkpoint.pt> --device cuda --out out_reference

# B4 validation shards, then the comparison with the text run
python check_test_pack.py <shard folder> --tokenizer tokenizer.json
python val_bpb.py --shards <shard folder> --model-config dryrun2/manifest.json --tokenizer tokenizer.json \
  --checkpoint <checkpoint.pt> --device cuda --out out_dryrun2_shards
python compare_runs.py out_dryrun2_packs/val_bpb.json out_dryrun2_shards/val_bpb.json \
  --label-a "raw text" --label-b "B4 shards" --out compare_text_vs_shards
```

Add `--repo <lab checkout>` when the scripts run from outside the repo. `--random-init` (instead of `--checkpoint`)
and `--max-docs-per-pack N` are for plumbing tests only; their bits per byte mean nothing and the outputs say so.
On CUDA the scorer runs under bf16 autocast, as `train_week2.py` does; on CPU in float32.

## Checks done (29 Nov, random weights)

Random weights check everything except the bits: the counts depend only on the text, the tokenizer and the windows.

| Check | Compared with | Result | Evidence |
|---|---|---|---|
| The 38 held-out parts of sample v0 are the right files | sample-v0 manifest (`7fd647c8…`) | All 38 match on size, sha256, rows and text bytes: 14,459 docs, 58,423,619 bytes | `logs/verify_heldout.log` |
| B4 test pack 1 (`ind-kn-sangraha-v`, `en-dclm`) and 2 (`ind-bn-fw2`, `ind-hi-indiccorp`) | their manifests and the p1536 tokenizer | All checks pass, including decoded tokens = `n_bytes` (87/87, 95/95, 94/94, 99/99 docs) | `logs/check_test_pack_1.log`, `logs/check_test_pack_2.log` |
| All 38 packs scored, every doc and byte counted | sample-v0 manifest | Docs and bytes match on every pack: 14,459 docs, 58,423,619 bytes, 12,504,547 scored tokens | `results/2026-11-29_packs_random_gpu/` |
| `heldout_v1` is tokenized and windowed as in dry run 2 | dry run 2 `metrics.jsonl`, step 1,221 (#869, `2b764501…`) | Scored tokens and bytes match on all 15 slices and in total: 549,042 tokens, 3,775,551 bytes | `results/2026-11-29_heldout_v1_counts/` |
| Shard mode uses `n_raw_bytes` | `check_test_pack.py` on test pack 2 | bn 633,270 bytes and 73,957 tokens, hi 61,020 bytes and 7,038 tokens (`n_raw_bytes`, `n_tokens` − 1) | `results/2026-11-29_shards_testpack2_random_gpu/` |
| Text path and shard path agree | the same tokens both ways | Identical bits per pack | `tests/test_val_bpb.py`, `logs/pytest.log` |

## Cost per checkpoint

| Hardware | Scored tokens/s | 38 sample packs (12.5M tokens) | `heldout_v1` (549,042 tokens) |
|---|---:|---:|---:|
| RTX 4060 Ti 16 GB, bf16 autocast | 12,005 | 17.4 min (measured) | 45 s (measured) |
| CPU, float32 (Windows PC) | 612 | about 5.7 h (from the rate) | about 15 min (from the rate) |

Model: dry run 2's T2 (8 layers, width 512, 16 experts + 1 shared, top-2, KAS v2 head), `block_size` 2048.
The CPU rate is from the 2-docs-per-pack run (`results/2026-11-29_packs_random_cpu_2docs/`).

## Findings

1. **The byte field matters, in both directions.** On B4 test pack 2, `n_bytes` (normalized) differs from
   `n_raw_bytes` (stored) in 94 of 94 Bengali docs (−2.3%: 633,270 → 618,411) and 16 of 99 Hindi docs (+0.2%:
   61,020 → 61,128). Dividing by `n_bytes` would make Bengali look 2.3% worse. The first B4 README named `n_bytes` as
   the denominator; Smita corrected it to `n_raw_bytes` (the repo docs say so since #952). This scorer reads
   `n_raw_bytes` and checks that the tokens add up to `n_bytes`.
2. **Coverage: cleaning drops documents.** `ind-kn-sangraha-v` has 89 docs in the raw held-out part and 87 in B4
   test pack 1 (its quality report: 87 after cleaning). The pack-by-pack count follows with the B4 full set.
3. **Random weights are not uniform.** With random weights the KAS v2 head gives 11.5 to 16.5 bits per token
   (code highest, Hindi lowest), not log2(131,072) = 17. A plumbing test should expect that range, not 17.

## Still needed by Wed 2

- **The step 1,221 weights (TSAI).** Then: the `heldout_v1` check against 2.0561, slice by slice, with every
  difference written down (dry run 2 was scored in bf16 on another GPU, so small differences in the last decimals are
  expected and will be recorded); then the real table for the 38 packs and 6 lanes.
- **The B4 full held-out set as shards (Smita, asked 29 Nov).** Then: `--shards` and `compare_runs.py` against the text
  run, for coverage and score differences per pack.
- **The corpus-v1 validation shards (TSAI's production run, after the dedup fix in issue #986).** Then: the final rerun.
