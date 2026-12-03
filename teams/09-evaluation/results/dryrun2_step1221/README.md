# Dry run 2, step 1,221: Gate A recheck and Tier A/B

Team 9, Lab 5. TSAI (G9, 3 Dec): Team 9 may use the dry run 2 checkpoint "to recheck Gate A (#1171) and fill the open
rows that need a trained model". This folder covers the Gate A recheck and the Tier A/B scores of the trained model
(evidence row L7, our checkpoint's row in the peer table). Step 0 of the same run is in [`../step0_dryrun2`](../step0_dryrun2) (#1249).

**Results:** Gate A recheck **PASS**: Team 9's scorer gives pooled 2.056005 on `heldout_v1`, the trainer logged 2.056087
(−0.000081, limit ±0.001); every group inside its limit, all 15 slices within 0.000205, token and byte counts equal. So `early_quality`
stays **go** on the real weights ([`../go_no_go_holds.md`](../go_no_go_holds.md), "What turns a go into a hold").
Tier A pooled 25.26 on 970 items, at chance, as expected after 8,365,665 real training tokens.

## The checkpoint

TSAI's shared files for run `dryrun2-1234` (1,221 steps, status COMPLETED), checked before any scoring:

| Check | Result |
|---|---|
| `sha256.txt` | `checkpoint.pt` `03378a4e11c21182…`, `manifest.json` `b9a9baa4b648add6…`, `summary.json` `be354857da34af35…`: all OK |
| Weights | Team 5's `model_hash` of the loaded `state["model"]` equals `summary.json` `final_model_sha256` `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47`; both scorers refuse to score otherwise |
| `manifest.json` vs [`../../../05-architecture/results/dryrun2-1234/manifest.json`](../../../05-architecture/results/dryrun2-1234/manifest.json) | equal except `gpu` and `team7_checkpoint.store` (redacted in the repo copy) |
| Code | Team 5 code at `85b4f529`, the commit whose files match dry run 2's source hashes (#1249); `run_lab_ckpt.py` checks this again ("run manifest check ok") |

The checkpoint is not committed (1.46 GB; TSAI's links end on 9 Dec).

## Gate A recheck (#1171)

`val_bpb.py` (#1051) on `heldout_v1`, reference mode against the run's own `metrics.jsonl` at step 1,221. Limits as in
#1171: pooled ±0.001, three-group mean and each group ±0.002, scored tokens and bytes equal. Files:
[`gateA/val_bpb.md`](gateA/val_bpb.md), [`gateA/val_bpb.json`](gateA/val_bpb.json), log [`logs/gateA.log`](logs/gateA.log).

| Row | Team 9 scorer (CPU, fp32) | Trainer (GPU, bf16) | Difference | Limit |
|---|---:|---:|---:|---:|
| pooled | 2.056005 | 2.056087 | −0.000081 | ±0.001 |
| three-group mean | 2.377746 | 2.377783 | −0.000037 | ±0.002 |
| English | 1.768646 | 1.768698 | −0.000052 | ±0.002 |
| code | 3.407382 | 3.407342 | +0.000041 | ±0.002 |
| Indic mean | 1.957210 | 1.957311 | −0.000101 | ±0.002 |

All 15 slices within 0.000205 of the trainer; 549,042 scored tokens and 3,775,551 bytes, equal on every row; 0 of 1,059
documents not NFC. **Verdict: PASS.**

## Tier A (freeze set)

`run_lab_ckpt.py --team5-run` with `lm_eval_lab:team5` (#827), model `lab:dryrun2-1234`, step 1,221. 7 of 7 output checks
ok; `GUARD pooled freeze-set accuracy 25.26 on 970 items, complete True, below the 22.2 floor False`. File
[`tierA.json`](tierA.json), log [`logs/tierA.log`](logs/tierA.log).

| Task | Step 1,221 | ± | Items | Step 0 (#1249) |
|---|---:|---:|---:|---:|
| `mmlu` | 26.14 | 1.85 | 570 | 25.79 |
| `milu_Hindi` | 23.0 | 4.23 | 100 | 21.0 |
| `milu_Telugu` | 21.0 | 4.09 | 100 | 26.0 |
| `milu_Tamil` | 25.0 | 4.35 | 100 | 23.0 |
| `milu_Bengali` | 27.0 | 4.46 | 100 | 24.0 |
| Pooled | 25.26 | | 970 | 24.85 |

Every score is inside its chance band of [`../../eval_schedule.md`](../../eval_schedule.md) 5.2, as at step 0. For
context: dry run 2 trained 1,221 steps on 8,365,665 real tokens (Team 5's gate output,
[`../go_no_go_holds.md`](../go_no_go_holds.md)); its logged held-out bpb is 2.1607 at step 0 and 2.0561 at step 1,221
(`metrics.jsonl`; the logged values move between evals, e.g. 2.311 at step 1,150). The scorer itself is checked by the
Gate A recheck above and by #1249, not by these scores.

## Tier B (diagnostic, not cleared for contamination)

7 of 7 output checks ok, 11 records. File [`tierB.json`](tierB.json), log [`logs/tierB.log`](logs/tierB.log).

| Task | Metric | Step 1,221 | ± | Items | Step 0 (#1249) | Chance |
|---|---|---:|---:|---:|---:|---:|
| `arc_challenge` | acc_norm | 21.8 | 1.85 | 500 | 25.2 | 25 |
| `hellaswag` | acc_norm | 28.25 | 2.25 | 400 | 27.25 | 25 |
| `leaderboard_mmlu_pro` | acc | 10.33 | 1.76 | 300 | 9.0 | 10 |
| `belebele_hin_Deva` | acc | 17.0 | 3.78 | 100 | 17.0 | 25 |
| `belebele_tel_Telu` | acc | 22.0 | 4.16 | 100 | 16.0 | 25 |
| `belebele_tam_Taml` | acc | 20.0 | 4.02 | 100 | 20.0 | 25 |

All near chance; reported with the label, they do not pick or block (`benchmarks_v1.md` decision 7). HellaSwag is
internal only (decision 8, #909), as in #1249.

## Commands

From a worktree at `85b4f529` (dry run 2's Team 5 code) with `teams/09-evaluation/harness_lab` and
`teams/09-evaluation/val_bpb` from `main` (`ba7a8704`); `$M` is dry run 2's `metrics.jsonl` from `main`
(`teams/05-architecture/results/dryrun2-1234/metrics.jsonl`, not in `85b4f529`). `$R` holds TSAI's four files, in a folder named `dryrun2-1234`
(the folder name becomes the record's `lab:<run>`); `$S/inputs` holds the p1536 tokenizer and `heldout_v1` (sources as in
[`../step0_dryrun2/README.md`](../step0_dryrun2/README.md)).

```bash
cd $R && shasum -a 256 -c sha256.txt

# Gate A recheck (CPU, 13 min)
python teams/09-evaluation/val_bpb/val_bpb.py --jsonl $S/inputs/heldout_v1.jsonl \
  --sources $S/inputs/heldout_v1_sources.jsonl \
  --reference-metrics $M --reference-step 1221 \
  --repo . --model-config $R/manifest.json --tokenizer $S/inputs/tokenizer_p1536.json \
  --checkpoint $R/checkpoint.pt --weights-sha256 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47 \
  --device cpu --out gateA

# Tier A, then Tier B (CPU: 10 min and 12 min)
PYTHONPATH=teams/07-infrastructure python teams/09-evaluation/harness_lab/run_lab_ckpt.py --team5-run $R \
  --scorer lm_eval_lab:team5 --device cpu --out tierA.json --model-config $R/manifest.json \
  --tokenizer $S/inputs/tokenizer_p1536.json \
  --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --tier A --hf-home $S/hf
#  same with --tier B --out tierB.json
```

Environment: macOS arm64, CPU, Python 3.14.5, torch 2.15.0, lm-eval 0.4.13.

## Files

- `gateA/val_bpb.json`, `gateA/val_bpb.md`: the scorer's own output (file names only, no local paths).
- `tierA.json`, `tierB.json`: eval_mini_v1 records, model `lab:dryrun2-1234`, step 1,221, `model_revision` =
  `final_model_sha256`. The local folder is replaced by `<run folder>`, so the files' hashes differ from the ones the
  logs print; nothing else changed.
- `logs/`: scorer logs, progress bars and the wrapper's `exit 0` line removed, local paths replaced by `<work>` and
  `<run folder>`.

## Limits

- Scored in fp32 on a CPU; the trainer's numbers are bf16 on a GPU. The Gate A differences above include that gap.
- The Tier A/B numbers are of the final checkpoint only: dry run 2 made nine commits (#869), and TSAI shared the last one.
  Step 0 is the rebuild in #1249.
