# D6 v1: results of the 16 proxy runs

Write-up: `teams/01-data-a/mix/d6_mix_v1.md`. Code that produced the runs: `teams/01-data-a/mix/proxy/`. Mixes: `teams/01-data-a/mix/weights/`.
8 mixes (B0, Cup, Mup, Sup, Aup, Eup, Cdn, E30C42) x seeds 1234 and 1235 = 16 runs, 92M-parameter proxy, about 100M tokens each. Plus the 6 check runs of 1 Dec (W1 x seeds 1234, 1235, 1236; B0 seed 1236; Sswap x seeds 1234, 1235): their manifests and summaries are in `runs/` too, and their results in `analysis/check/` (section "Check runs" below).

**Setup of every run and every table here** (TSAI accepted it for D6 and D5, G1, 30 Nov): 92M dense (92,021,248 parameters; d512, 8 layers, 8 heads, tied embeddings), 99,991,552 tokens per run (6,103 steps × 16 × 1,024), seeds 1234 and 1235, Muon 0.006 on 2D matrices and AdamW 0.001, WSD schedule (5% warmup, 10% decay), gradient clip 1.0.

## What is in the repo

```
runs/<arm>/s<seed>/          16 folders; the files exactly as the Modal runs wrote them
  run_manifest.json            arm, seed, lane weights, code hashes, tokenizer and shard hashes, optimizer, timings
  sampler_summary.json         tokens delivered per lane and pack, epochs, share of each lane against its weight
  h1_summary.json              H1 (heldout_v1) scores: slices, lanes, pooled
  h2_summary.json              H2 (our validation shards) scores: packs, lanes, pooled
analysis/                    outputs of analyze.py and of the scripts below, for all 16 runs
  analysis.json                analyze.py, baseline B0, 10,000 bootstraps, default weights/caps.yaml (objective: 6 lanes incl. Indic)
  analysis_summary.csv         the same run: every comparison (level, kind, name, arm) with delta, CI, pass/fail
  noindic/analysis.json        analyze.py with weights/caps_noindic.yaml (objective: 5 lanes, no Indic; gives the mix W1).
                               Its analysis_summary.csv is byte-identical to the one above (the caps only change the objective), so it is not kept.
  fit_table.csv                OLS bpb = alpha + sum_l beta_l ln(w_l): alpha, beta, SE (residual and pure-error), lack-of-fit F and p, 22 targets
  fit_seed_fixed_effect.csv    the same fit with a seed fixed effect; SD of the seed effect; predicted change of W1 and of the default mix with its SE
  loo_by_arm.csv               leave-one-mix-out: predicted and observed value per left-out mix and target
  loo_summary.csv              per target: leave-one-mix-out RMS, largest miss, seed SD of a 2-seed mean, ratio
  loo_objective_by_arm.csv     leave-one-mix-out error of the objective itself (6-lane and 5-lane)
  supply/supply_alternative.json   d6_v1_supply.py: W1, B0 and the supply-constrained mixes against #959's merged supply (S0/S1/S2), reads and gaps (write-up section 13)
  observed_objective_by_run.csv   observed lane bpb and the two objectives for each of the 16 runs
  fitted_vs_observed_gain_by_arm.csv   fitted against observed objective gain over B0, per mix
  paired_noise_by_target.csv   SE of a 2-seed mean delta from the seed-paired differences, and the t of each arm
  best_mix_uncertainty.json    parameter bootstrap (20,000 draws) of the predicted best mixes (default / no-Indic objective, MAIN / EXTRAPOLATED):
                               lane changes with 95% intervals, objective interval, re-optimised weights, distance to the tried mixes
  parts/*.md                   the markdown tables behind d6_mix_v1.md (lane tables, fit, leave-one-out, best mix, science / math / Indic checks)
  logs/*.txt                   stdout of the commands below (d6_v1_s3.py prints parts/s3_bestmix.md)
scripts/                     d6_v1.py, d6_v1_tables.py, d6_v1_extra.py, d6_v1_s3.py (see below)
evidence/                    B4 leak, F2 and canary checks of the 73 proxy shards, and the skipped H3 (evidence/README.md)
```

`caps_noindic.yaml` (the objective of W1, with a comment on why Indic is left out) is in `teams/01-data-a/mix/weights/` next to `caps.yaml` (the place `analyze.py --caps` reads by default).

## What is on the release `d6-v1` of the fork (not in the repo)

| asset | contents | sha256 |
|---|---|---|
| `d6_v1_docs.tar.gz` | per-document scores: `<arm>/s<seed>/h1_docs.csv` and `<arm>/s<seed>/h2_docs.csv.gz`, 16 runs | `ade712ca8357588245effcd95808b90b2248f864b33bf935ab7bf662ef615b39` |
| `d6_v1_metrics.tar.gz` | training curves: `<arm>/s<seed>/metrics.jsonl` (one line per step, 6,103 steps), 16 runs | `ab4807ef7afee03a94102a80e6756d8cd05471646fdaeea5363b0eb3f60c6268` |
| `d6_v1_composition_B0_s1234.jsonl.gz` | tokens per lane and pack for every step of one run (B0, seed 1234; the other runs did not write it) | `4a0f395997bb96f1d0cb61378b0b211fcc508eb020366eb6c0b60652357ff7c6` |
| `SHA256SUMS` | the three lines above (a fourth release asset, uploaded with the other three; step 1 below checks the download with it) | |
| `d6_v1_check_docs.tar.gz` | per-document scores of the 6 check runs: `<arm>/s<seed>/eval/h1_docs.csv` and `<arm>/s<seed>/eval/h2_docs.csv.gz` (added 1 Dec; not in `SHA256SUMS`) | `c3829e323b10ba79e0a75bbe6c6bd775e6105e03590181aa02cc735c7d14c6e1` |
| `d6_train_doc_ids.parquet` | `pack_id, shard_id, doc_id, n_tokens` of every document in the 40 train shards (1,012,619), for D5's weight files (added 30 Nov; not in `SHA256SUMS`) | `327f733b21fc84bfc7c5027dc5f12ff5848a65094203a82fe0cc82395ac454b9` |

The 16 checkpoints (`model.pt`, 370 MB each) are not published.

## Regenerate `analysis/` from `runs/`

Needs Python 3 with numpy, pandas, scipy and pyyaml. The outputs were produced with Python 3.13, numpy 2.4, pandas 2.3, scipy 1.15, pyyaml 6.0; all random draws are seeded in the code, so a rerun gives the same numbers. Run from the repo root.

```bash
R=teams/01-data-a/mix/results/d6_v1
P=teams/01-data-a/mix/proxy
W=teams/01-data-a/mix/weights
T=${TMPDIR:-/tmp}/d6_v1

# 1. per-document files from the release (they are needed by analyze.py; do not commit them)
mkdir -p "$T" && gh release download d6-v1 --repo sourav-dhar/era-v5-lab --dir "$T"
(cd "$T" && shasum -a 256 -c SHA256SUMS)
tar -xzf "$T/d6_v1_docs.tar.gz" -C $R/runs

# 2. analyze.py: default objective, and the objective without Indic (W1)
python $P/analyze.py --runs-dir $R/runs --baseline B0 --bootstrap 10000 --out $R/analysis
python $P/analyze.py --runs-dir $R/runs --baseline B0 --bootstrap 10000 --caps $W/caps_noindic.yaml --out $R/analysis/noindic

# 3. the extra tables (the scripts import analyze.py read-only; --state is a scratch pickle between 1 and 2, not a result)
python $R/scripts/d6_v1.py        --analysis $R/analysis --runs $R/runs --weights-dir $W --proxy-dir $P --state "$T/state.pkl"
python $R/scripts/d6_v1_tables.py --analysis $R/analysis --runs $R/runs --weights-dir $W --state "$T/state.pkl"
python $R/scripts/d6_v1_extra.py  --analysis $R/analysis --weights-dir $W --state "$T/state.pkl"
python $R/scripts/d6_v1_s3.py     --analysis $R/analysis --weights-dir $W
```

Step 2 writes `analysis.json` and `analysis_summary.csv` (and `noindic/*`); the scripts of step 3 read them and write the other files of `analysis/`, in this order.

| script | reads | writes |
|---|---|---|
| `d6_v1.py` | `analysis.json`, `analysis_summary.csv`, run summaries, mix files | `fit_table.csv`, `loo_by_arm.csv`, `loo_summary.csv`, `loo_objective_by_arm.csv`, `observed_objective_by_run.csv`, `best_mix_uncertainty.json`, the `--state` pickle |
| `d6_v1_tables.py` | `analysis_summary.csv`, the pickle, per-document files | `parts/s1_*.md`, `parts/s2_*.md`, `parts/s4_*.md`, `fitted_vs_observed_gain_by_arm.csv` |
| `d6_v1_extra.py` | the pickle, `best_mix_uncertainty.json` | `fit_seed_fixed_effect.csv`, `paired_noise_by_target.csv` |
| `d6_v1_s3.py` | `best_mix_uncertainty.json`, `loo_summary.csv` | `parts/s3_bestmix.md` |

Notes. The scripts find the run files either directly in `<arm>/s<seed>/` or in an `eval/` subfolder. `analyze.py` of `proxy/` (commit C2) writes one key, `excluded_from_fit`, that the copy used when the runs were scored did not; nothing else in `analysis.json` differs.

## Check runs: W1 x 3 seeds, B0 seed 1236, Sswap x 2 seeds

Analysis frozen in `teams/01-data-a/mix/d6_check_plan_v1.md`; it reuses `proxy/analyze.py` unchanged (same bootstrap, per-document files and RNG seeds as the 16 runs) and adds the outcome tables. The six new runs go in the same layout as the 16 (`<arm>/s<seed>/{run_manifest.json, eval/}`), next to them. Run from the repo root.

```bash
R=teams/01-data-a/mix/results/d6_v1
RUNS=$HOME/Workspace/era-v5-data/d6-runs      # the 16 runs plus the six new ones

# 1. copy only the eval files and manifests of the six runs from the Volume (not model.pt); `--dry-run` prints the commands
bash $R/scripts/fetch_check_runs.sh [--dry-run]

# 2. the analysis: writes $R/analysis/check/{check_report.md, check.json, check.log}
python $R/scripts/d6_v1_check.py --runs-dir $RUNS --out $R/analysis/check

# tests of the outcome logic (and a dry run on existing arms when the 16 runs are on disk)
python -m pytest -p no:cacheprovider $R/scripts/test_d6_v1_check.py -q
```

Dry test on existing arms (Aup as W1 with its two seeds, Sup as Sswap; every output is labelled a stand-in): add `--standin --w1-arm Aup --w1-seeds 1234,1235 --b0-seeds 1234,1235 --sswap-arm Sup --sswap-seeds 1234,1235 --existing-summary $R/analysis/analysis_summary.csv --out <a scratch folder>`. `--existing-summary` recomputes the stored 16-run intervals as a check (max gap 1e-16).
