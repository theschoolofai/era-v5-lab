# D7 evidence: annealing keep-list and proxy runs (1–2 Dec 2026)

Evidence for `quality/d7_anneal_v1.md`. No text is committed.

| File | What it is |
|---|---|
| `d7_anneal_top10.csv` | the keep-list: doc_id, pack_id of each scored pack's top 10% of tokens among D6's train documents (76,466 rows), sha256 `f1ee3070604b1ac08c51510c84617be139db83124ea2a2880e1d1f799141df75` |
| `anneal_summary.json` | `anneal_tiers.py`'s summary: inputs with sha256, settings (share 0.10), per pack the tier's documents, tokens, score cut and tokens by int_score, the file's sha256 and rows |
| `proxy_runs/anneal_phases.json` | per seed and annealed pack: tokens drawn before and after the switch, shares of the pack and of its top tier, epoch at the end, queued tokens dropped, lane tokens delivered; from the runs' `sampler_summary.json` by `quality/d7_check.py phases` |
| `proxy_runs/analysis_summary.csv` | D6's `analyze.py` on D7's three runs and B0's three: per slice, lane and pack the mean bits per byte, the delta vs B0 with its 95% interval, the seed ranges and the decision-rule flags (numbers only) |

## Run 1: keep-list (1 Dec)

```bash
python -I teams/01-data-a/quality/anneal_tiers.py --scores out/d5_scores/scores \
    --train-ids d6_train_doc_ids.parquet --share 0.10 --out out/d7_tiers
```

Inputs: D5's scores (`jobs/logs/2026-12-01-d5-quality/quality_summary.json`) and D6's `d6_train_doc_ids.parquet` (sha256 `327f733b…`).
Every listed doc_id is a train document of the pack it names (0 missing, 0 in another pack). A download from release `d7-anneal-v1` of
kunal2016/era-v5-lab was checked against the sha256 above.

## Run 2: proxy runs (1 Dec, one cloud GPU on Modal)

B0 + `--anneal-keep d7_anneal_top10.csv`, seeds 1234, 1235 and 1236, trainer `e08f039a` (sourav-dhar/era-v5-lab, branch
`g1-d7-anneal-run`, on #2), compared with D6's B0 runs of the same seeds. Each run manifest records commit `e08f039a`, keep-list
`f1ee3070`, the switch at step 5,494 and the queued tokens dropped there. Run files and per-document scores: `d7_runs_v1.tar.gz` on D6's
`d6-v1` release, sha256 `e8c6d0b9c836cca6510b7e0c2cffe85d5814dd702c1b4e576cd594583a2499a8`; its `analysis_summary.csv` is copied in
`proxy_runs/`. The report's objective and lane deltas were recomputed from that table and match.

`quality/d7_check.py objective` reproduces the report's objective and lane table from `proxy_runs/analysis_summary.csv`, and
`quality/d7_check.py phases` its phase table from the runs' sampler summaries (section 7 of the report has the commands).
