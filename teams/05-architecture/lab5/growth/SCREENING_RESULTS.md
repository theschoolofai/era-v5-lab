# Trained-growth screening: 29 November

[Audited results](evidence/kaggle-screen-v1/results/REPORT.md) contain the 24-arm
comparison, per-layer routing samples, receipts and file inventory. Raw metrics
and weights stay in external Kaggle output. Reproduce from repository root:

```powershell
python teams/05-architecture/lab5/growth/audit_screening_results.py --state C:/Users/udisi/Downloads/g5-evidence/g5-dt3-screen/screen-state --out C:/path/new-audit
```

The script checks seals, parent receipt links, target counts and available final
artifact hashes. It uses unique complete final-attempt histories, not summed
replayed attempts. Missing checkpoints are explicitly reported. The reviewed
conversion-hash audit and interpretation in REPORT.md supplement script output.

## Decisions from this screen

Keep terminal-preserving depth as the preferred candidate: it beats interior-ending
mapping on both seeds. Do not conclude that greater depth universally improves BPB.
Re-warm and perturbation comparisons are mixed. Expert expansion improves BPB
against its continuation control, at a 14–15% useful throughput cost and higher
memory; the expanded model violates the 100M size ceiling. Expanded routing
reaches 8 times even share, breaching the brief's 5-times criterion on both seeds.
This is a negative result requiring routing protection, not a balanced recipe.

The saved resume proofs establish ordinary eight-update dense-prefix replay,
not SIGKILL at every growth stage. They cannot replace the recovery matrix.
Training-step throughput excludes evaluation, process startup, checkpoint writes
and idle time; no end-to-end or distributed rate is claimed.

The full-budget plan must be a new study: 49M–100M parameters throughout,
100M–500M targets separately for each growth continuation, two seeds. Do not
modify this original sealed run. No final quality or production claim is made.
