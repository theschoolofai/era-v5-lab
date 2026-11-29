# Job-owner integration review and verification — 29 Nov 2026

Reviewed #994 head `973474f5b5560413c659b9211421086928906283` (open, TSAI approved),
based on main `d3fb672bc4c5ffdea4678571683f53397ab6f6f3`.
Local follow-up branch: `g1-corpus-v1-leak-integration`, stacked on that PR head.
No blocking correctness findings identified in the reviewed checker/pipeline
integration. Review was local; no GitHub review or TSAI agreement was posted.

The job generator now supplies `leak.workers: 16`. Its tests cover the full and
33-pack inventory contracts and all three generated configs. The generated-policy
integration runs real ledger, shard writer/verifier, reconcile and leak stages on
a synthetic one-pack scope with adopted upstream fixtures and fake F2. One case
passes; the other plants identical train/validation text under different doc IDs
and verifies a token/H1 leak stops the job after reconciliation while preserving
the failure summary. Existing #994 tests cover refusals, worker determinism,
planted leaks, stage recording and resume.

Commands from the worktree root, using `/home/vijay/envs/llm/bin/python`:

```bash
python -m pytest -q teams/01-data-a/jobs/2026-11-19-first-training/tests teams/01-data-a/shards/tests/test_leak_check.py
# 69 passed, 1 warning, 65.58 s
python -m pytest -q teams/01-data-a/pipeline/tests/test_run_pipeline.py -k leak
# 9 passed, 256 deselected, 1 warning, 1.67 s
```

Environment: Python 3.12.12, PyArrow 23.0.1, NumPy 2.4.3, tokenizers 0.23.3,
pytest 9.2.0. Warning: installed anyio pytest plugin references deprecated
`CallSpec2`. Synthetic test uses the cached G6 baseline tokenizer with a test-only
pin override; production generator still requires frozen p1536 and LaBSE pins.
No corpus-v1 production artifacts were processed; these timings are test timings,
not corpus-v1 throughput. The final merged revision must be revalidated after
#994 lands, including the active run's dedup fix.

[Handoff and numeric runtime/resource plan](../../2026-11-19-first-training/leak_check_handoff.md).
The active-run standalone check remains a proposal pending TSAI's exact input,
revision, worker/memory and runtime confirmation. Parent validation maps, buffered
worker results and many leaking pairs may require more memory than the measured
small-validation benchmark; measure the representative/full validation workload.
D4 and mix-level cross-run checks remain separate.
