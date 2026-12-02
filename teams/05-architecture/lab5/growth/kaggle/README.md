> Reading context, 30 November: this is the archived Run 1 launcher. Read [the main study](../GROWTH_STUDY.md) for why Run 2 followed and what it found. Do not treat these historical inputs/overlays as the current upstream loader integration or new-main qualification.

**Historical frozen-run guide.** This describes its recorded experiment/package, not pending work or permission to run it on arbitrary current main. Use [REPRODUCTION_SCOPE.md](../REPRODUCTION_SCOPE.md) and [current results](../RESULTS.md). The notebook bytes and original experiment pins are unchanged.

# Archived free GPU screening launcher

These are the notebook and editable plan used to prepare the original screening
study. They are reproducibility artifacts for the uploaded package, not a launcher
qualified for the newly merged main. Do not run their source overlays over main
or an existing frozen run. Keep the original frozen code and data unchanged.

## Inputs and paths

Attach the original `g5-growth-kaggle.zip` dataset in Kaggle. Its SHA256 is
`8f92cf9fef6f87f20355696b9e6882f26f79f9e3ce7f679803eaeba2cf5eb357`.
The notebook locates that filename under `/kaggle/input`; enable free GPU x2.
The package contains `data/train/train.shard-windows.json`, its selected shard
windows and clearance receipts, `data/heldout/`, `artifacts/tokenizer_latest.json`
and `artifacts/raw_table_P32.npz`. These paths are relative to the package root,
not the repository root. Keep manifest-relative paths with their payload files.
The prepared pool has 128,231,333 loss targets including EOS; no new tokenization
is needed. The frozen study records individual input hashes. Raw data and weights
are external and must not be committed.

Working state is `/kaggle/working/g5-dt3-screen/screen-state`. Restore the complete
saved tree at the same path for recovery with the original environment. Do not
compare the advanced dense checkpoint with an eight-update replay; the notebook
uses a separate qualification namespace. Ordinary resume must not restart growth
or re-warm. Source and runtime changes require a new qualification and study pin.

## Historical interpretation and replay boundaries

The original study uses FP32, 1M dense-source targets and 200k targets per
continuation, seeds 1234/1235. It screens four stages and includes matched
re-warm/no-re-warm arms. It is not the required 100M-500M-token result per growth
step. Its final expanded model is 115.69M parameters, above the prescribed ceiling.
The sealed acceptance precision text says BF16 incorrectly; resolved configs say
FP32. Record the discrepancy rather than modifying the frozen manifest.

Before a new-main launch: qualify native and G7 checkpoint paths independently,
retain main's optimizer/logger changes, integrate the notebook orchestration
without old source overlays, and freeze a new study. The probabilistic routing
window from #892 is not enabled here; its growth-window persistence and resume
proof remain a dependency. The #893 control is not interchangeable with our
converted parent: LR comparisons require identical converted weights, optimizer
policy, data order, batch and exposure.

Completed Run 1 metrics, conversion receipts and trained recovery results are imported and reported in the main study. The original screening and trained-recovery launchers remain here for reproduction. The obsolete checkpoint/#919 probe launchers were removed; their returned evidence is preserved in [the pinned dependency archive](../ARCHIVE_INDEX.md), with scope in [the archived qualification note](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/GPU_RUNTIME_QUALIFICATION.md).
