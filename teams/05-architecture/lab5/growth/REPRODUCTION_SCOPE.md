# Evidence and implementation boundary

TSAI requested separation of the study/evidence from trainer edits in [review 6119856996](https://github.com/theschoolofai/era-v5-lab/pull/897#pullrequestreview-6119856996).

## This PR: study and evidence

#897 retains reports, measured records, figures, independent analysis/plotting tools, target arithmetic and archived launch notebooks. It adds no shared trainer/model/config/data changes and no training/checkpoint growth operators to main. Code behavior described in the reports is the behavior of the recorded source revisions, not an implementation approval or new main capability.

The separate implementation branch is `g5-lab5-growth-implementation`; its local checkout is isolated from this evidence branch. It now includes all five merged follow-ups. The final main merge is `3fc18adf`; CPU validation records 640 passes, 16 skips and 125 subtests, plus 41 G10 passes. The earlier split-only checks below are historical. No earlier approach comment is treated as implementation or LR approval.

## Reproduce against recorded code

The complete pre-split tree is preserved at **`1bf32c34456c6a5c7a9256f8c42026a579d31e16`** ([source snapshot](https://github.com/udisinghania/era-v5-lab/tree/1bf32c34456c6a5c7a9256f8c42026a579d31e16)). Individual runs retain their finer original code/package pins, which take precedence for exact replay. Do not regenerate a frozen experiment package from the current evidence-only branch.

To inspect the complete pre-split implementation without replacing this checkout:

```sh
git worktree add --detach ../g5-growth-recorded-source 1bf32c34456c6a5c7a9256f8c42026a579d31e16
```

Use a fresh destination. The individual run guides name saved input/checkpoint archives and their hashes; tensor/data files are not in this evidence PR. Run 3's checkpoint verifier intentionally loads the harness from the supplied saved output bundle, not from this evidence-only branch. The CPU-only auditors and plotting tools that do not import the trainer can run here with their documented dependencies.

Historical integration and recovery results remain scoped to their original revisions. The split does not rerun, improve, or reinterpret the experiments. Protocol exposure remains unmet, routing remains a failed gate, and target placement remains a proposed estimate.

## Split verification

At the initial split, the evidence checkout passed seven tool tests and verified 25 archived dependency records. All relative document file links resolve. The separate original-baseline implementation passes 73 focused tests and 37 subtests; this is not a compatibility claim against the newer main before rebase. No training was rerun for the split.

## Reviewer cleanup

The review tree retains the core source tables, audits, actual recovery proofs and PNG figures. [ARCHIVE_INDEX.md](ARCHIVE_INDEX.md) identifies optional historical material at its immutable source. All 24 completion records remain in one indexed collection, with every field checked against its exact original JSON. No numerical result or notebook contents changed.

## Display-only redactions

Hardware labels, contributor names and two personal paths in selected JSON records and archived notebooks were redacted for review; these files are display copies, not byte-identical run artifacts. [ARCHIVE_INDEX.json](ARCHIVE_INDEX.json) records original and displayed file hashes. Recorded identity hashes, receipt seals and checkpoint hashes still refer to the original artifacts. No new training or new measurement is implied. The Run 1 LR auditor checks the original manifest bytes from the recorded Git source, then verifies that the displayed manifest differs only in GPU/owner display metadata. That source commit must exist locally; no implicit fetch occurs. Notebook reproduction from a display copy is not an exact-source replay.
