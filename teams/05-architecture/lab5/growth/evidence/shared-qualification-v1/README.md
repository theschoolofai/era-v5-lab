# Recorded corrected shared-channel GPU qualification

Two seeds;10continuations each;6new-transition kill/resume proofs each. Debug training evaluations used16heldout documents. Separately, each final short D endpoint was timed on the complete1059-document heldout. These are engineering checks, not evidence from the pending2.75M-target background run or full-budget training.

The original qualification ZIP SHA256 and checks are in audit.json. All115files in its OVERLAY_HASHES ledger were verified against that archive locally. This preparation commit carries the ledger, compact summaries and recorded equality proofs; it does not carry the frozen candidate trainer implementation or full model/optimizer tensors. It therefore does not independently reproduce the GPU comparisons. Candidate source/evidence integration is still required before claiming a reviewer can rerun this candidate from the current PR alone.

The old and new disk/restart controllers differ only outside the frozen scientific files; this does not validate arbitrary future controller or training changes. Exact runtime and source pins remain part of each record. No distributed replay or target-scale fit is claimed.
