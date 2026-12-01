# G5 growth implementation: separate from study evidence

This branch contains the shared trainer/model/config/data edits, explicit growth operators, native state/optimizer migration and corresponding tests separated from #897 at TSAI's request. The evidence PR supplies the scientific reports and recorded outcomes; this branch is not production approval.

Complete pre-split source: `1bf32c34456c6a5c7a9256f8c42026a579d31e16` ([snapshot](https://github.com/udisinghania/era-v5-lab/tree/1bf32c34456c6a5c7a9256f8c42026a579d31e16)). Frozen experiment/package pins remain authoritative for replay. This implementation branch does not duplicate the study's evidence/figure tree.

## Rebase gate

Wait for #1118 before rebasing onto updated main. #1114, #1116, #1117 and #1119 are already merged. Reconcile their held-out guard, chunking/dropout/BF16, gate and distributed-loader changes rather than overwrite them. Preserve default training behavior and repeat the main-equivalence, loader/checkpoint and growth tests after that rebase. No current-main compatibility claim is made by the split itself.

## Boundaries

Growth is explicit/opt-in. Do not change the shape-based Muon/AdamW policy or silently enable router-on-AdamW ablations. Reuse upstream loader/checkpoint interfaces. Native synthetic recovery is distinct from real-shard DCP/distributed recovery. Plans do not state a production model scale. Recommendations remain a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.

## Pre-rebase regression check

The separated original-baseline implementation passes 73 focused growth reference/sparse/depth/expert/native/state/puzzle tests with 37 subtests. This confirms preservation during the split; main-equivalence and distributed/loader integration must be retested after the requested rebase.
