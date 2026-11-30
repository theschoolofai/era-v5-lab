# Target-plan hold points

The existing files in target_planning/ are arithmetic alternatives, not selected targets or production configs. They remain pinned to #906 at13184013701bf4cff771604db26b29a7d36350c3. TSAI withdrew approval; do not automatically replace the pin with an unreviewed moving head.

Can prepare now: per-role parameter counts, explicit DP8/EP8 placement, expert/layer maps, and separate zero-shared/shared variants. Cannot finalize now: architecture correctness disputed by TSAI, attention period, distributed implementation, precision/offload/master-copy policy, activation/optimizer scratch, stage token allocations, and policy recommendations awaiting current results.

A1 reference:29,729,754,145total/2,550,664,225logicalactive; B3:98,382,319,649/4,010,479,649. These reproduce the pinned sizing script, not a general validation of the cross-model table. B3 remains above2%-3%active and exceeds FP32 memory assumptions. Shared variants raise both total and active counts and remain separate proposals.

FP32 common-replicated EP8 estimate:72.4 GB/GPU for A1,185.9 GB/GPU for B3, including assumed20 GB activations and excluding unmeasured temporary/communication/fragmentation costs. These are NOT demonstrated fit claims. BF16 autocast does not make FP32 stored parameters/gradients half-sized. Extra master copies must be budgeted explicitly. KV estimates useKVheads, not query heads, and inference KV is not silently added to training activation estimates.

After Tanmay's corrections: pin the reviewed revision, refresh source hashes, re-run endpoint cross-checks, recompute stage/variant memory, and review any resulting mapping changes. After current results: choose supported proxy policies or state inconclusive; do not infer target-scale BPB, router stability or throughput.
