# Follow-up and recovery plan

## Separate compliant candidate

`full-budget-candidate.json` is a planning envelope, deliberately not accepted as a
launcher input. It is not a frozen/approved study and it does not reuse the old
frozen identity. Freeze only after dependencies and costs below are resolved.

| Stage | Shape | Total parameters |
|---|---|---:|
| Dense source | 8 layers, width 768, dense FFN 1536 | 52,628,257 |
| MoE | 8 layers, 8 experts, top-2, width 192 | 52,671,265 |
| Depth | 9 layers, same MoE | 57,790,753 |
| Expert growth | 9 layers, 16 experts, top-2, width 192 | 89,696,545 |

Counts use the lab KAS head, vocabulary 131072 and GQA 12/4. Every expert count
divides across eight GPUs. The proposed 8→9 maps retain every original layer:
terminal `[0,1,2,3,3,4,5,6,7]`; interior `[0,1,2,3,4,5,6,7,0]`;
stack `[0,1,2,3,4,5,6,7,7]`. These are new maps, not trained results from the
12-layer screen. Preserve the original final norm/head. If interior ending wins
in a future comparison, test explicit head adaptation as a separate arm before
adopting it; do not silently replace the pretrained terminal interface.

Two seeds, 1234/1235; 100M loss targets per compared growth continuation (complete
batch ceiling). A proposed 10M dense source is a local choice, not TSAI's rule.
The full screening matrix contains eleven continuations per seed: 2.2B targets
plus 20M source targets. Prioritize routing recovery and matched LR/depth pairs
before allocating the whole matrix. Never call the reduced pilot full evidence.
All pairs must share parent, starting sampler, EOS policy, held-out bytes,
optimizer transfer policy and target exposure. Re-warm differs only in schedule;
ordinary resume restores progress without resetting it.

At the observed 716–1139 useful targets/s, 100M takes roughly 24–39 GPU hours
per continuation before evaluation, startup, writes or idle time. Eleven paired
continuations imply roughly 540–855 GPU hours, plus source work. Two concurrent
GPUs approximately halve training wall time only if both sustain those rates.
These are rough planning bounds from heterogeneous FP32 screen stages; nine-layer
BF16 rates are unmeasured. Measure sample rates, peak memory, optimizer share,
startup/write/evaluation time and idle causes before a new freeze. No training is
launched. A sustained full matrix cannot be assumed to fit the remaining deadline.

The approved v2-cleared pool has about 128M targets and can supply individual
100M continuations, but the entire 2.2B matrix requires deliberate reuse. Record
source overlap, branch exposure, unique target coverage and wrapping; do not
claim that matrix tokens are unique corpus tokens. Keep EOS. Avoid changing the
pool or mixture during paired comparisons.

## Routing dependency and intervention

The trained screen reaches 8× even share after expert expansion. Request #892's
checkpointed dynamic routing-window interface and resume proof before enabling
it. Compare protected versus unprotected routing from the same parent and
conversion; do not change perturbation and protection in the same comparison.
Record start/length/remaining optimizer updates, sampling RNG, actual loss-target
exposure and routed-expert-only behavior. A4b is a candidate, not proven after
growth. Record parent-family utilization and sibling co-selection directly;
marginal expert counts cannot reconstruct them. Our current screen lacks these
joint-routing measurements. Sampling counts must exclude padding.

## Required recovery matrix

| Boundary | Test | Acceptance | Evidence status |
|---|---|---|---|
| Dense source | Ordinary 4→8 resume vs uninterrupted 8 | All recorded model/optimizer/stream/RNG/trace/step fields equal | Both seed proofs supplied; tensor hashes not independently rechecked |
| Dense→MoE | SIGKILL after committed update, restart | Same next batches, Muon/AdamW state, RNG and schedule as uninterrupted | Trained-endpoint engineering continuation passes; historical/native-trainer case remains unproven |
| Depth growth | Same, including copied/repeated role states | Strict destination keys and inherited head; exact replay in same environment | Trained-endpoint engineering continuation passes; historical/native-trainer case remains unproven |
| Expert growth | Same, with nonempty momentum | Explicit cloned/reset optimizer policy, parent map and exact replay | Trained-endpoint engineering continuation passes; historical/native-trainer case remains unproven |
| Protected routing | Interrupt inside window and after expiry | Remaining window/RNG persist; no restart of sampling or warm-up | Depends on #892 |
| Conversion publication | Kill before/after completion receipt | No partial stage reused; intact parent; only affected stage reruns | Existing synthetic tests; trained artifact audit pending |

Use separate output namespaces and same-runtime pinned code. Retain pre-kill
checkpoint, state/next-batch hashes, command, exit signal and replay comparison.
An eight-step ordinary dense resume is not evidence for all growth boundaries.
Native G5 file checkpoints and G7 DCP need independent qualification against main.
Missing populated state must fail; never repair it silently. A recovery-only
replay is counted separately from scientific exposure.

## Target paths and eight-GPU placement: proposed only

Use the task-2 owner's provisional A1/B3 dimensions as constraints, not new approved
production configs. Width/attention/head stay fixed within each lineage; widening
is not implemented. A dense seed at each target width therefore differs from the
small proxy seed. All expert tensors inherit trained FFNs, with recorded partition,
clone and perturb policies; no random expert reinitialization. Router initialization
is explicit. Counts/placement below are architectural sketches, not fit proofs.

| Path | Dense seed → sparse → depth → experts | Experts/GPU at sparse and final |
|---|---|---|
| A1 (~30B) | d3072/GQA24-4; 8L dense FFN6144 → 8 routed experts of width768/top-8 → 16L→32L terminal-preserving growth → 32→128 experts | 1 → 4 → 16 |
| B3 (~100B) | d4096/GQA32-8; 8L dense FFN6144 → 8 routed experts of width768/top-6 → 20L→40L terminal-preserving growth → 64→256 experts | 1 → 8 → 32 |

A1 targets the supplied 29.71B/2.53B (8.5%) design. B3's supplied 98.33B/3.96B
(4.0%) misses the requested 2–3% activity, so that requirement remains unresolved
with task 2. Shared-expert choices remain open; no shared expert is silently added.
B3 is not qualified to fit 8×80GB. Do not claim BF16 compute reduces FP32 master,
gradient or optimizer residency. Team 7 must validate actual resident state,
activation peaks, communication buffers, offload and RAM before a go decision.

Dense/attention/head roles need a proposed sharded data-parallel placement; routed
experts are partitioned evenly with expert-parallel dispatch. At depth growth map
layers and optimizer roles; at expert growth redistribute parent→child families
and refresh rank ownership explicitly. Shared roles, if approved, stay always
active with an explicit replication/sharding policy. Neither distributed dispatch
nor changed-world-size optimizer resharding is established by our single-GPU
per-seed tests. These paths therefore remain design proposals with no production
launch configuration or memory/throughput acceptance claimed.

## Recovery evidence update

Eight trained-endpoint engineering SIGKILL/replay comparisons now pass on Kaggle;
see [TRAINED_RECOVERY_RESULTS.md](TRAINED_RECOVERY_RESULTS.md). They supersede
the pending trained-state engineering test entries above within that exact scope.
Historical trajectory recovery, routing-window recovery, conversion interrupted
mid-write and distributed/native-trainer integration remain separate claims.
