# Provisional target growth paths

Calculated from #906 at `a92ca0815b638ab90ab86eebe9bae99a11daf571`. No target training or distributed fit is claimed. Latest retrieved [review6110158676](https://github.com/theschoolofai/era-v5-lab/pull/906#pullrequestreview-6110158676) requests a B3 KV note/table correction before approval. Matching this pinned script is not independent validation of the design or the cross-model study table.

| Target / variant | Stage | Layers | Experts / top-k / shared | Total B | Active B | Experts/GPU | FP32 DP8-dense / EP8-MoE+20GB | BF16 weights+grads/offload+20GB |
|---|---|---:|---|---:|---:|---:|---:|---:|
| A1 / reference_zero_shared | dense_seed | 8 | 1 / 1 / 0 | 1.104 | 1.104 | DP8 | 33.2 | 24.4 |
| A1 / reference_zero_shared | upcycle | 8 | 16 / 8 / 0 | 1.104 | 0.651 | 2 | 23.7 | 21.2 |
| A1 / reference_zero_shared | depth_growth | 32 | 16 / 8 / 0 | 4.352 | 2.540 | 2 | 34.2 | 24.7 |
| A1 / reference_zero_shared | expert_growth | 32 | 128 / 8 / 0 | 29.730 | 2.551 | 16 | 72.4 | 37.5 |
| A1 / separate_shared_variant | dense_seed | 8 | 1 / 1 / 0 | 1.104 | 1.104 | DP8 | 33.2 | 24.4 |
| A1 / separate_shared_variant | upcycle | 8 | 16 / 8 / 1 | 1.160 | 0.708 | 2 | 24.4 | 21.5 |
| A1 / separate_shared_variant | depth_growth | 32 | 16 / 8 / 1 | 4.578 | 2.766 | 2 | 36.9 | 25.6 |
| A1 / separate_shared_variant | expert_growth | 32 | 128 / 8 / 1 | 29.956 | 2.777 | 16 | 75.1 | 38.4 |
| B3 / reference_zero_shared | dense_seed | 8 | 1 / 1 / 0 | 1.569 | 1.569 | DP8 | 38.8 | 26.3 |
| B3 / reference_zero_shared | upcycle | 8 | 16 / 6 / 0 | 1.570 | 0.815 | 2 | 26.2 | 22.1 |
| B3 / reference_zero_shared | depth_growth | 40 | 16 / 6 / 0 | 7.746 | 3.971 | 2 | 49.5 | 29.8 |
| B3 / reference_zero_shared | expert_growth | 40 | 256 / 6 / 0 | 98.382 | 4.010 | 32 | 185.9 | 75.3 |
| B3 / separate_shared_variant | dense_seed | 8 | 1 / 1 / 0 | 1.569 | 1.569 | DP8 | 38.8 | 26.3 |
| B3 / separate_shared_variant | upcycle | 8 | 16 / 6 / 1 | 1.645 | 0.890 | 2 | 27.1 | 22.4 |
| B3 / separate_shared_variant | depth_growth | 40 | 16 / 6 / 1 | 8.124 | 4.349 | 2 | 54.1 | 31.4 |
| B3 / separate_shared_variant | expert_growth | 40 | 256 / 6 / 1 | 98.760 | 4.388 | 32 | 190.4 | 76.8 |

## Interpretation

- Reference endpoint counts reproduce the pinned script exactly;this does not resolve TSAI review objections. Shared variants do not replace his designs.
- Same width within each lineage avoids claiming an unimplemented width-growth operator. Dense seed width12288 partitions into16 trained FFNs of768.
- Depth starts at8layers, then32/40. Explicit maps are in target-paths.json. Source terminal layer7 remains terminal in both principal candidates.
- Dense DP8 has no expert count divisibility requirement. EP8 stages divide experts across8GPUs; shared experts are always on and replicated in this proposal.
- EP8 common replication is more costly than an ideal all-parameter sharding floor. Do not call that floor an executable placement.
- Muon operates on complete owned expert matrices. Common weights require synchronized gradients. Any FSDP/tensor-sharded Muon strategy needs separate correctness evidence.
- Current proxy dispatch evaluates all experts before masking and has no implemented EP8 token exchange. Its logical active count is not its actual sparse compute.
- BF16 memory column requires genuinely BF16 resident weights and gradients, not autocast over FP32 parameters. No such conversion/offload implementation is certified here.
- FP32 scenario:4B weights+4B gradients+4B Muon buffer for2D;1D AdamW moments use8B. FP32 weights are the master copy;no duplicate master is added. BF16 scenario assumes2B weights+2B gradients with state offloaded and no additional FP32 master. Extra masters, if required, add4B/parameter and must be placed explicitly.
- KV-cache capacity uses2*batch*sequence*layers*KV_heads*head_dim*bytes,not query heads. This is an inference-cache estimate,not an added training-memory allowance.
- The20GB activation reserve is an assumption. Communication, fragmentation and optimizer scratch can invalidate apparent fit. All values are decimalGB.
- Top-k and expert expansion factors differ from proxy. Target loss, recovery speed and router stability are not inferred numerically.
- Zero-shared reference uses the existing partitioned upcycle route. The proxy tests shared variants; it does not establish the zero-shared endpoint or an operation that removes a trained shared branch.

## Conditional proposals after Run 2

Our DT3 proposal retains one always-on shared expert. The zero-shared endpoints are comparison references only. Run 2 has mixed mapping/selection outcomes and failed routing health; no universal policy winner is established. Run 1 and completed Run 3 LR comparisons remain mixed and use distinct state policies; common warmup in Run 2 A-D is not an LR comparison. Target stage token allocations remain proposed; the proxy does not satisfy100M-500M per growth step.
