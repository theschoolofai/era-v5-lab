# Expert-family expansion and composed growth

Inherited expert-count growth is implemented for a uniform integer expansion, with fixed top-k and unchanged expert width, shared experts, depth and other model roles. Model-state conversion is verified; optimizer/checkpoint migration and training recovery remain unfinished.

## Policy

- Target expert `j` inherits trained-source expert `j % source_expert_count`, then receives the same private, per-key CPU relative-RMS perturbation policy used by sparse upcycling. Default relative RMS is 0.001. Zero-RMS matrices remain zero.
- The router inherits matching parent rows and perturbs those rows using separate recorded seeds. Unlike the initial dense-to-MoE conversion, it does not randomly initialize a fresh router.
- Expert outputs receive no new scaling. Every source expert is represented by the same clone multiplicity. Non-expert roles, including shared experts and the head, are copied unchanged.
- Duplicate router rows divide softmax score per clone by the multiplicity. Divide copied selection bias by that multiplicity as the explicit **copy-only** reference. Perturbed routing and subsequent balancing still need evaluation; this is not a trained-policy result.
- Reject changes to top-k, expert width, shared count, depth, head or attention roles. Reject pending router counters. Validate external byte/codec buffers, all target keys, mapped values, shapes/dtypes, perturbation realizations and the receipt before loading.
- Record reset intents for changed experts/router and copy intents for unchanged roles. Those intents do not migrate optimizer state. No source weights, global RNG or target parameters are changed while building a conversion.

Fixed-top-k cloning does not preserve the routed function: two children of the highest-ranked parent can occupy both slots and displace another original family. Exact expert copies are therefore not a whole-model equivalence proof.

## Reproduce

From repository root, with the frozen-p1536 artifact-validation receipt prepared as described in [COPY_REFERENCE.md](COPY_REFERENCE.md):

```powershell
python teams/05-architecture/tests/test_week2_growth_experts.py -v
python teams/05-architecture/harness/check_growth_experts.py --input-validation C:/path/evidence/growth-artifact-validation.json --out C:/path/evidence
```

The runner emits `growth-expert-evidence.json` and `growth-expert-receipts.json`. It constructs the dense-to-sparse source, verifies standalone expert expansion, then verifies a composed depth-plus-expert path. The interposed depth map is a composition fixture, not a quality-selected winner. CPU FP32, model seed 1234, upcycle seed 101234 and expert-growth seed 201234 are recorded with code/artifact/state hashes and exact commands. No weights are saved, and no optimizer is invoked.

## Verified paths, 28 Nov 2026

| Path | Source parameters | Target parameters | Target state entries |
|---|---:|---:|---:|
| Eight-layer MoE, 8→16 experts | 52,671,265 | 81,031,969 | 459 |
| Nine-layer MoE, 8→16 experts after depth growth | 57,790,753 | 89,696,545 | 515 |

Both paths pass strict role/value/receipt checks, finite forward probes and source/RNG preservation. All **44 combined model-conversion tests pass**: 16 copy-reference, 10 sparse upcycle, 11 depth and 7 expert-growth checks.

### Unresolved routing finding

The copy-only unit diagnostic exposes clone-family crowding. The real-size probe, using the default 0.001 relative-RMS perturbation, also selects two children of the same source parent on **all 13 valid synthetic tokens in every layer**, for both paths. It records individual expert loads and parent-family collision fractions, excluding padding.

This is a small, untrained mechanism check, not a held-out BPB result, steady-state balance chart or general claim about trained models. It does establish that this perturbation setting alone does not prevent crowding in the checked case. Router recovery is **not validated**. The family map, source/stage identities and collision measurements are evidence inputs for the agreed post-growth routing-window comparison with @deepjyotisaha's #892 work. No routing-window implementation or recommendation is claimed here.

Next pipeline work: explicit optimizer-state transfer, LR/stage progress, atomic checkpoints and kill/resume checks; then the matched data/BPB experiment runner. Sustained training and target-scale claims remain outside these correctness results.
