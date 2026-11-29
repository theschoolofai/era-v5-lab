# Starting model and small-stage sizing: planning audit

**Status:** source inspection and parameter arithmetic only. No checkpoint loaded, model instantiated, training launched or architecture implementation changed.

## Source decision

Use the G5 lab model/interfaces for the capstone lineage. Reuse Session 14's conversion/control test ideas with attribution; do not transplant incompatible trained weights into G5.

The locally inspected `udisinghania/ERAv5/Week 14` implementation uses a 20,166,912-parameter dense model, vocabulary 8,192, GELU FFNs, LayerNorm, learned positions and tied embeddings. Its converter copies the two GELU FFN matrices into four experts and normalizes selected router weights. G5 uses three-matrix SwiGLU, RMSNorm, GQA/RoPE and the p1536/KAS interfaces. These are functional differences, not just renamed keys. Permissive loading would not be a valid adaptation.

`checkpoints/dense_final.pt` and `checkpoints/moe_final.pt` exist locally as substantial files; their contents/hashes were not verified in this audit. Historical validation reports also describe a pretrained dense source, but this audit did not establish that source file's location. Published weight files must not be assumed to contain optimizer/RNG/sampler state. A same-stage AdamW resume cannot be relabelled as Muon resume evidence.

**Consequence:** the historical assignment is a mechanics reference. A compatible trained G5 dense source is still unverified. If none is available, the minimum missing work is a small G5-compatible dense seed, not target-model training or a new pipeline. Its training cost must appear in the budget. Check this before starting any new seed run.

## Candidate stage sizes

Pure arithmetic from `harness/sizing.py` at the approach-note base `8440077f24e89fab7d8baefa86d857ccd8c2978f`. Common candidate settings: width 768, 12 query heads, 4 KV heads, vocabulary 131,072, KAS V2 input/head, MTP off and all-global attention for the prototype. These are experiment candidates, not recommendations for either target model.

| Candidate | Layers | Routed / shared | Top-k | FFN width | Total parameters | Active parameters |
|---|---:|---:|---:|---:|---:|---:|
| Dense-equivalent proxy | 8 | 1 / 0 | 1 | 1,536 | 52,628,257 | 52,628,257 |
| Initial MoE | 8 | 8 / 1 | 2 | 192 | 56,210,209 | 34,976,545 |
| Depth-grown MoE | 9 | 8 / 1 | 2 | 192 | 61,772,065 | 37,884,193 |
| Expert-grown MoE | 8 | 16 / 1 | 2 | 192 | 84,570,913 | 35,025,697 |
| Combined stage | 9 | 16 / 1 | 2 | 192 | 93,677,857 | 37,939,489 |

The first row uses the existing MoE formula as a dense-equivalent arithmetic proxy and includes 6,144 redundant router parameters. A true dense implementation must remove or explicitly account for that difference. All rows fall within 49M-100M total parameters, but memory, speed, numerical behavior and real module counts are not yet verified. The proxy's functional equivalence on valid tokens must be checked before use; it is not already a trained checkpoint.

This sizing does **not** settle upcycling: the source FFN is wider than an expert, the shared expert is also narrow, and top-2 plus one shared expert uses less FFN computation than the dense source. Inherited neuron partitions and their scaling need a specific recipe and tests. A full dense shared FFN cannot be represented by the current single-width MoE configuration. Shape feasibility alone is not a reason to select this candidate. The small active ratios also differ from the target ratios; the prototype tests transfer mechanics, not final sparsity quality.

Reproduce the table from repository root (stdlib-only; no GPU or model construction):

```python
import importlib.util

path = "teams/05-architecture/harness/sizing.py"
module = importlib.util.spec_from_file_location("sizing", path)
sizing = importlib.util.module_from_spec(module)
module.loader.exec_module(sizing)
stages = [(8, 1, 0, 1, 1536), (8, 8, 1, 2, 192),
          (9, 8, 1, 2, 192), (8, 16, 1, 2, 192),
          (9, 16, 1, 2, 192)]
for layers, experts, shared, top_k, hidden in stages:
    spec = sizing.spec(768, layers, 12, 4, hidden,
                       num_experts=experts, num_shared=shared,
                       top_k=top_k, head="kas_v2")
    result = sizing.count(spec)
    print(layers, experts, shared, top_k, hidden,
          result["total"], result["active"])
```

## Before freezing the experiment plan

1. Select the compatible source representation and confirm trained-source availability. Keep the existing KAS/tokenizer/scoring contracts; do not load unrelated GELU weights by name/shape.
2. Resolve full-copy versus inherited partitioning and shared/routed output scaling. If the candidate above has an unsuitable transfer cost, change it before training rather than force it to satisfy only a size check.
3. Write explicit 8-to-9 layer mapping alternatives, including the trained-terminal and interior-terminal cases; specify head adaptation policy. Target-model attention motifs remain a separate input from Design 1/2.
4. Agree optimizer transition and LR policies with #893 and routing-window interface with #892. Pin the current shape-based optimizer revision and intended idle-expert semantics before training.
5. Freeze matched comparison arms, two training seeds, 100M-500M token accounting, held-out bytes and predeclared acceptance checks. Reuse identical source/control work; do not prescribe a large fixed run count before budgeting.
6. Only after those choices: verify actual parameter counts, sample correctness/recovery, then measure laptop/Kaggle memory and rate to approve the full run budget. Those checks have not been run in this audit.
