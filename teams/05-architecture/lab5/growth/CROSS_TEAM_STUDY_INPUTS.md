# Cross-team inputs for the next DT3 comparison

Review date: 29 November 2026. PR heads below are read/reviewed, not merged or
independently rerun by this audit. Existing frozen results remain unchanged.

| PR | Pinned head | Useful input | Evidence / restriction |
|---|---|---|---|
| [#892](https://github.com/theschoolofai/era-v5-lab/pull/892) | `b427cef3` | Persisted growth sampling window and A4b probability-plus-bias arm | CPU inside-window resume proof reported at 3f741ca6; GPU and trained post-growth protection still need qualification. Head includes later evidence. |
| [#893](https://github.com/theschoolofai/era-v5-lab/pull/893) | `1d746881` | Original LR peaks/WSD, recipe switches and averaging utility | Recipe test plan; a different 82M source cannot replace our converted-parent control. Do not enable z-loss/QK-norm in only one growth arm. |
| [#946](https://github.com/theschoolofai/era-v5-lab/pull/946) | `056840ef` | Residual-stream result and ownership of DroPE/discovery | ~1.22M synthetic net, three seeds, held-out CE; not our 49M-100M BPB evidence. DroPE/discovery/scaling-law runs unmeasured. |
| [#906](https://github.com/theschoolofai/era-v5-lab/pull/906) | `c51e38f5` | A1/B3 shapes and reproducible parameter/memory arithmetic | 29.71B/2.53B and 98.33B/3.96B. Memory is estimated with 20GB activation reserve. B3 misses activity band/FP32 fit; PR also has root .gitignore guard issue. |
| [#953](https://github.com/theschoolofai/era-v5-lab/pull/953) | `c057a9a3` | Reusable missing/zero gradient classification and on/off comparison | Tiny CPU fixture validated; KAS/GPU/precision paths unmeasured. Does not detect near-zero starvation or prove numerical gradient parity. |
| [#968](https://github.com/theschoolofai/era-v5-lab/pull/968) | `b2d38b7f` | Stephen owns the team evidence register | Current entry still calls #897 approach-only. Provide measured/computed/estimated entries; do not take over the register or call our short runs full-budget results. |

## Immediate scientific question

Does a short persisted probability-plus-bias window prevent starvation after
expert expansion while preserving BPB and acceptable speed? Compare unprotected
versus protected from the same trained eight-layer, eight-expert parent. Expand
both to eight layers, sixteen experts, top-2, expert width192: **81,031,969 total
parameters**, inside the brief's size range. This reuses the existing 52.67M
trained parent and avoids generating a new nine-layer parent just to screen
routing. It does not reuse the over-limit 115.69M expanded run as the target.

Keep checkpoint, perturbation realization, optimizer-transfer policy, LR/reset,
data order and target exposure fixed between arms. Add parent-family coverage
and sibling co-selection, plus per-layer load and BPB-over-token measurements.
Qualification must persist start/length and CPU/CUDA sampling RNG, activate only
routed experts, and never reopen the window on ordinary resume. Integrate only
the required routing changes; do not transplant #892's optimizer or permissive
smoke resume behavior over our pinned #919 guard.

A 1M continuation per arm/seed is a possible **new screening budget**, not a
replacement for the instructor's 100M-500M requirement. Duration and evaluation
points are proposed, not frozen. Include post-window exposure: a 200-update
window alone cannot establish behavior after it ends. Estimate actual loss
targets per update before choosing the window duration.

## Reversibility: available reference, unsupported current combination

G6 already has midpoint recurrence and route replay in
`teams/06-performance/models/reversible.py`; `models/gpt.py` supplies the block
update/inversion interface. G5's current model is an ordinary residual stack and
rejects reversible=true. G6's `models/config.py` also explicitly rejects
head_mode=kas_v2 with reversible=true. [Issue #856](https://github.com/theschoolofai/era-v5-lab/issues/856)
remains open for that combination. G6 now contains a KAS implementation, but
that does not establish reversible/KAS compatibility.

A midpoint constant is meaningful only inside a supported reversible backbone.
Changing G5's flag cannot convert its existing residual checkpoints into that
recurrence while preserving trained function. A reversible experiment needs an
explicit architecture/transfer mapping, numerical forward and gradient parity
against an ordinary-autograd midpoint reference, routing replay, reconstruction
error over depth, and KAS/optimizer/resume validation. The #953 classification
check is useful but cannot replace numerical gradient comparisons.

Memory and speed must then be measured with the same body/head, batch, length
and precision. Our current T4 shapes fit; there is no evidence that recomputation
would improve their speed or BPB. Reversible feasibility is a separate bounded
investigation if G6 closes #856, not a silently enabled arm of the routing pair.

## Study interpretation

Our BPB values cannot be ranked against LightningLM's reported training loss:
the metric, data, tokenizer, architecture, source maturity and token budget are
different. The current experiment establishes local comparisons and failures,
not superiority or inferiority to its full lineage. We have not yet demonstrated
a broadly useful growth advantage under the prescribed full budget. The next
comparison should resolve our observed failure rather than assume all borrowed
techniques compose or improve it.
