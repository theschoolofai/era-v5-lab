# Explicit depth growth and head handling

Model-state depth conversion is implemented. The actual eight-layer sparse prototype (52,671,265 parameters) grows to nine layers (57,790,753) under each of the three planned maps. These are **untrained CPU correctness results**; no map has been selected by loss, BPB or recovery evidence.

## Maps

Human-readable source layer IDs below are **one-based**. The Python API and receipts are explicitly **zero-based** (`index_base=0`). Each destination layer receives the complete recorded source block, including its norms, attention, experts, router and balancing bias.

| Candidate | Source-layer sequence | New copied destination layer | Ends on source terminal? |
|---|---|---:|---|
| Terminal stack | 1,2,3,4,5,6,7,8,8 | 9 | Yes |
| Interposed | 1,2,3,4,4,5,6,7,8 | 5 | Yes |
| Interior end | 1,2,3,4,5,6,7,8,4 | 9 | No |

The converter requires a strictly deeper target, one valid source index per destination and retention of every source layer. It rejects pruning, silent changes to width/expert/head settings, unknown block roles and incompatible attention roles. Source and destination runtime settings must agree with their declared roles, including G/L attention, window, RoPE, heads, gates/sinks, expert routing and normalization. A G/L pattern is checked at every mapped position; matching matrix shapes alone are insufficient.

Conversion must occur between updates: pending router balance/load counters are rejected. Every target parameter/persistent buffer receives a recorded source key and hashes. The source, initial destination and training RNG are unchanged by building the conversion. Loading checks the complete key set, dtype, shape, mapped values and receipt before changing the target.

External KAS byte/codec buffers must match before conversion, including nonpersistent head indices/offsets/scales. Loading an embedding's persistent byte table does not reconstruct a head that was initialized with a different table. This guard also applies to the existing dense-to-MoE converters.

## Head and optimizer policy

Copy the input, final norm, head and any global MTP head by their explicit roles. The receipt records the source terminal layer and which source layer now ends the target stack. **Every map requires held-out interface validation**, including those ending on the source terminal. Copying the terminal layer does not preserve its input distribution.

For an interior-ending candidate with a lower short-run training loss, retain the inherited head and evaluate matched all-parameter continuation/recalibration on fixed held-out bytes. Account for those tokens. Do not promote it from training loss alone. A validated terminal-ending candidate remains the fallback until the interior-ending path's held-out recovery and restart checks pass. The current receipt records `recovery_status=not_tested`; this module does not execute recalibration or a promotion gate.

The first destination occurrence of each source layer records `copy_source_state`; additional copies record `reset_new_layer_state`. External unchanged roles record `copy_source_state`. These are optimizer-transfer **intents only**. No optimizer state is migrated here and no parameter is frozen. Native stage checkpoint/optimizer migration remains separate implementation work.

## Reproduce

After producing the frozen-p1536 artifact-validation receipt described in [COPY_REFERENCE.md](COPY_REFERENCE.md), run from repository root:

```powershell
python teams/05-architecture/tests/test_week2_growth_reference.py -v
python teams/05-architecture/tests/test_week2_growth_sparse.py -v
python teams/05-architecture/tests/test_week2_growth_depth.py -v
python teams/05-architecture/harness/check_growth_depth.py --input-validation C:/path/evidence/growth-artifact-validation.json --out C:/path/evidence
```

The runner constructs the real frozen-p1536/KAS model, performs inherited sparse upcycling, then checks all three nine-layer maps. It emits `growth-depth-evidence.json` and `growth-depth-receipts.json` with identities, source lineage, code hashes, all mapped values, head metadata, environment and commands. It saves no model weights and invokes no optimizer.

## Result, 28 Nov 2026

All **37 combined checks pass**: 16 dense/copy-reference tests, 10 sparse tests and 11 depth tests. Depth checks cover independent source-block composition and input gradients, hybrid attention roles, head/auxiliary-head copying, optimizer intents, invalid maps, pending counters, unknown roles and rejection before target mutation. Additional shared guards reject same-shape byte-table and nonpersistent head-buffer mismatches.

On the real-size CPU FP32 prototype, all three candidates match an independent composition of source blocks in the specified order: maximum valid-token logit error **0** in this deterministic probe (acceptance atol=1e-4, rtol=1e-4). Each accounts for **299** target state entries. Source state and conversion RNG remain unchanged.

All three grown models differ from the original eight-layer source. Their correctness against the explicit mapping does not establish useful training behavior, head recovery, a winning map, checkpoint restart or target-scale depth suitability.
