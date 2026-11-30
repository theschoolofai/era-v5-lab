# DT3 preparation while the background study runs

This directory contains provisional planning arithmetic and pinned source inputs. It does not change the training model, production config or running experiment.

- TARGET_GROWTH_PATHS.md and target-paths.json: two four-stage zero-shared reference paths and separately counted shared variants, pinned to #906 revision13184013. No target-scale runs or distributed fit are claimed.
- build_target_paths.py: stdlib-only reproduction; run `python build_target_paths.py` from this directory.
- ../analyze_growth_evidence.py: audit an overnight evidence ZIP and export run metrics, paired comparisons, BPB observations, routing/family samples and PNG/SVG overview. Requires matplotlib for plots, or use --no-plots. Run `python ../analyze_growth_evidence.py EVIDENCE.zip --out NEW_OUTPUT_DIRECTORY`.
- Analysis tooling was checked against the existing engineering qualification ZIP; the test output is not presented here as overnight quality evidence.

## Review corrections

TSAI withdrew approval of #906 in review6104111301. Our pin reproduces only its endpoint arithmetic; head counts, source documentation and study-table correctness still need the owner's reviewed update. A1 uses3072/24=128 with4KVheads; B3 uses4096/32=128 with8KVheads. All memory columns are assumptions, not approved fits. Extra master-copy and temporary-memory assumptions are now explicit in the calculator/report.

Latest #892 follow-up: Deepjyoti reports fixes at1ddaca25 for strict tensor restore, resumed-run attribution, loss caveat, switches-off equality, and every-step confirmation logging. This is an author response, not a new TSAI approval. Our run uses the older pinned sampling implementation, not these later switches or A7/A7x; do not change it mid-run.

## Acceptance register

| Requirement | Current evidence | Still needed |
|---|---|---|
| Dense inheritance, role-aware transfer, strict keys | Existing converter tests and GPU qualification | Candidate code integration/review; trained outcomes |
| Layer mappings and output-head issue | Both maps in current run; target map lists prepared | Audit both-seed BPB; keep target adaptation proposal separate |
| Expert expansion and parent-family protection | Qualification and exact family maps | Overnight family coverage/co-selection and post-window loads |
| Kill/resume at stages |12 recorded new-transition GPU proofs; original dense proof separately scoped | Corrected trained endpoints and target distributed recovery unproven |
| Muon/AdamW shape rule and momentum | Existing native checks; state migration | Report optimizer share from actual run rows |
| Rate and memory | Qualification rates and peak measurements | Overnight end-to-end totals and phase accounting |
| GPU/core idle time | Not directly instrumented | Report this gap; wall-minus-step is not GPU idle |
| Target paths and8-GPU placement | Provisional arithmetic and EP8 communication proposal | Confirm attention period, supported EP8 engine, precision/offload and activation/scratch budgets |
| Reproducible evidence | Pinned sources and scripts; analysis tests | Returned overnight archive, hashes, commands and branch publication |
|49M-100M/two seeds | Current architecture counts and paired design | Verify all returned receipt counts and data-prefix pins |
|100M-500M per growth step | Not met by cheap runs | Compliant continuation evidence or explicit unmet requirement; no waiver inferred |

## Recommendations deliberately deferred

No shared-channel, layer-map or router-policy winner is selected. Keep all thresholds and target-stage training budgets provisional. Do not infer target-scale BPB, throughput or memory fit from the proxy. The current run has no matched ungrown-parent control, so it compares growth choices rather than proving growth beats training a smaller model longer.
