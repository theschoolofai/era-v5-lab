# Growing the lab model: what we tested, what failed, and what changed

G5 Design Task 3, 30 November 2026. @udisinghania. Includes the agreed LR reset/re-warm contribution to #893.

## Study question and present answer

Can we grow a trained dense model into a deeper, larger MoE while retaining useful computation, restoring its training state correctly, and keeping the new experts useful?

We investigated this through two growth experiments and one focused LR follow-up. **Run 1** screened upcycling, depth mappings, expert duplication and LR re-warm. **Run 2** reused the same trained dense checkpoints but introduced an always-on shared expert, tested how to choose its inherited channels, and added a temporary constraint on selecting sibling experts.

The result is a working, auditable growth study with mixed quality outcomes and a clear routing failure. Run 1 favored its terminal-ending depth map in both seeds; Run 2 did not reproduce a universal mapping preference. In Run 2, informed shared-channel selection alone lost to fixed selection at both final endpoints. Adding family protection improved that informed lineage in both seeds, but did not consistently beat the simpler alternatives. Every final Run 2 policy still developed severe expert-load concentration after its protection window.

**Proposed growth solution, to be tested to TSAI's protocol.** These are short screens, not production recommendations. The required 100M-500M tokens per growth step are not met.

## Experiment map

![Four-stage measured lineage, A-D comparisons, separate Run 3 warm-up branch and recovery-evidence boundary](figures/study-overview.png)

The two rows trace fixed and informed sharing through Run 2. Terminal and interior depth candidates are both tested; only the predeclared terminal parents feed the final A/C and B/D expansions. The dashed branch starts Run 3 from the trained fixed terminal-depth parent with a fresh conversion and cold optimizer reset, not from the trained final A checkpoint. Recovery qualification is separate engineering evidence.

[Vector version](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/figures/study-overview.svg). Reproduce with `python teams/05-architecture/lab5/growth/plot_study_overview.py` (Matplotlib required). Exact counts and per-stage comparisons are in [DT3_DELIVERY.md](DT3_DELIVERY.md).

## 1. Why these operations and these papers?

We combined small, testable ideas to answer separate transition questions. A citation supplies motivation or prior art; it is not evidence that our local adaptation works.

| Source | Specific contribution to our reasoning | What our experiment does, and does not do |
|---|---|---|
| [LightningLM, §5.1 and §7.1](https://lightninglm.theschoolofai.in/) | Inherit trained FFNs rather than replace learned computation | Copy/partition trained channels and perturb them; no SVD expert initialization |
| [LightningLM, §5.2](https://lightninglm.theschoolofai.in/) | A copied terminal representation has a learned relationship with the head | Test explicit maps; do not assume terminal-ending always wins |
| [LightningLM, §5.4, §7.2 and §7.4](https://lightninglm.theschoolofai.in/) | Transfer must follow target keys and architectural roles | Strict checks and role receipts; matching shape alone is insufficient |
| [LightningLM, §5.5 and §7.3](https://lightninglm.theschoolofai.in/) | Duplicated families can starve before differentiating | Clone/perturb, measure family traffic and test temporary protection |
| [Qwen1.5-MoE: Architecture and Upcycling](https://qwenlm.github.io/blog/qwen-moe/) | Fine-grained inherited experts and shared/routed computation | Background for partitioned inheritance; not a reproduction of Qwen's recipe |
| [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | Shared-expert isolation as a way to separate reusable computation | Motivates the shared/routed architecture; does not establish our channel selector |
| [Share First, Route What Remains, §II-B/II-C and §III-B](https://arxiv.org/html/2608.10392v1) | Which computation is shared affects what routed experts need to provide | Inspired our fixed-width cross-domain selector. We do not implement its token-adaptive blocks, dynamic routing count or regularizer |
| [Orthogonal Growth, §3.1-3.3](https://arxiv.org/html/2510.08008v2) | Layer copying and noisy expert duplication are growth primitives | Prior art for the operators, not a novelty claim for copying them |
| [Expert Upcycling, §3.2-3.4](https://arxiv.org/html/2604.19835v2) | Increasing expert count at fixed top-k and studying recovery | Uniform duplication only; utility-guided unequal duplication remains untested |
| [When is Warmstarting Effective?](https://arxiv.org/abs/2605.13405v2) | Initial performance preservation and eventual recovery are different questions | Measure recovery and endpoints; its dense-model conclusions are not MoE guarantees |
| [Depth Delusion](https://arxiv.org/abs/2601.20994) | Depth must justify its cost rather than be treated as interchangeable capacity | Compare depth mappings and cost; no target critical-depth optimum is validated here |

The cross-domain minimum-normalized contribution score, fixed width 256, and the particular family-constrained comparison are our local experimental choices. We make no claim of novelty priority. Qwen3/3.5, Kolibri and DeepSeek architecture specifications remain wider DT1/2 inputs, not unmeasured training methods claimed by this experiment.

## 2. Common measurement rules

Both runs use the lab model, KAS v2, two seeds (1234/1235), FP32 and sequence length 2048. Evaluation scores the same 1,059 held-out documents: 549,042 scored tokens and 3,775,551 original UTF-8 bytes. BPB is summed NLL divided by log(2) and those bytes, not an average of batch BPBs.

Within a comparison we hold the parent, data order, exposure and non-tested settings fixed. Optimizer grouping follows TSAI: every 2D matrix uses Muon; scalar/1D parameters use AdamW; no Muon weight decay, SGD or frozen 1D group. Muon momentum must be checkpointed.

**Across the two runs, conditions differ.** Packing/sampling, continuation length, expert width, depth, shared computation, upcycle perturbation and routing treatment changed. Thus a lower absolute Run 2 BPB is not a controlled estimate of the benefit of sharing or protection. Comparisons must be made within the appropriate run, branch and seed.

## 3. Run 1: establish the growth operators and their controls

### Design

We first trained an 8-layer, width-768 dense source with FFN width 1536, approximately 1M scored targets per seed. Dense is represented by one expert selected for every token. We then screened continuations of approximately 200k targets per arm, rounded to complete batches.

There are **24 stage/seed records**: two dense sources plus 22 continuations. Total scheduled exposure is 6,416,897 scored targets, counting each trained branch once. No shared expert is present in this run.

```mermaid

flowchart TD

 D["Dense source: 8L / 52.63M"] --> DC["dense_control"]

 D --> MC["moe_copy"]

 D --> M["moe: perturbed upcycle"]

 D --> NW["moe_no_rewarm"]

 M --> C["moe_control"]

 M --> S["depth_stack"]

 M --> T["depth_terminal"]

 M --> I["depth_interior"]

 T --> TC["depth_control"]

 T --> EC["experts_clone"]

 T --> E["experts: perturbed expansion"]

```

This graph applies to each seed. Controls are separately trained siblings, not merely initial parent scores.

### What every Run 1 arm means

| Record / arm | Parent and operation | Size | Why it exists |
|---|---|---:|---|
| `dense` | Train the dense source | 52.63M | Supply learned FFNs, not random experts |
| `dense_control` | Continue that dense source | 52.63M | Compare upcycling with spending the same continuation exposure on the parent |
| `moe_copy` | Partition dense FFN into 8 experts of width 192, top-2; zero perturbation | 52.67M | Separate inherited partitioning from added perturbation; sparse conversion is not exact whole-model equivalence |
| `moe` | Same upcycle, relative-RMS perturbation 0.001 | 52.67M | Main inherited MoE path; test symmetry breaking |
| `moe_no_rewarm` | Same perturbed conversion, 0% instead of 5% warm-up | 52.67M | Isolate LR re-warm from peaks and optimizer migration |
| `moe_control` | Continue trained `moe` without adding layers | 52.67M | Depth-growth continuation control |
| `depth_stack` | Copy layers using the stack map below | 73.15M | Test one terminal-ending arrangement |
| `depth_terminal` | Copy layers using the interleaved terminal map below | 73.15M | Test another arrangement and supply the expansion parent |
| `depth_interior` | Copy layers but terminate on source layer 3 | 73.15M | Probe the terminal representation/head interface |
| `depth_control` | Continue trained `depth_terminal` without more experts | 73.15M | Expansion continuation control |
| `experts_clone` | 8→16 experts with zero perturbation, top-2 unchanged | 115.69M | Clone-only expansion control |
| `experts` | Same expansion with relative-RMS perturbation 0.001 | 115.69M | Test perturbation and expanded capacity |

The expanded models exceed the prescribed 100M parameter ceiling. Retain their results as historical screens with that violation; do not apply the violation to the separate 52.67M LR pair.

Run 1 depth maps, zero-indexed:

| Map | Target layers read source layers |
|---|---|
| Stack | `[0,1,2,3,4,5,6,7,4,5,6,7]` |
| Terminal | `[0,1,1,2,3,3,4,5,5,6,7,7]` |
| Interior | `[0,1,2,3,4,5,6,7,0,1,2,3]` |

Both stack and terminal maps end on layer 7; their distinction is the arrangement, not whether they preserve a terminal ending.

### Results and interpretation

![Run 1 paired endpoint differences](figures/bpb-comparisons.png)

*Figure 1. Paired Run 1 endpoint differences; each point uses the same seed and matched continuation exposure. Negative is lower BPB. These are approximately 200k-target screens, not confidence intervals or full-budget results.*

| Difference, arm minus reference | Seed 1234 | Seed 1235 | What it tells us |
|---|---:|---:|---|
| Copy upcycle − dense continuation | -0.052236 | +0.007171 | Inherited sparse upcycling is not consistently better here |
| Perturbed upcycle − copy upcycle | -0.001913 | +0.014983 | Perturbation effect is mixed |
| Re-warm − no re-warm | -0.003987 | +0.027133 | No universal LR re-warm winner |
| Terminal depth − interior depth | -0.021330 | -0.018817 | This terminal map wins this short comparison in both seeds |
| Perturbed expansion − clone-only | -0.092185 | +0.007047 | Expansion perturbation is seed-sensitive |
| Expanded experts − depth continuation | -0.017206 | -0.006899 | Lower BPB against its control, with substantial qualifications |

The expansion gain costs about 14%-15% of useful throughput and more memory; the model also exceeds the size band. Router loads reach 8× even share with up to 14 zero-token experts in one sampled layer. These do not establish balanced, compute-efficient growth.

![Run 1 speed and memory](figures/growth-cost.png)

*Figure 2. Recorded step throughput and peak allocated memory. The 115.69M expansion is marked outside the size band. Step throughput excludes evaluation, startup and writes; it is not whole-pipeline throughput.*

The LR pair is particularly short: seven warm-up updates correspond to only 7,931 / 9,497 scored targets. Both re-warm arms finish above their own initial BPB; no-warm recovers in seed 1235 only. Start/end evaluation cannot reveal the intermediate recovery path. This is a measured mixed outcome, not a missing experiment or a tuned schedule.

## 4. Why Run 2 followed

Run 1 established that the conversions and controls could run, but did not include the always-on shared branch we wanted for the next study, did not measure clone-family co-selection, and expanded past the size ceiling. Its marginal expert counts could not explain whether siblings were consuming the same routing slots.

Run 2 therefore asked two narrower questions:

1. At equal shared width, does training-calibrated channel selection outperform a fixed contiguous selection?

2. During expert expansion, does temporarily selecting distinct ancestral families improve recovery or sustained use of the new capacity?

We reused the **exact Run 1 dense checkpoints**, verified by checkpoint and manifest hashes. We did not start from Run 1's trained MoE or retrain a dense source per arm. That preserves the intended dense-to-MoE lineage and reuses the expensive source training.

## 5. Run 2: inherited sharing and family protection

### Architecture and lineage

| Stage | Layers | Routed experts / top-k / width | Shared branch | Total parameters |
|---|---:|---|---|---:|
| Dense source | 8 | Functionally dense / 1 / 1536 | None | 52,628,257 |
| Upcycle | 8 | 8 / 2 / 160 | One always-on, width 256 | 52,671,265 |
| Depth | 10 | 8 / 2 / 160 | Retained | 62,910,241 |
| Expert growth | 10 | 16 / 2 / 160 | Retained | 92,462,881 |

All shared experts remain trainable. In Stage 2, routed matrices inherit selected channels from eight dense partitions and receive the declared perturbation; the shared branch copies trained channels directly. This narrow additive construction is not a full dense-FFN shared copy and does not preserve the entire parent function.

```mermaid

flowchart TD

 D["Same trained dense source from Run 1"] --> F["Fixed shared upcycle"]

 D --> I["Informed shared upcycle"]

 F --> FT["Trained terminal depth"]

 F --> FI["Interior depth diagnostic"]

 I --> IT["Trained terminal depth"]

 I --> II["Interior depth diagnostic"]

 FT --> A["A: ordinary protected sampling"]

 FT --> C["C: add distinct-family constraint"]

 IT --> B["B: ordinary protected sampling"]

 IT --> DD["D: add distinct-family constraint"]

```

There are ten trained continuations per seed: two upcycles, four depth candidates and four final expansions. Thus **20 continuations, four final policies**, not twenty independent algorithmic ideas. Terminal parents were predeclared for Stage 4; the interior candidates remain diagnostic branches.

### What A-D test

| Policy | Initial shared channels | Final protected window | Matched contrast |
|---|---|---|---|
| A | First 256 trained dense channels per layer | Probability-plus-bias sampling | Simple shared baseline |
| B | 256 training-calibrated cross-domain channels | Same sampling | B−A: shared-selection lineage |
| C | Same trained lineage and expansion initializer as A | Add distinct-family constraint | C−A: protection on fixed sharing |
| D | Same trained lineage and expansion initializer as B | Add distinct-family constraint | D−B: protection on informed sharing |

The selector scores each dense FFN channel using mean absolute SwiGLU activation multiplied by the down-column norm, normalizes within each layer/domain, and ranks the minimum normalized contribution across domains. It uses frozen training-only calibration windows. This favors a cross-domain signal but does not prove causal usefulness or common knowledge.

At final expansion, child `i` inherits parent `i%8` before perturbation. C/D prevent two siblings from occupying both selected slots during the window. All four policies use sampling; A/B are **not** unprotected controls. The request is 275k protected targets, realized as 68 updates in these final jobs. The constraint is training-only and turns off afterward; evaluation uses ordinary routing.

Both depth maps preserve the original eight layers and add two positions: terminal `[0,1,2,3,4,5,6,7,6,7]`, interior `[0,1,2,3,4,5,6,7,0,1]`. These differ from Run 1's twelve-layer maps.

### Quality findings

All twenty jobs completed: **55,030,260 scored targets in 6h44m on free GPU×2**. Each continuation requests 2.75M targets and rounds to a whole batch. The source histories are additional; summing sibling arms does not increase any single lineage's budget.

| Final policy | Seed 1234 BPB | Seed 1235 BPB | Mean BPB |
|---|---:|---:|---:|
| A | 1.444757 | 1.488989 | 1.466873 |
| B | 1.457626 | 1.493469 | 1.475548 |
| C | 1.442925 | 1.489593 | 1.466259 |
| D | 1.449878 | 1.488220 | 1.469049 |

![Run 2 expert-growth recovery](figures/run2/recovery.png)

*Figure 3. Measured full-held-out BPB at logged exposure points. A/C share an initializer, as do B/D. Lines connect sparse observations, not every update. Final quality can improve despite an initial setback; the curves do not identify an exact recovery time between evaluations.*

C has the lowest mean narrowly, but its effect against A changes sign across seeds. B is worse than A in both seeds. D improves over B by 0.007748 / 0.005249 BPB, but does not consistently beat the fixed-shared alternatives. Thus family protection gives a consistent local quality signal in the informed lineage, not a winning combined recipe or proof of healthy specialization.

The depth results are also mixed: terminal beats interior slightly in fixed/1234 and informed/1235; interior wins in the other two cases. Run 1's terminal preference therefore does not transfer as a universal result across these changed mappings/settings.

![Run 2 depth-map recovery](figures/run2/depth.png)

*Figure 4. Both depth candidates within each seed and shared branch. At conversion, the copied head is unfamiliar with the new terminal representation; it remains trainable during continuation. An interior-ending model with lower held-out BPB must be validated, not rejected merely because the terminal heuristic predicted otherwise. Our next-stage parent was fixed before these results.*

| Shared branch / seed | Terminal BPB | Interior BPB | Interior minus terminal |
|---|---:|---:|---:|
| Fixed / 1234 | 1.539673 | 1.540194 | +0.000520 |
| Fixed / 1235 | 1.531657 | 1.528192 | -0.003465 |
| Informed / 1234 | 1.549900 | 1.538571 | -0.011329 |
| Informed / 1235 | 1.533445 | 1.533458 | +0.000013 |

Figure 4 uses different y-axis ranges across panels; compare the candidates within each panel, not apparent slopes across panels. The upcycle endpoints themselves also reverse direction across seeds: informed minus fixed is -0.248461 BPB in 1234 and +0.272868 in 1235. Their sharp late swings are retained, not replaced by each run's best observed score. Final-stage B−A describes the accumulated lineage effect, not an isolated final-step intervention.

### Routing findings

![Run 2 load concentration](figures/run2/routing.png)

*Figure 5. Top: maximum expert load divided by even share in the worst recorded layer. Bottom: zero-load expert-layer slots across the ten layers, out of 160. Every policy reaches 8× somewhere. A zero is a batch observation, not permanent death. The shaded region is the temporary window; loads are sampled every 25 updates, so observed maxima are not a complete peak bound. The 5× line is the brief's failure example, not a newly tuned gate.*

![Run 2 sibling co-selection](figures/run2/families.png)

*Figure 6. Fraction of recorded token-layer observations selecting two siblings. C/D have zero sibling co-selection inside the sampled window; it can return immediately afterward. Preventing sibling co-selection does not ensure equal family traffic, keep all children alive or establish useful specialization.*

The mechanism works where enabled, but does not sustain healthy routing. This separates two questions that a final BPB table alone would miss: **can the model's score improve, and is its expanded capacity being used as intended?** Here the first sometimes improves while the second still fails.

### Cost and integrity

Peak allocated memory is approximately 7.66 / 8.48 / 9.79 GiB across the three growth stages. Expert-growth step rates are approximately 1,512-1,578 targets/s; per-job wall rates, including evaluation/save/import overhead, are approximately 1,060-1,115. Neither is a whole-pipeline rate including every preparation step. Direct GPU idle is unmeasured. The lab computes all expert branches before masking, so fixed top-k is not proof of constant executed compute.

The archive passed 345 evidence checks. All twenty downloaded files passed 244 integrity/state checks: eight full final checkpoints and twelve compacted model-only intermediates. Earlier six-update trained-state recovery and corrected transition qualification are separate engineering evidence, not additional scientific arms. Model-only snapshots cannot resume training.

Two local evaluations of each seed-1234 upcycle endpoint were identical and reproduced Kaggle BPB to about 1.5e-8 / 6.2e-10, with unchanged model state. This narrows evaluation instability as an explanation for the sharp late upcycle swings; it does not establish their training-time cause or replay discarded intermediate checkpoints.

## 6. What the study changes about our growth proposal

| Earlier expectation | Observation | Consequence |
|---|---|---|
| Terminal-ending depth should be safer | Stronger in Run 1, mixed in Run 2 | Test maps and head-interface recovery; no universal depth rule |
| Broadly active channels should make better shared computation | Informed sharing alone loses at final endpoints | Treat the selector as an unvalidated proxy, not discovered common knowledge |
| Protecting families should preserve expanded capacity | Constraint works inside the window; concentration returns | A short protection window is insufficient as a router-health solution |
| Lower loss implies successful expansion | BPB can improve while routing still fails | Quality and capacity-health gates must both be reported |
| Re-warm should help growth | Short paired outcomes are mixed | Keep the state-reset contract; do not claim a tuned warm-up fraction |

The proposed recipe retains inherited weights, explicit key/role maps, checkpointed state and a tested protection mechanism. Its next stage remains conditional on recovery, routing, evaluation and resource gates. We do not recommend advancing a production lineage through the routing failure seen here.

Both target-model paths, exact transfer/optimizer rules, interior-head repair options, stage-by-stage recovery coverage and eight-GPU placement are in [DT3_DELIVERY.md](DT3_DELIVERY.md). Target-scale counts and placement are planning estimates; no target model or EP8 runtime was trained here.

## 7. Run 3: choose a warm-up length after expert growth

The first LR pair was short and mixed. We therefore held the final Arm A architecture/conversion fixed and compared 0%, 1% and 5% warm-up for two seeds, 676 updates and approximately 2.75M targets each. Actual aggregate exposure is 16,507,212 targets, not exposure per arm. **All groups explicitly reset optimizer state**, because the reused depth parents are model-only. This tests schedule length under a reset, not inheritance versus reset or a peak-LR sweep. Converted weights, RNG, data prefix/exposure, batch, routing window and peaks are matched within each seed.

| Warm-up | Seed 1234 BPB | Seed 1235 BPB | Descriptive mean | Warm-up updates |
|---|---:|---:|---:|---:|
| 0% | 1.454209 | **1.489816** | **1.472013** | 0 |
| 1% | **1.451904** | 1.499611 | 1.475758 | 7 |
| 5% | 1.452887 | 1.494577 | 1.473732 | 34 |

There is no consistent winner. Zero warm-up has the lowest descriptive mean; 1% wins seed 1234 while 0% wins seed 1235. Following the declared rule, retain 5% as a provisional reference rather than call it best. Every run improves from initial BPB, but quality during warm-up is unmeasured: evaluations occur only at updates 0, 169, 338, 507 and 676.

![Run 3 measured recovery](figures/run3/recovery.png)

*Run 3 recovery: five held-out measurements per run, with lines only as visual guides. Warm-up boundaries are seven and 34 updates, before the first post-growth held-out evaluation.*

![Run 3 early gradients and LR](figures/run3/stability.png)

*Early pre-clipping gradients and actual LR schedules. Clip 1.0 is active on all 676 updates in all runs. Peaks are Muon 0.006 / AdamW 0.001; warm-up changes the path to the peak.*

![Run 3 routing and families](figures/run3/routing.png)

*All runs first exceed 5× in the update-70 load sample, after the common window ends at 68, and reach 8×. Sampling every ten updates does not locate the exact onset. Sibling co-selection remains a diagnostic, not evidence of healthy capacity or a selection criterion chosen after seeing the results.*

Step throughput is approximately 1,494-1,555 useful targets/s; peak allocation about 9.79 GiB; time-weighted optimizer share 9.5-10.8%. No idle measurement is inferred. Initializers and six final checkpoints passed CPU state/hash verification; saved states are not new interruption proofs. Full tables, provenance and reproduction commands are in [RUN3_LR_RESULTS.md](RUN3_LR_RESULTS.md).

## 8. Limits and remaining validation

The source dense models are short-trained, there are only two seeds, and both runs fall below the token protocol. Run 1's final expansion also violates the size band. Run 2 lacks matched ungrown-parent/scratch controls and changes several settings relative to Run 1. No production scaling, target optimum, statistical significance or target-fit conclusion follows.

Run 3 is complete and remains below protocol exposure. It tests warm-up conditional on a full optimizer reset, not Run 2’s migration policy; mixed rankings do not establish an optimum. See [the LR handoff](LR_RESET_HANDOFF.md). Further routing studies should inspect transition dynamics and persistence beyond protection rather than merely reporting zero sibling selections while that constraint is forced.

The frozen experiments used staged #991/#1006 dependencies with #890's format. Those interfaces are now merged and consumed by #1137; there is no remaining merge wait. Old results retain their original source identities, and current-main CPU checks are separately scoped. DroPE, context extension, curriculum, reversibility, TQP and utility-guided duplication are not claimed as tested components of this study.

### Deferred memory option: reversible midpoint computation

@udisinghania also ran a separate bounded local feasibility check on 29 November, outside Runs 1-3, combining G6 midpoint reversibility with the actual KAS V2 head and the G5 hybrid optimizer. Correctness checks compared reversible execution with ordinary autograd of the **same midpoint recurrence**, not with the ordinary residual backbone. On an free GPU, a 53.19M-parameter model at batch 1/context 1,024 used 1,113.8 MiB peak allocated memory with one-pass reversibility versus 1,303.7 MiB for plain midpoint autograd (14.6% less), while measured step time increased from 0.4098 to 0.4811 seconds (17.4%). Timing averages cover only two post-initialization steps per mode on synthetic inputs, with FP32 parameters and BF16 autocast. Context 128 showed no allocated-memory saving.

This suggests a **future memory-saving option**, potentially for batch/context at a fixed parameter count; increased capacity and training-quality benefits were not tested. Integration was deferred: recomputation inflated expert-count telemetry, and a trained ordinary-residual checkpoint cannot simply enable the different midpoint recurrence. A future study must correct replay accounting and qualify packed masks, state recovery and stability before comparing a separately initialized midpoint lineage. No reversible training is claimed for Runs 1-3 or for current-main integration. The separate local feasibility report and raw records are not included in this PR's evidence audit.

## 9. Reproduce and inspect

- Run 1 source and all records: `evidence/kaggle-screen-v1/frozen-study.json` and `evidence/kaggle-screen-v1/results/audit.json`; existing figures are rebuilt with `plot_growth_results.py`.

- Run 2 source ZIP SHA-256: `9756c5adeddef1e1ddadfa6788622bf06b85f163ad2bf0b593222094529164c9`.

- Run 2 figures/tables: `python teams/05-architecture/lab5/growth/plot_growth_study.py --run2-zip PATH_TO_EVIDENCE_ZIP`. This performs no training and refuses a different archive.

- Generated tables and figure/input hashes: `evidence/run2-study/`. PNG/SVG exports are under `figures/run2/`.

- Checkpoint integrity: `python teams/05-architecture/lab5/growth/verify_returned_checkpoints.py --checkpoint-root PATH_TO_DOWNLOADED_RUN_ROOT --evidence-zip PATH_TO_EVIDENCE_ZIP --out NEW_OUTPUT_DIRECTORY`. This reads tensors on CPU, never trains, and does not constitute an interruption replay. Recorded verification and local evaluation-repeatability reports are under `evidence/run2-study/`.

- Detailed results and engineering scopes: [RESULTS.md](RESULTS.md). Separate LR evidence: [LR_RESET_HANDOFF.md](LR_RESET_HANDOFF.md).

Paper citations explain why a question was asked; source commands, metrics and hashes support the experimental answer. The main findings include the negative results and remaining acceptance failures.

## Current implementation and evidence scope

[#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137) is merged. The historical pre-merge check at `3fc18adf` included all five follow-ups (#1114/#1116/#1117/#1118/#1119) integrated in `3fc18adf`. That historical CPU validation recorded 640 passes, 16 skips and 125 subtests, plus 41 G10 passes. Gate automation is merged; there is no remaining dependency wait for those PRs. These later checks do not change the source/runtime of the measured experiments.

[Tiny synthetic GPU recovery](RECOVERY_EVIDENCE.md#current-runtime-gpu-results) is complete on its recorded revision. [The review checklist](REVIEW_AND_REPRODUCTION.md#review-readiness) separates supplied deliverables from genuine validation limits. [The archive index](ARCHIVE_INDEX.md) preserves historical diagnostics and optional vector exports. No earlier approach comment is treated as implementation acceptance.
