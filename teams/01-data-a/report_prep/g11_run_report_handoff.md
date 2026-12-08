# Data A handoff for the G11 run report

Local coordination and evidence record. Keep this file out of the public report and the public report PR.

Data A's internal draft target is 10 Dec 2026. G11 proposes 12 Dec 2026 for the sections due before the main run. The Training Run is due after the main run. Data A confirms the General Text and Code outline and scope only. Draft text and publication still need review.

## Evidence by report subsection

| Section | Evidence and scope | Required to close |
|---|---|---|
| Background / source preparation | [B1 inventory](../supply/README.md), [B2 workflow](../onboarding/README.md), [bounded pilot index](../onboarding/results/README.md). B1 inventory merged in [#959](https://github.com/theschoolofai/era-v5-lab/pull/959) and licence/revision corrections in [#1263](https://github.com/theschoolofai/era-v5-lab/pull/1263). B2 [#974](https://github.com/theschoolofai/era-v5-lab/pull/974) records draft candidate work and the [TSAI hold](https://github.com/theschoolofai/era-v5-lab/pull/974#issuecomment-7391297051). The [Parquet specification](https://parquet.apache.org/docs/file-format/) describes the format. | Confirm any named examples and their scope for disclosure. |
| Background / cleaning and normalisation | [B2 conversion notes](../onboarding/README.md) describe candidate NFC and preservation. [Cleaner cards](../spec_v1_4/sheets/specv1_4_cards.md) and [NFC scope audit](../jobs/logs/2026-12-03-nfc-scope/README.md) establish different scopes for conversion, cleaning and encoding. Cite [Unicode Normalisation Forms](https://www.unicode.org/reports/tr15/) when describing NFC. | Establish which statements apply to which layer. |
| Background / exact and near duplicates | [H1 digest](../dedup/h1_sha256.py), [MinHash signatures and banding](../dedup/minhash_overlap.py), [H1/H2 design](../dedup/dedup_design_v1.md), [H3 design](../dedup/h3_design_v1.md) and [sample comparison](../jobs/logs/2026-11-23-minhash-overlap-sample/README.md). H3 compares cross-language candidates. MinHash and locality-sensitive hashing references are in the Background draft. | Keep implementation and experiment claims tied to these files. |
| Background / tokenisation and shard writer | [Shard format](../shards/shard_format_v1.md), [writer](../shards/shard_writer.py), [B5 deterministic writer check](https://github.com/theschoolofai/era-v5-lab/pull/1010). | Describe the shard format as lab implementation. Cite the Tokenizer team's published references for tokenizer methods. |
| Background / streaming, provenance and verification | [Streamed provenance](../shards/provenance.py), [part invariants](../pipeline/part_invariants.py), [runbook](../pipeline/RUNBOOK_streamed_run.md), [two-part rehearsal](../jobs/logs/2026-12-04-stream-rehearsal-two-parts/README.md). The rehearsal used a different configuration. | Describe the mechanism and scope of verification. |
| Training Data / inventory and selection | [B1 supply tables](../supply/README.md) and [first-stage supply analysis](../mix/first_1t_supply_gap.md), including [#1433](https://github.com/theschoolofai/era-v5-lab/pull/1433). Provider estimates and possible repeat exposures are planning inputs. | Approve any published source names and selected subsets. |
| Training Data / onboarding and admission | [Readiness contract](../onboarding/contracts/readiness-gate.md), [#1259](https://github.com/theschoolofai/era-v5-lab/pull/1259), [registry](../../02-data-b/registry/source_registry_v1.csv), [lane caps](../../02-data-b/supply/source_list_v1_caps_1t.csv), [stream admission guide](../../02-data-b/pipeline/stream_v1.md). B2 evidence covers bounded conversions and isolated dispatch. Cleaner and pack-table registration are separate from admission. The sealed sidecar binds part records to the queue. | Match actual queue and sidecar hashes, stage approval, selected revision/subset, splits, and committed coverage. |
| Training Data / cleaning and quality | [Merged data card #1690](https://github.com/theschoolofai/era-v5-lab/pull/1690), [cleaner config](../jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json), [v1.5 implementation](../spec_v1_5/clean.py), [v1.5 preflight](../jobs/logs/2026-12-07-v15-preflight/README.md), [historical D5 evidence](https://github.com/theschoolofai/era-v5-lab/pull/1150). Preflight used an earlier v1.5 pin. Historical quality and harm results describe their tested sources. | Capture executed cleaner and config hashes, keep/fix/drop/error counts and pin-specific quality and harm findings. |
| Training Data / actual deduplication | [MinHash decision #1582](https://github.com/theschoolofai/era-v5-lab/pull/1582), [effective config](../jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json), [stage template](../../02-data-b/pipeline/stages_top1m_v14.json), [part provenance](../shards/provenance.py) and [finisher](../pipeline/finish_data_a.py). See the configuration record below. | Verify disabled-stage records, absent signatures and drop list, and loader settings against the executed run. |
| Training Data / tokenisation and sharding | [Shard format](../shards/shard_format_v1.md), [encoder integration audit](../audit/g1_production_encoder_integration_audit.md), [dictionary readiness audit](../audit/g1_final_dictionary_indic3_audit.md). Follow-up [#1540](https://github.com/theschoolofai/era-v5-lab/pull/1540), [#1566](https://github.com/theschoolofai/era-v5-lab/pull/1566) and [#1572](https://github.com/theschoolofai/era-v5-lab/pull/1572) supplied dictionary-mode paths. | Match effective tokenizer, dictionary, encoder and byte-table hashes. Check shard summaries, document maps, boundary markers, writer exclusions and verification results. |
| Training Data / streaming and committed artefacts | [Streamed runbook](../pipeline/RUNBOOK_streamed_run.md), [C6 rehearsal](../jobs/logs/2026-12-05-c6-production-checks/README.md), [read-back #1588](https://github.com/theschoolofai/era-v5-lab/pull/1588). Admission and runtime audit fixes are recorded in [#1701](https://github.com/theschoolofai/era-v5-lab/pull/1701), [#1708](https://github.com/theschoolofai/era-v5-lab/pull/1708) and [#1705](https://github.com/theschoolofai/era-v5-lab/pull/1705). | Bind the run, queue, done markers, part manifests and objects to the store check, sampled verification and read-back receipt. Check which audit fixes the executed revision contains. |
| Training Data / evaluation contamination | [No-F2 ruling and change #1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [B4 check](../jobs/logs/2026-11-29-b4-leak-check/README.md), [G9 fingerprint policy](../../09-evaluation/fingerprints/V3_FROZEN.md) and [model-card policy #784](https://github.com/theschoolofai/era-v5-lab/pull/784). B4 tests train/held-out leakage. F2 checks benchmark fingerprints. | Ask G9 for any independent main-run check, with revision, datasets, split and file coverage, methods and approved findings. Record the skipped stream F2 step and keep hits unmeasured by F2. |
| Training Data / composition and limitations | [Streamed data card](../data_card_v1.md), [part invariants](../pipeline/part_invariants.py), [D4 mixture evidence](../mix/mix_design.md), and [historical batch card](../data_card_v1_sections_aneeshads.md). The November batch's approved input/staged lists, totals and leak evidence belong to that run. | Reconcile rows, tokens and bytes by pack and effective split. Report lane/language aggregates with their denominators, and distinguish stored data from input actually consumed by the loader. Obtain TSAI approval for each published number. |
| Licence and Attribution | [Merged G11 section #1699](https://github.com/theschoolofai/era-v5-lab/pull/1699), [G10 licence table](../../10-post-training/licences/licence_table.md), [B6 evidence](../jobs/logs/2026-11-29-b6-licence-rule1.md), [attribution builder #1047](https://github.com/theschoolofai/era-v5-lab/pull/1047) and [builder contract](../pipeline/attribution_v1_task.md). | Resolve stage-specific terms with G10 and TSAI. Review source-level credits, per-file code credits, missing metadata and release wording. |
| Contributors and Acknowledgments | [G11 contributor table](../../11-release/report/contributors_and_acknowledgments.md), [Data A delivery evidence](../lab5_evidence.md), and audit below. | Confirm team contribution wording and close notice review with Release. |
| The Training Run | [Handover contract](../pipeline/RUNBOOK_streamed_run.md) and [finish receipt implementation](../pipeline/finish_data_a.py). | Provide executed revision and pins, queue and sidecar hashes, committed corpus and split totals, complete S3-verified receipt, loader configuration and trainer consumption record. Infrastructure and Monitoring own run dates and events. TSAI clears disclosed identifiers and totals. |

## Stream configuration and production evidence

The local review baseline is `746a6ed2`, with data card update #1690. The effective `stream-v14/run_of_record/cfg/clean.json` pins cleaner v1.5. The manifest's empty stage/check lists record configuration, and the run-of-record README and template comments still describe earlier settings. Use machine-read settings over those comments. Template defaults, per-pack replacements and any launch overrides require confirmation from the executed run.

| Step | Recorded configuration | Check against the executed run |
|---|---|---|
| Overlap and MinHash | `minhash: false`. The cleaner emits no MinHash signatures. The separate batch overlap job is skipped. | Match the config hash and manifest status. Verify absence of signature outputs. |
| H3 | No cross-language H3 stage in the streamed stage list. Earlier Hindi-English held-out rulings belong to batch evidence. | Inspect effective per-pack stage lists. |
| Deduplication and apply | Batch H1/H2 and post-stream global R2b are disabled. The writer reads cleaned parts directly. Overlap, dedup and apply provenance use `minhash_disabled` with an empty drop-list hash. | Check manifests and the skipped R2b, reconcile, stamp and stamped-check steps in the receipt. Confirm no loader drop list. Exact copies, near copies and translations can remain, including across splits. |
| F2 | `--no-f2` per #1392. Part provenance records `not run by decision`, an empty fingerprint-set hash and no F2 report. | Check manifests and summaries. Report benchmark hits as unmeasured by F2. Keep G9 evidence scoped to the data that G9 checked. |
| Survivor loss | Inapplicable for this configuration. Dedup generated no survivor groups and F2 generated no drop report. | Confirm both skipped steps. Treat survivor loss as inapplicable instead of recording a measured zero. |

## Licence and Attribution wording for G10 review

Proposed addition under **Pre-training data attribution** in the merged G10 section. This draft is ready for review as policy wording. The final source list remains with the existing placeholder.

### Draft text

Data A records the stated licence and its source during intake.
Data A also records access restrictions, required credits and the generator model for synthetic data where available.
The Post-training team maintains the shared licence table. TSAI confirms which data and subsets may enter training.

Dataset-level notices and upstream credits apply at different levels.
For code, the record also needs applicable repository and file notices.
The final source list, revisions, selected subsets and attribution notices are [text: waiting for TSAI].

### Reconciliation before final attribution

1. Freeze the execution revision, effective stage and cleaner pins, exact executed queue and sealed admission sidecar, and the approved registry, lane cap and source-list snapshots. Match every executed part to its admission identity, approval scope, source revision, config, split and file, row group or other selected subset. Record queued parts that were skipped, rejected or left empty separately.
2. Use the done markers and their committed upload inventories to select part manifests, shard summaries and document maps. Check uniqueness and coverage by pack, split and part. Match each artefact and hash to the invariant report and finish receipt. Require the handover states `complete` and `s3_verified` before recording production handover.
3. Build the written-document set from committed maps. Reconcile raw, cleaned, written and excluded records by part and split. Join written records back to the exact raw part or reviewed credit sidecar using document and part provenance. Require one unambiguous credit record per written document and verify counts and hashes.
4. Apply the G10 decision at the correct stage and subset. Carry the source URL where available, dataset/revision, licence evidence, required dataset credit and applicable upstream repository/file credit. Log missing licence, revision and source fields and ambiguous joins. Apply a missing-data disposition only where TSAI approved it for this run. Keep restricted row-level details in the artefact channel.
5. Validate the stream-specific join before using the historical `attribution_v1.py` contract for this stream. Its existing job expects November batch ledger and reconciliation inputs. Its sample tests and historical missing-revision disposition establish precedent for that batch. Obtain G10 and TSAI sign-off on the new reconciliation and what G11 may publish. Keep corpus inclusion and model release licence decisions distinct.

The historical B6 licence handling is a batch rule about metadata and survivor eligibility. The current G10 table records purpose-specific decisions, including holds and evaluation-only uses. Ask G10 and TSAI to resolve any apparent differences before publishing. Reviewers on #1699 required exact citations and removal of a blanket share-alike legal statement. The latest Release re-review also flagged the remaining CC BY-SA wording as too broad. G10 can qualify it to cover rows that TSAI has allowed. See [#1699](https://github.com/theschoolofai/era-v5-lab/pull/1699).

## Contributor and external-code attribution audit

The Data A contributor row covers source inventory and onboarding trials, cleaning and deduplication tools, shard writing and verification. This wording credits team implementation and trials at their supported scope.

Preliminary review at `746a6ed2` used the tracked Data A file inventory, licence/SPDX and copy/adaptation markers in implementation and release artefacts, notebook source and metadata, targeted file history, and the [Release import and notice plan](../../11-release/release/public_repo/PLAN.md). Marker searches and selected history establish the findings below. Unmarked adaptations, the origin of individual rule snippets and dependencies included in the eventual package remain open.

| Finding | Follow-up |
|---|---|
| Release's existing notice list contains no file under Data A. Licence strings in cleaning rules, fixture headers and dataset audit notes often describe input content. | Review flagged source and fixture provenance with Release before clearing the notice record. |
| [Historical registry viewer](../rules/registry.html) embeds contributor-submitted rule code. The [registry README](../rules/README.md) records missing historical source files. Active cleaners draw from reviewed in-repo sheets. | Recover relevant submission revisions, check upstream origin of the embedded and incorporated snippets, and retain required credits if Release includes them. |
| [Audit reproducer](../audit/rotation_patilvijay23/reproduce.py) loads a separate pinned lab checker from #482. [Proxy trainer](../mix/proxy/train_proxy.py) imports the lab Architecture optimiser. The [independent mixture check](../mix/check/d6_check_plan_runs.py) reuses frozen lab plan constants. | Record lab provenance and trace the optimiser and checker if bundled. Close any inherited notices at the actual source paths. |
| [Worker requirements](../pipeline/requirements_worker_top1m.txt) pin dependencies including PyArrow, Pygments, tree-sitter and tokenizers. [H3](../dedup/h3.py) calls external libraries and embedding models. The [quality notebook](../quality/d5_score_kaggle.ipynb) is a lab artefact with no copy or licence marker found in source or metadata. | Review actual distributed packages, model artefacts and dependency notices with Release and G10. Treat paper citations and runtime imports as separate from copied source. |
| Upstream code present as training data has a separate attribution path from lab software. The [data card](../data_card_v1.md) points to G10 and the source registry for terms. | Reconcile selected datasets and written records, and preserve applicable original notices. |

Release and TSAI should review the final packaged file list and recorded provenance before approving the public notice text.

## Remaining contributions and integration

| Subject | Contributor scope |
|---|---|
| Cleaning and quality validation | Aneesha, confirmed. Draft the normalisation background and the executed cleaner and quality account. |
| Deduplication | Unassigned. Fill Training Data's actual-stage account and verify the configured disabled modes against manifests. |
| Shard writer | Unassigned. Fill tokenisation and shard methods, and verify executed pins, document counts and exclusions. |
| Streaming and production verification | Unassigned. Fill both streaming placeholders and handover evidence, with Infrastructure and the loader owner. |
| Evaluation contamination | Unassigned. Coordinate with G9, reconcile its checks with B4 and F2, and record approved scope and outcomes. |
| Other support | Unassigned. Reconcile composition and source attribution, support the notice audit, and collect TSAI approvals. |

Keep per-subject drafts separate while contributors work. Integrate each into its assigned heading in a small change. Have one integration owner update the shared outline and evidence rows. Align Training Data and The Training Run with Evaluation and Infrastructure before changing shared narrative. Send the licence addition to the G10 owner for insertion in the single canonical section.

### Branch and overlap check

- Local `data-a-run-report` and its fork tracking ref start at `746a6ed2`. The live [TSAI main comparison](https://github.com/theschoolofai/era-v5-lab/compare/746a6ed260a10e63d135ad635fa6ce8e239b7870...main) showed main eight commits ahead with no divergence at the check. The local upstream tracking ref is older than this branch. Synchronisation is needed before the branch is shared. The local draft stays at its original revision for review.
- [#1699](https://github.com/theschoolofai/era-v5-lab/pull/1699) merged as `2dcafeb3`. Its Background edit is in Post-training, beside Data A's Training data block. Its outline edit is in Licence and Attribution, separate from the General Text and Code row and claim additions. A local three-way text merge using the upstream blobs combined both sets of edits cleanly. G10's canonical document exists on TSAI main.
- GitHub open PR title searches for report, Release, G11 and T11 found no direct report-file overlap. The confirmed shared-file overlap is the already merged #1699. Repeat the search before integration.
- The pre-existing untracked B2 shortlist remains separate from the report drafts and validation scope.

### Validation

- G11's style self-test passed. The five report files passed `check_style.py --numbers` with zero errors and the same 57 inherited number warnings as the baseline. The Data A licence excerpt also passed, including when inserted into a temporary copy of the canonical section. That copy retains the canonical section's existing CC BY-SA number warning.
- The repository's PR hygiene scanner found zero violations across the six changed Markdown files. Team paths, file type, file size, whitespace and added local links passed working-tree checks.
- The cleaner matched its configured digest. The default and 62 pack templates checked omit overlap, H3, dedup and apply stages and include `--no-f2`. These checks verify recorded configuration. Executed artefacts and sign-offs remain pending.
