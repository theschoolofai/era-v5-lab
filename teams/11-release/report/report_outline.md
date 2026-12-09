# ERA V5 Lab: run report outline

**Date:** 9 Dec 2026
**Owner of this outline:** Release

The run report is the long public document that explains how the lab built and trained the model.
The V4 run report (https://lightninglm.theschoolofai.in/) is the model for its shape.
This file lists the sections of the run report.
Each section has an owner team, a status and a lead confirmation.

## How to use this outline

- The owner team writes the text of its section.
- Release edits the text for style and runs `check_style.py` on it.
- TSAI approves the text before it goes into the run report.
- A section can have more than one owner team. The first team named leads the section.

**Status** is one of these:

- **empty:** nobody has written the text yet.
- **in progress:** the owner team is writing the text.
- **approved:** TSAI approved the text.

**Lead OK** tracks whether the lead of each owner team confirmed the section and its scope.
Record confirmation by team name. Use `Data A lead OK` after confirmation or `Data A pending` before confirmation.
For a shared section, record each team's status.
This confirms the outline only. TSAI still approves the final text.

**First draft due** is a date that Release proposes and TSAI confirms. Sections on work that is done before the main
run have a fixed date, one week after the class of 5 Dec 2026. Sections that need the main run are due 7 days after
it ends.

## Sections

| Section | Owner team | Status | Lead OK | First draft due (proposed) |
|---|---|---|---|---|
| Abstract | Release | empty | Release OK @pyru | 7 days after the main run |
| Introduction | Release, Data B, Evaluation | empty | Release OK @pyru; Data B OK @shankarpandala; Evaluation OK @rahulni | 7 days after the main run |
| Background and Related Work | Release, Data A, Tokenizer, KE2, Architecture, Post-training | in progress | Release OK @pyru; Data A OK @patilvijay23; Tokenizer OK @rjvim; KE2 pending; Architecture OK @shivman; Post-training pending | 12 Dec 2026 |
| [Training Data: General Text and Code](training_data_general_text_and_code.md) | Data A, Evaluation | in progress | Data A lead OK. Evaluation lead OK. | 12 Dec 2026 |
| Training Data: Indian-language and Code-adjacent Text | Data B, Evaluation | empty | Data B pending; Evaluation OK @rahulni | 12 Dec 2026 |
| Tokenizer | Tokenizer | empty | OK @rjvim | 12 Dec 2026 |
| KE2 | KE2 | empty | pending | 12 Dec 2026 |
| Model Design | Architecture | in progress | OK @shivman | 12 Dec 2026 |
| Growth | Architecture | in progress | OK @shivman | 12 Dec 2026 |
| Training Speed and Correctness | Performance, KE2 | empty | Performance OK @raj-harit-v2; KE2 pending | 12 Dec 2026 |
| Training Infrastructure | Infrastructure | empty | pending | 12 Dec 2026 |
| Monitoring the Training Run | Monitoring | empty | OK @sandeepkunkunuru | 12 Dec 2026 |
| Evaluation | Evaluation | empty | OK @rahulni | 12 Dec 2026 |
| [The Training Run](the_training_run.md) | Infrastructure, Data A, Architecture, Monitoring | in progress | Infrastructure pending. Data A lead OK. Architecture lead OK. Monitoring lead OK. | 7 days after the main run |
| What Went Wrong and How We Fixed It | Monitoring, Infrastructure | empty | Monitoring OK @sandeepkunkunuru; Infrastructure pending | 7 days after the main run |
| Post-training | Post-training | empty | pending | 7 days after the main run |
| Quantization and Serving | Quantization | empty | OK @SreekanthZipsy | 7 days after the main run |
| Results | Evaluation, Quantization | empty | Evaluation OK @rahulni; Quantization OK @SreekanthZipsy | 7 days after the main run |
| Limitations | Evaluation, Release | empty | Evaluation OK @rahulni; Release OK @pyru | 7 days after the main run |
| Reproducibility | Release, Architecture, Infrastructure | empty | Release OK @pyru; Architecture OK @shivman; Infrastructure pending | 7 days after the main run |
| Licence and Attribution | Post-training, Data A, Data B | empty | Post-training pending; Data A OK @patilvijay23; Data B OK @shankarpandala | 12 Dec 2026 |
| Conclusion | Release | empty | Release OK @pyru | 7 days after the main run |
| Contributors and Acknowledgments | Release | in progress | Release OK @pyru | 12 Dec 2026 |
| Resources and Citation | Release | empty | Release OK @pyru | 7 days after the main run |

## Claim table

Each claim in the run report has a row here, with the file that proves it. A claim with no evidence file stays out
of the report. The owner team of the section adds its claims. Release checks each evidence file.

| Claim | Section | Evidence | Status |
|---|---|---|---|
| The lab froze the tokenizer p1536 for training. | Tokenizer | `updates/gate3.md`, [#504](https://github.com/theschoolofai/era-v5-lab/pull/504) | Approved at Gate 3 |
| Indian-language text in its own script is 8% of every training batch. | Training Data: Indian-language and Code-adjacent Text | `updates/gate3.md`, [#400](https://github.com/theschoolofai/era-v5-lab/pull/400), [#522](https://github.com/theschoolofai/era-v5-lab/pull/522) | Approved at Gate 3 |
| [text: waiting for TSAI, a claim on the model design] | Model Design | `updates/gate2.md`, `updates/gate3.md`, [#447](https://github.com/theschoolofai/era-v5-lab/pull/447) | Approved at Gate 3 |
| [text: waiting for TSAI, an experiment on the model design] | Model Design | [#659](https://github.com/theschoolofai/era-v5-lab/pull/659), [#668](https://github.com/theschoolofai/era-v5-lab/pull/668), `teams/05-architecture/experiments/rotation_rahulni.md` | The decision is approved at Gate 3. Architecture's words ([comment on #921](https://github.com/theschoolofai/era-v5-lab/pull/921#issuecomment-7243715823)) wait until TSAI publishes the model design |
| [text: waiting for TSAI, a claim on the model design] | KE2 | `teams/04-ke2/gate3.md`, [#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#702](https://github.com/theschoolofai/era-v5-lab/pull/702) | Approved at Gate 3 |
| The first dry run finished, and a restore from its checkpoint matched bit for bit. | Training Infrastructure | `updates/gate3.md`, [#620](https://github.com/theschoolofai/era-v5-lab/pull/620), [#573](https://github.com/theschoolofai/era-v5-lab/pull/573), [#633](https://github.com/theschoolofai/era-v5-lab/pull/633) | Approved at Gate 3 |
| The model card calls for benchmark checks before training reads the data. | Evaluation | `model_card/model_card_v0.md`, [#784](https://github.com/theschoolofai/era-v5-lab/pull/784), [streamed data card](../../01-data-a/data_card_v1.md) | Approved policy. Main-run check coverage awaits Evaluation and TSAI. |
| The one English web shard of the second dry run was not checked against the benchmark questions. The check in #641 covered the 41 shards of sample v0, not this shard. | Evaluation | [#641](https://github.com/theschoolofai/era-v5-lab/pull/641); [comment on #921](https://github.com/theschoolofai/era-v5-lab/pull/921#issuecomment-7243631618) | From the Evaluation lead. It changes only if TSAI shows a check |
| The second dry run finished all its planned steps. | The Training Run | `updates/gate4.md` ([#705](https://github.com/theschoolofai/era-v5-lab/pull/705)), [#869](https://github.com/theschoolofai/era-v5-lab/pull/869) | Approved: TSAI merged the Gate 4 update on 28 Nov 2026 |
| Architecture tested inherited computation, layer maps and role-aware strict conversion. | Growth | [Study](../../05-architecture/lab5/growth/GROWTH_STUDY.md), [delivery record](../../05-architecture/lab5/growth/DT3_DELIVERY.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897), [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137) | Draft text; report approval pending |
| The small growth tests found mixed depth preferences and no consistent benefit from informed shared-channel selection alone. | Growth | [Results](../../05-architecture/lab5/growth/RESULTS.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Draft text; report approval pending |
| Temporary family protection prevented sibling co-selection during its window, but did not establish lasting load balance. | Growth | [Results](../../05-architecture/lab5/growth/RESULTS.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Draft text; report approval pending |
| The warm-up comparison used a cold optimizer reset and found conflicting rankings across seeds. | Growth | [Warm-up results](../../05-architecture/lab5/growth/RUN3_LR_RESULTS.md), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Draft text; report approval pending |
| The loss checker and controlled recovery reruns supplied accepted evidence, with the growth row kept PARTIAL. | Growth | [Recovery record](../../05-architecture/lab5/readiness_r2/README.md), [evidence](../../05-architecture/lab5/readiness_r2/cpu_report.json), [#1299](https://github.com/theschoolofai/era-v5-lab/pull/1299) | Evidence accepted; report text pending |
| Both small carried-expansion arms passed signed-increase and recovery gates; the recovery numbers are indicative. | Growth | [Carry record](../../05-architecture/lab5/readiness_r2/EXPERT_96_384.md), [evidence](../../05-architecture/lab5/readiness_r2/expert_96_384_cpu.json), [#1396](https://github.com/theschoolofai/era-v5-lab/pull/1396) | Evidence accepted as PARTIAL; report text pending |
| Identical copies changed the routed mixture; the grown loss matched a frozen parent restricted to its highest-scoring expert. | Growth | [Carry evidence](../../05-architecture/lab5/readiness_r2/expert_96_384_cpu.json), [#1396](https://github.com/theschoolofai/era-v5-lab/pull/1396) | Evidence accepted as PARTIAL; report text pending |
| Separate small tests of a fixed-size router did not test a growth transition or establish a remedy for the frozen growth lineage. | Growth | [Router comparison](../../05-architecture/lab5/router_adamw/README.md), [growth boundary](../../05-architecture/lab5/growth/DT3_DELIVERY.md), [#1093](https://github.com/theschoolofai/era-v5-lab/pull/1093) | Draft text; report approval pending |
| Sequence-length comparisons measured their own configuration, not combined growth and context extension. | Growth | [Sequence study](../../05-architecture/lab5/sequence_length/README.md), [#891](https://github.com/theschoolofai/era-v5-lab/pull/891) | Draft text; report approval pending |
| A position-free toy retained retrieval beyond lengths where the rotary baseline degraded; neither result establishes language-model context extension. | Growth | [Study record](../../05-architecture/lab5/long_context/README.md), [position-free results](../../05-architecture/lab5/long_context/results/needle_toy_posfree_seed1234.json), [rotary results](../../05-architecture/lab5/long_context/results/needle_toy_rope_seed1234.json), [#1003](https://github.com/theschoolofai/era-v5-lab/pull/1003) | Toy mechanism evidence; report text pending |
| The tested DroPE switch and config reader do not establish a completed recalibration run. | Growth | [Config reader](../../05-architecture/lab5/long_context/recalibration.py), [tests](../../05-architecture/tests/test_lab5_recalibration.py), [#1438](https://github.com/theschoolofai/era-v5-lab/pull/1438) | Code and tests; report text pending |
| The separate context-extension check used fixed pretrained weights and identical scored targets; it did not demonstrate a benefit from the extra prefix. | Growth | [Experiment record](../../05-architecture/docs/long_context_plan.md), [measurements](../../05-architecture/results/context_extension/approved_document_results.csv), [#825](https://github.com/theschoolofai/era-v5-lab/pull/825) | Inference-only evidence; report text pending |
| Native checkpoint interruption checks matched resumed and uninterrupted runs in their tested configurations. | Growth | [Qualification record](../../05-architecture/lab5/growth/RECOVERY_EVIDENCE.md), [receipts](../../05-architecture/lab5/growth/evidence/current-runtime-gpu/verification.json), [#897](https://github.com/theschoolofai/era-v5-lab/pull/897) | Bounded qualification; report text pending |
| Data A inventoried candidate sources and tested conversion on bounded samples. | Training Data: General Text and Code | [B1 inventory](../../01-data-a/supply/README.md), [B2 evidence](../../01-data-a/onboarding/results/README.md), [#959](https://github.com/theschoolofai/era-v5-lab/pull/959), [#974](https://github.com/theschoolofai/era-v5-lab/pull/974) | Inventory and pilot evidence. Report approval pending. |
| The shard writer takes the vocabulary size, EOS id and tokenizer sha256 as arguments, and refuses a tokenizer file or dictionary that does not match. | Training Data: General Text and Code | [Writer](../../01-data-a/shards/shard_writer.py), [shard format](../../01-data-a/shards/shard_format_v1.md), [#1300](https://github.com/theschoolofai/era-v5-lab/pull/1300), [#1314](https://github.com/theschoolofai/era-v5-lab/pull/1314) | Implementation evidence. The values of the main run wait for TSAI. |
| A shard holds whole documents, each ending with one EOS id, with an index of document starts. The writer never splits a document across shards. | Training Data: General Text and Code | [Shard format](../../01-data-a/shards/shard_format_v1.md), [writer](../../01-data-a/shards/shard_writer.py), [tests](../../01-data-a/shards/tests/test_shard_writer.py) | Implementation evidence. |
| The manifest records the hashes of the shard files, the raw input and the cleaning record. The metadata holds ids and counts and no text. | Training Data: General Text and Code | [Shard format](../../01-data-a/shards/shard_format_v1.md), [verifier](../../01-data-a/shards/verify_shards.py), [provenance](../../01-data-a/shards/provenance.py) | Implementation evidence. |
| The writer leaves out a document for a key pattern, an empty text, a special id, a failed round trip or an oversize text. It counts each document and lists its id. | Training Data: General Text and Code | [Writer](../../01-data-a/shards/shard_writer.py), [shard format](../../01-data-a/shards/shard_format_v1.md), [tests](../../01-data-a/shards/tests/test_shard_writer.py) | Implementation evidence. The counts on the executed run wait for TSAI. |
| Every shard header and part record holds the tokenizer sha256, and Data A's verifier checks both against the manifest. | Training Data: General Text and Code | [Shard format](../../01-data-a/shards/shard_format_v1.md), [verifier](../../01-data-a/shards/verify_shards.py), [R5 job log](../../01-data-a/jobs/logs/2026-12-04-r5-tokenizer-sha/README.md), [#1349](https://github.com/theschoolofai/era-v5-lab/pull/1349), [#1364](https://github.com/theschoolofai/era-v5-lab/pull/1364) | Implementation evidence, approved in the review of #1349. |
| The shard stage is configured for dictionary mode, with a pinned byte table and an encoder round-trip check. | Training Data: General Text and Code | [Streamed stage file](../../02-data-b/pipeline/stages_top1m_v14.json), [streamed data card](../../01-data-a/data_card_v1.md), [#1540](https://github.com/theschoolofai/era-v5-lab/pull/1540) | Configuration evidence. The executed hashes wait for TSAI. |
| Each worker verifies its shards before the upload. The full comparison with the cleaned part runs on one part per pack. | Training Data: General Text and Code | [Runbook](../../01-data-a/pipeline/RUNBOOK_streamed_run.md), [verifier](../../01-data-a/shards/verify_shards.py), [#1546](https://github.com/theschoolofai/era-v5-lab/pull/1546) | Decision of 7 Dec 2026 on #1546. The executed result is pending. |
| Data A implemented exact matching, MinHash and locality-sensitive hashing for overlap and deduplication. | Background and Related Work | [Design](../../01-data-a/dedup/dedup_design_v1.md), [implementation](../../01-data-a/dedup/minhash_overlap.py) | Implementation evidence. Report approval pending. |
| The recorded stream configuration skips overlap, cross-language matching, deduplication, removal and benchmark fingerprint filtering. | Training Data: General Text and Code | [Streamed data card](../../01-data-a/data_card_v1.md), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582), [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1690](https://github.com/theschoolofai/era-v5-lab/pull/1690) | Configuration evidence. Executed manifests and finish receipt pending. |
| Stream admission records bind admitted parts to the sealed queue. | Training Data: General Text and Code | [Stream admission guide](../../02-data-b/pipeline/stream_v1.md), [streamed data card](../../01-data-a/data_card_v1.md) | Implementation evidence. Final source list pending. |
| Data A decided near-duplicate pairs by exact Jaccard similarity under rules for prose, code and mathematics. MinHash and LSH only chose candidates. | Background and Related Work | [Design](../../01-data-a/dedup/dedup_design_v1.md), [MinHash stage](../../01-data-a/dedup/README_minhash_overlap.md), [#744](https://github.com/theschoolofai/era-v5-lab/pull/744) | Implementation evidence. The count of agreeing pairs waits for TSAI. |
| Data A built a global job that reads signature files and writes one drop list. A sharded version removes near copies within a lane and exact copies across lanes. | Background and Related Work | [Global job](../../01-data-a/dedup/README_global_dedup.md), [scale plan](../../01-data-a/dedup/r2_scale_plan.md), [#1298](https://github.com/theschoolofai/era-v5-lab/pull/1298), [#1339](https://github.com/theschoolofai/era-v5-lab/pull/1339), [#1456](https://github.com/theschoolofai/era-v5-lab/pull/1456), [#1487](https://github.com/theschoolofai/era-v5-lab/pull/1487) ([full-sample test](../../01-data-a/jobs/logs/2026-12-05-r2b-full-sample/README.md)) | Tested on sample parts, the full sample and rehearsal stores. Sizes at full scale are estimates. |
| Data A built cross-language matching with a sentence encoder. The November batch corpus removed Hindi and English matches only. Other language pairs were reported, not removed. | Background and Related Work | [H3 design](../../01-data-a/dedup/h3_design_v1.md), [batch comparison summary](../../01-data-a/jobs/results/2026-11-19-first-training/h3_summary.json), [#860](https://github.com/theschoolofai/era-v5-lab/pull/860) | Implementation evidence. |
| The stream records each part's state, writes the done marker last and, for a finished part, deletes raw files only after read-back. A store guard checks the worker class and the upload names. | Background and Related Work | [Stream guide](../../02-data-b/pipeline/stream_v1.md), [#1297](https://github.com/theschoolofai/era-v5-lab/pull/1297), [#1399](https://github.com/theschoolofai/era-v5-lab/pull/1399), [#1430](https://github.com/theschoolofai/era-v5-lab/pull/1430) | Implementation evidence. Data B built the orchestrator. |
| Each part has a manifest and a done marker that record pins, counts and a fingerprint. A run refuses a part with another pin. | Background and Related Work | [Streaming provenance](../../01-data-a/jobs/logs/2026-12-04-r7-streaming-provenance/README.md), [stream guide](../../02-data-b/pipeline/stream_v1.md), [#1373](https://github.com/theschoolofai/era-v5-lab/pull/1373), [#1410](https://github.com/theschoolofai/era-v5-lab/pull/1410), [#1540](https://github.com/theschoolofai/era-v5-lab/pull/1540), [#1604](https://github.com/theschoolofai/era-v5-lab/pull/1604) (attempt keys, fingerprint and one conditional completion), [#1648](https://github.com/theschoolofai/era-v5-lab/pull/1648) (code identity) | Implementation evidence. |
| The checks after the stream are a store check, a sample check, an object-storage read-back and a receipt. Only an `s3_verified` receipt counts as a handover. | Background and Related Work; Training Data: General Text and Code | [Runbook](../../01-data-a/pipeline/RUNBOOK_streamed_run.md), [finish script](../../01-data-a/pipeline/finish_data_a.py), [#1546](https://github.com/theschoolofai/era-v5-lab/pull/1546), [#1572](https://github.com/theschoolofai/era-v5-lab/pull/1572), [#1588](https://github.com/theschoolofai/era-v5-lab/pull/1588) | Code and tests. The outcome on the executed run is pending. |
| With MinHash off, the cleaner writes no signature files, the loader gets no drop list and provenance records `minhash_disabled`. | Training Data: General Text and Code | [Streamed data card](../../01-data-a/data_card_v1.md), [provenance](../../01-data-a/shards/provenance.py), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582) | Configuration evidence. Executed manifests and finish receipt pending. |
| Exact copies, near copies and translations can remain in the corpus, including on both sides of the train and validation split. | Training Data: General Text and Code | [Streamed data card](../../01-data-a/data_card_v1.md), [global job note](../../01-data-a/dedup/README_global_dedup.md), [#1415](https://github.com/theschoolofai/era-v5-lab/pull/1415) | Follows from the configuration. Executed manifests pending. |
| The per-source caps allow repeat reads of a source. Repeat reads are not copies found by matching. | Training Data: General Text and Code | [Caps](../../02-data-b/supply/caps_1t_v1.md), [#1406](https://github.com/theschoolofai/era-v5-lab/pull/1406) | TSAI set the lane shares. Report approval pending. |
| The streamed configuration runs no benchmark check, so this step leaves benchmark hits unmeasured. Evaluation's own checks have their own rows. | Training Data: General Text and Code | [Streamed data card](../../01-data-a/data_card_v1.md), [provenance](../../01-data-a/shards/provenance.py), [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392) | Configuration evidence from the decision of 4 Dec 2026. Executed manifests pending. |
| Data A's B4 check compares train and validation shards for exact copies. It found no leak on a small test corpus and found a planted leak. | Training Data: General Text and Code | [Design](../../01-data-a/shards/leak_check_design.md), [B4 log](../../01-data-a/jobs/logs/2026-11-29-b4-leak-check/README.md) | Test evidence on a small corpus. A run on the executed shards is pending. |
| The converter for Hugging Face Hub files reads and writes in batches of rows. Each streamed part has its own block of shard numbers. | Training Data: General Text and Code | [Converter](../../02-data-b/pipeline/hub_to_part_v1.py), [#1490](https://github.com/theschoolofai/era-v5-lab/pull/1490), [#1422](https://github.com/theschoolofai/era-v5-lab/pull/1422) | Implementation evidence. The memory figures wait for TSAI. |
| A committed part is what its done marker lists, and the loader reads only those objects. | Training Data: General Text and Code | [Stream guide](../../02-data-b/pipeline/stream_v1.md), [store layout](../../01-data-a/pipeline/store_layout.py), [#1604](https://github.com/theschoolofai/era-v5-lab/pull/1604) (attempt keys and one conditional completion) | Implementation evidence. |
| The full check of every shard against its cleaned part is skipped. The sample check covers one part per pack. | Training Data: General Text and Code | [Runbook](../../01-data-a/pipeline/RUNBOOK_streamed_run.md), [#1546](https://github.com/theschoolofai/era-v5-lab/pull/1546) | Decision of 7 Dec 2026 on #1546. Executed result pending. |
| Source attribution uses the selected source and its applicable upstream terms. | Licence and Attribution | [Streamed data card](../../01-data-a/data_card_v1.md), [licence table](../../10-post-training/licences/licence_table.md), [#1699](https://github.com/theschoolofai/era-v5-lab/pull/1699) | Policy input. Final attribution and TSAI approval pending. |

## A second, shorter paper

Capstone Lab 5 asks for a second, shorter paper on any new result that a team found. TSAI keeps the list of these
results, because unpublished work stays internal (`public_internal.md`). Release writes the outline of the short
paper, with an owner and a date for each section, once TSAI names the result.

## Changes to this outline

- 28 Nov 2026: Capstone Lab 5 asks for a section per team, an owner and a date for each section, and a claim table.
  Training Data is now two sections, one for Data A and one for Data B. Growth and Evaluation are new sections, for
  Architecture and Evaluation. Their leads confirm the new scopes. Each section has a proposed date for its first draft.
- 29 Nov 2026: the claims on the model design wait until TSAI publishes it. A rule for every section now says so
  ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)).
- 8 Dec 2026 and 9 Dec 2026: Data A added claim rows for the source inventory, deduplication, streaming, provenance, verification and contamination checks. It also reworded the Evaluation claim on benchmark checks.

## Rules for every section

- Write only about work that is done. Do not promise dates, sizes or results.
- Write `[number: waiting for TSAI]` in place of any number that TSAI has not approved.
- State no model design detail before TSAI publishes it. Write `[text: waiting for TSAI]` in its place ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)).
- Name teams only. Do not name any person. Contributors and Acknowledgments lists the teams.
- Follow `teams/11-release/style/style_guide.md`.
