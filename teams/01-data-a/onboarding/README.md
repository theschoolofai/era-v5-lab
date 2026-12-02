# G1 B2 — new source onboarding (WIP)

**Owner:** Vijay Patil (`patilvijay23`). Lab 5, build task 2. This is a draft, not a completed B2 or a production job request.

TSAI asks for each source outside the 38 sample packs: cleaning rules, a complete pack-table row (language, script, domain, lane, licence and licence source), and conversion to Parquet parts containing `doc_id`, `pack_id`, `text`. The downstream pack-table refusal, shard verification and provenance checks remain part of the handoff.

The [pinned review importer](results/review-import-v1/README.md) preserves each
reviewer's vote and notes through regeneration without assigning final approval.
The [isolated integration proposal](results/integration-proposal-v1/README.md)
tests 26 packs with applicable unanimous proceed votes using actual IDs. Its
selected synthetic/cached parts pass the real job, while the whole-inventory
gate stays failed for withheld packs. Production pins and source admission are
unchanged; reviewer reconciliation, gold/harm and owner adoption remain pending.

The [Sourav review fixes](results/sourav-review-fixes-v1/README.md) record the
current implementation and remaining cleaner-owner decisions. New candidate
table exports contain `candidate_packs`, not the production loader's `packs`
key. New raw outputs create their own ignore boundary; per-document attribution
is retained in a local, manifest-hashed sidecar keyed by document ID. Accepted
registry entries now require a recorded generator/licence review.

The reviewed decisions-v2 CSV/JSON remain at their original review baseline.
Fresh decision generation additionally flags translated QA as unresolved
(162 complete / five incomplete metadata rows), distinguishes missing intake
revisions from conflicting pins, and records current licence reconciliation
requirements. The 15 code-parser proposals transfer **F1 only**, not the full
code cleaning family or its secret rules. Reviewer votes, gold/harm, secret-rule
choices, actual-ID F1 routing and blank-policy adoption remain separate gates.

## Workflow: new source to training admission

**Candidate → eligibility review → pinned acquisition/conversion → cleaning pilots
→ cleaning approval → production dispatch verification → full-scale processing
→ corpus filtering and verified shards → training admission.**

Use this workflow for new work. The historical pilot sections below retain their
original revisions, commands and counts; they do not supersede current ownership,
sampling or acceptance requirements.

| Step | Work and tools | Evidence required to advance |
|---|---|---|
| 1. Classify and assign | Add the source to the inventory; decide pretraining versus SFT/RL, owner, overlap, access, licence/attribution and generator/model terms. Use the [ownership queue](results/inventory-v3/ownership_queue.csv). | Explicit stage/owner decision and recorded source terms. Data A tracks 49 non-Indic rows: 42 eligible candidates and seven held for post-training. Data B task 4 owns 32 Indic rows. The ranked B2 queue contains 21 sources, including five new to the original B2 pin. |
| 2. Pin and prepare | Inspect immutable revisions, training assets, schema and text mapping. Route languages without guessing; record all six pack metadata fields. Use `discover_sources.py`, `source_catalog.py` and `batch_onboarding.py prepare`; use `authorized_sources.py` only with existing authorized access. | Candidate catalog, metadata/blocker tables, provenance and bounded acquisition plan. Keep unresolved sources visible. Preparation does not accept access terms or approve a source. |
| 3. Acquire and convert bounded samples | Run `batch_onboarding.py run`; prefer `stratified_sampling.py` for supported multi-asset Parquet packs. Inspect row-group costs first. Preserve original ordinals, upstream identity, attribution and available `url`/`source` metadata. | Verified Parquet parts/manifests, provisional IDs, sample/provenance hashes, seed/selections and actual transfer counts. `train/` identifies the upstream split, not permission to train. |
| 4. Diagnose and pilot cleaning | Choose explicit reference rules in `source_profiles.py`; use `--privacy-v2` for preservation transfers. Test source-specific defects, privacy controls, NFC/code/joiner preservation, first-pass output and diagnostic idempotence. Reuse verified caches where possible. | Broader cleaning evidence, per-rule actions, preservation alerts, replay results and an explicit account of missing coverage. The 118 email-only transfers do not establish phone/address coverage. |
| 5. Review and approve cleaning | Review the [per-pack decisions](results/cleaning-decisions-v2/README.md). Obtain independent two-reader clean gold and evaluate rule/profile harm. Coordinate rule changes with the cleaner-generation owner and record review decisions. | Reviewed rule list, coverage limits, gold/harm result, reviewer and candidate cleaner hash; adoption remains conditional on dispatch verification. Synthetic controls and low fix/drop rates do not replace human gold. |
| 6. Verify production dispatch | Integrate reviewed per-rule scopes and dispatch through the cleaner sheet/build workflow. Run `production_dispatch_bundle.py` against the explicitly pinned integration candidate using actual candidate IDs. | Agreement with the reviewed profiles, required rule coverage, no candidate `unsupported_passthrough`, preserved metadata/text hashes and unchanged existing-pack controls. Resolve metadata gaps before claiming coverage; record adoption approval and the adopted pin only after these checks pass. |
| 7. Accept and process at agreed scale | After source acceptance, add reviewed entries to `sources.json` and coordinate production pack/licence/dedup metadata. Freeze input manifests, cleaner, identities and split policy. Prepare a sized job request for substantial full-source work. | Accepted-source records plus adopted cleaning evidence and an agreed execution bundle. Source acceptance alone does not authorize training; full-scale cleaned outputs still need verification and downstream gates. |
| 8. Filter and build the corpus | Run approved overlap/exact/near-copy dedup, H3 exclusions, adopted F2 and survivor/ledger accounting, then tokenize, write shards, verify/reconcile and run train–validation leak checks. | Every removal/output accounted for; pinned configs, manifests and hashes; passing shard/leak checks. F2 adoption remains pending: #909/#1017 and formal validation #1136 are merged, but Data A still pins v2. Merging the set/validation does not adopt it. |
| 9. Admit to training | Obtain downstream acceptance; register the verified shards with approved loader weights/repeat limits and freeze the training configuration. | Explicit training admission tied to the accepted sources, adopted cleaner, verified corpus and loader config. |

**Current gate:** zero sources are accepted in `sources.json`; all 167 candidate
IDs report unsupported dispatch under the pinned production cleaner. Candidate
profiles and bounded pilots are implemented, but cleaning approval and production
integration remain open. The dispatch bundle's baseline fixture check passes
because it reproduces that gap; its dispatch gate fails and training admission
stays blocked. No command here automatically promotes a pilot into training.

For a starting point, see the [small local pilot commands](results/broader-local-v1/README.md),
[decision-table handoff](results/cleaning-decisions-v2/README.md) and
[production dispatch commands](results/production-dispatch-v2/README.md).
Catalog preparation, bounded pilots, cached replay and dispatch probes run
locally. Gold requires independent readers and adoption requires review;
substantial full-source processing and training need sized execution requests.

## Review follow-up: ranked intake, privacy and sampling

The [per-pack cleaning decision table](results/cleaning-decisions-v2/README.md)
records proposals and approval/admission gaps for all 167 historical candidate
IDs, now joined to the latest source eligibility and B2 ranks. The 14 source/domain
rows outside the original 35 remain separate; seven are held for post-training.
No new pack IDs, accepted sources or executed pilots are inferred from this intake. The
[production dispatch bundle](results/production-dispatch-v2/README.md) exercises
the real clean job with actual candidate IDs, all 38 existing-pack regression
controls and the cached broader pilots. It reproduces the current unsupported
dispatch gap and can verify a future explicitly pinned candidate cleaner;
fixture success does not grant training admission.

**Review assignments:** Tejaskumar (`TEJASKUMAR-REDDY-J`) and Aneesha
(`aneeshads`) review the per-pack decision CSV: proposed rules, reference
coverage, missing coverage and per-pack dispositions. Sourav (`sourav-dhar`)
reviews the full PR, including implementation, preservation/privacy tests,
sampling/replay and dispatch evidence. The CSV records these assignments with
`REQUESTED`/`PENDING` status and blank review notes. No review completion or
adoption approval is inferred from assigning reviewers.

The [81-row ownership queue](results/inventory-v3/ownership_queue.csv) pins #959
at `7c1428475a29831ab3e275f8a624579d316e00ea`: **49 non-Indic rows belong to
Data A tracking; 32 Indic rows belong to Data B task 4 (#1037)**. The increase
from 79 rows splits one held OpenThoughts3 source into three held domains.

Use the [ranked execution queue](results/inventory-v3/ranked_execution_queue.csv)
for priority and the [eligible v2-source handoff](results/inventory-v3/eligible_source_v2_candidates.csv)
for the **42 eligible non-Indic candidates**. The [seven held rows](results/inventory-v3/held_post_training.csv)
are excluded from pretraining execution: OpenCodeInstruct, OpenThoughts3's three
domains, OpenMathReasoning and the two Nemotron tool-call sets. Explicit stage
labels and known held repositories are checked before batch acquisition,
stratified sampling and lower-level conversion, including stale catalog paths.
Eligibility does not grant source/cleaner acceptance or access authorization.

The ranked list has 21 sources: 17 numbered priorities and four after-access
rows. **Five rows from four datasets** are new to the original B2 pin:
OpenCodeReasoning-2, Nemotron-SFT-Math-v4, xLAM-60k and Nemotron-Pretraining-SFT-v1
code/math. See the [new-source preparation queue](results/inventory-v3/new_source_preparation.csv).
OpenCodeReasoning-2 is the first new ranked preparation target; no source
acquisition or schema/mapping completion is claimed by this intake update.
The conversion catalog still covers the original 35 rows; the new queues do not
silently add executable adapters. Existing historical pilots should be reused.

The separate 83-row North-East inventory is routed to Data B/Team 10, not added
to Data A execution or the current Indic supply totals. It carries 57 eligible
labels, 25 SFT-only labels and one reference-only row; those languages remain
outside the current #1094 allocation and G3 rates. Previous inventory/decision
snapshots remain under `results/inventory-v2/` and `results/cleaning-decisions-v1/`.

The latest NVIDIA update supplies card metadata for **six rows from three gated
datasets**. [Gated-card metadata](results/inventory-v3/gated_card_metadata.csv)
retains provider-tokenizer figures, updated licence/generator/format claims and
the downstream Qwen/DeepSeek terms clause. Data files remain gated (403); p1536
counts and ranked token estimates remain blank for these rows. Card figures do
not enter measured supply or ranking amounts. The formats are card/Hub-tag
claims, not schemas inspected by B2. Team 10 says these datasets are not yet in
its licence table; applicability of downstream model terms remains a TSAI
decision. Inventory eligibility and recorded licence claims do not close that
decision or authorize acquisition/training.

F2 status is **adoption pending**, not waiting for #909/#1017 to merge: both and
Aneesha's formal harm validation #1136 are merged. Data A's active F2 rules still
pin v2. The frozen v3 is `db85c9a0…`; adopting any new set/gate needs a separate
explicit decision and matching consumer pins. No F2 execution/pin changes are
made here. #1094's per-language gaps are **196.3B at four reads / 297.5B at three**.

`preserve-f1-v2` adds the pinned shared `f1_rule.py` through explicit reference
adapters. It leaves historical `preserve-v1` unchanged:

| Candidate content | Reference | Candidate coverage |
|---|---|---|
| C++, Go, Java, JavaScript/TypeScript, Python, Rust | Matching `code-*` pack and parser label | Reference privacy inside comments/strings |
| Science prose | `sci-finepdfs`, prose dispatch | Reference prose privacy |
| Other code/formal/IR/markup languages and mixed/code-adjacent content | `cadj-commits`, email-only dispatch | Proposed transfer; no phone/address masking or document drops |

The last row is explicit missing reference coverage, including issues and
notebooks; it does not assert a parser or full privacy coverage for those sources.
Every transfer still needs review and gold/harm approval. Candidate pack IDs and
language labels remain unchanged in the output. No production scope or pin changes.

[Cached replay evidence](results/privacy-v2-final/summary.json) covers all **138
executed preservation pilots / 7,680 inputs**: **7,568 kept, 109 fixed, three blank
records dropped**, zero retained preservation alerts and zero diagnostic
second-pass changes. Fifteen packs use reference code parsers, five use science
prose, and 118 use the proposed email-only transfer. The replay checks committed
converted-manifest hashes and physical part schemas/hashes/IDs, emits first-pass
cleaned Parquet locally and records count/hash evidence only. It performs **zero
remote reads** and leaves the original evidence intact. Gold harm remains
`NOT_TESTABLE`. These are replayed baseline inputs, not additional source coverage.

```bash
B2=teams/01-data-a/onboarding
# Map evidence paths to your existing local caches; no network path exists here.
python "$B2/privacy_replay.py" \
  --cache results/batch-43854e40/source_evidence.json=out/b2-batch-v3 \
  --cache results/algebraicstack-901a9273/source_evidence.json=out/b2-algebraicstack-v2 \
  --cache results/opc-078e4bc1/source_evidence.json=out/b2-opc-v1 \
  --cache "results/bigcode-authorized-9fc30b57/source_evidence.json=$BIGCODE_CACHE" \
  --out out/b2-privacy-next --evidence out/b2-privacy-next-evidence
# Ordinary batch execution can opt into the new profile with --privacy-v2.
python "$B2/inventory_handoff.py" --out out/b2-inventory-next \
  --privacy-evidence "$B2/results/privacy-v2-final"
```

`stratified_sampling.py` implements seeded selection across multiple reviewed
training assets, row groups and original row ordinals. Fresh catalog preparation
retains the full candidate `asset_paths` list. Selection picks a random member
from each contiguous file/group stratum and random rows within each chosen group;
this is broader coverage, not uniform source sampling. Each asset is converted
separately with its immutable upstream path and original ordinals in provisional
IDs. Reports record the seed, selected paths/groups/ordinals, compressed group
sizes and actual transfer counts. They remain separate from historical totals.

```bash
# PACK must name an unblocked pack with multiple reviewed Parquet train assets.
python "$B2/stratified_sampling.py" \
  --catalog out/b2-multiasset-prepared/source_catalog.json --pack "$PACK" \
  --seed 974 --assets 3 --groups 3 --rows 4 \
  --asset-mib 16 --total-mib 64 \
  --out out/b2-stratified-next --evidence out/b2-stratified-next-evidence
```

Local multi-file/multi-group fixtures verify deterministic manifests, original
ordinals, held-out refusal and budget refusal without a prefix fallback.
[Broader local pilot evidence](results/broader-local-v1/README.md) now covers
Kaggle content and FineMath: 48 inputs across six files and twelve row groups,
47 retained (three fixed, one dropped), 42.9 MiB of bounded data reads, no retained
preservation alerts or second-pass changes. Cached replays reproduce all converted
and cleaned manifests with zero remote reads; use `--reuse-data` with matching
sampling settings and fresh destinations. The historical consolidated counts
remain unchanged. Current sampling support
requires Parquet and complete single-pack metadata; compressed JSONL and mixed
record-routing templates need separate sampling/routing work. Large Nemotron
groups can exceed the default caps even for a few selected rows; select explicit
budgets only after checking group costs. Gold and transfer acceptance remain open.

The prior six stale tracker hashes have already been corrected through the
dedicated tracker follow-up #1105; its latest checked revision `4a2b5bcc` records
the corrected #1100 checker at zero errors. Keep tracker edits in that workflow.

## Consolidated coverage

Start with [current source coverage](results/current/source_coverage.csv),
[pack coverage](results/current/pack_coverage.csv) and the
[summary](results/current/summary.json). These combine the initial batch,
AlgebraicStack, OPC, authorized BigCode and Nemotron math evidence; older reports remain historical.

| Measure | Combined evidence |
|---|---:|
| Pinned inventory source rows | 35 |
| Effective candidate packs | 167 |
| Complete / incomplete candidate metadata rows | 163 / 4 |
| Executed / blocked pack pilots | 156 / 11 |
| Source rows with at least one executed pilot | 29 |
| Converted input / retained output documents | 8,832 / 8,811 |
| Accepted sources | 0 |

Of the 35 source rows, 28 have all currently listed candidate pack pilots executed,
AlgebraicStack has partial coverage, and six remain blocked. These statuses describe
bounded samples, not full-source conversion or approval. OPC pack counts reflect
the language groups observed in its sampled prefixes, not every language in the
full dataset. Notebook script groups are likewise observed prefix labels. Six
executed packs have retained-text preservation alerts requiring review.
Gold-based harm remains `NOT_TESTABLE` for all 156 pilots. The separate
1,000-document OpenWebMath diagnostic is not added to these counts; its
idempotence findings remain open.

`consolidate_coverage.py` reads committed count/hash evidence only; it does not
download data or rerun cleaning. It replaces earlier AlgebraicStack, OPC, BigCode and Nemotron
source snapshots by stable source identity rather than appending their obsolete
blocked pack rows. [Input hashes and supersession records](results/current/evidence_inputs.json)
make those replacements reviewable. Baseline inventory coverage, source revisions,
declared counts, physical-validation results and replacement subset coverage are
checked; selective `not_run` snapshots are refused as whole-source replacements.

```bash
python teams/01-data-a/onboarding/consolidate_coverage.py --check
# Generate a fresh candidate update for review without overwriting existing evidence:
python teams/01-data-a/onboarding/consolidate_coverage.py --out out/b2-coverage-next
```

The generated files are deterministic and retain links to each source report.
Extend the explicit `RUNS` list only when adding a reviewed source snapshot.
The dedicated Lab 5 evidence tracker is updated through #1018; this B2 branch
keeps its implementation and consolidated reports under `onboarding/`.

## Authorized Nemotron math pilots

[Nemotron math evidence](results/nemotron-math-397a2502/) covers the pinned
`397a2502f2028c659ba411a6c4935b464a7f03aa` release and the two inventory subsets,
`3` and `4plus`. Subset `3` contains score-3 documents; it is not the combined
3plus set. `4plus_MIND` is outside this inventory and is not read.

Use `authorized_sources.py --source-group nemotron-math` to check access only to
this repository, verify its `large_string` text schema, record Phi-4 as the
card-reported cleaning model, and generate proposed metadata with a pinned
`LICENSE.md` reference. The included agreement matches the card-linked agreement;
hashes and immutable references are in `licence_evidence.json`. The card's Phi-4
notice and downstream terms remain review items, not approvals.

The first source row groups are too large for small pilots. This configuration
selects row group 1 in `3/part_000056.parquet` and `4plus/part_000045.parquet`:
about 30 MB and 160 MB compressed. The 4plus choice is the smallest eligible group
in a metadata-only scan of its 46 training assets. These are selected group prefixes,
not source prefixes or representative samples. Original row ordinals start at
262,144 in each asset and participate in provisional IDs, so changing the sample
limit does not change an already sampled document's ID.

The run converted 128 records, retained 127, fixed three and dropped one through
the existing `math-shared-v1` profile. Both physical validations pass with no
preservation alerts or diagnostic second-pass changes. Cached replay reproduces
both converted and cleaned manifests with zero remote reads. Gold harm remains
`NOT_TESTABLE`; source acceptance and rule-transfer approval remain pending.

```bash
python teams/01-data-a/onboarding/authorized_sources.py \
  --source-group nemotron-math --discovery out/b2-discovery \
  --out out/b2-nemotron-math-prepared-new
python teams/01-data-a/onboarding/batch_onboarding.py run \
  --catalog out/b2-nemotron-math-prepared-new/source_catalog.json \
  --out "$B2_DATA/nemotron-math-new" --evidence out/b2-nemotron-math-evidence-new \
  --limit 64 --asset-mib 192 --total-mib 256
```

The default per-asset cap stays 16 MiB; an explicit cap up to 256 MiB is supported
for large Parquet groups. This run reserved 190,340,530 remote bytes within its
192 MiB per-asset / 256 MiB aggregate bounds. PyArrow reads compressed column
chunks, so a 64-record sample can transfer substantially more than 64 records of
compressed data. Raw samples and output parts stay on the external Windows drive.

## Authorized BigCode pilots

[Pinned schema inspection and candidate configurations](results/bigcode-authorized-9fc30b57/)
cover five inventory source rows and 86 source templates: 81 programming-language
packs, commits, issues, two notebook representations, and The Stack GitHub Issues.
The actual pilots execute 88 packs and 5,504 documents, all retained; cleaning
profiles record no fixes or drops. Explicit notebook script labels produce Python (62), Julia (1) and R (1)
groups, with original upstream row ordinals preserved. Those observed groups are
not an exhaustive notebook language inventory. All physical validations pass,
with no preservation alerts or diagnostic second-pass changes in these new pilots.

After completing each dataset's access agreement in the browser, use `hf auth login`
or set `HF_TOKEN` in the runner environment. `authorized_sources.py` checks existing
access to StarCoderData and The Stack GitHub Issues; it never requests access or
accepts terms. The normal all-source preparation remains an offline catalog with
gated sources blocked. This separate preparation verifies the pinned first train
asset for every selected pack before removing its access/schema blocker.

The inspected commits, issues and notebook subsets already provide a string
`content` column. Reuse the text adapter and preserve upstream boundaries, special
tokens, Markdown and indentation; do not rebuild issue events or notebook cells.
The Stack GitHub Issues uses upstream prepared content with masked authors; raw
`events` and `usernames` are excluded from the projected acquisition. Attribution
fields such as repository/path, licence and issue identifiers are retained locally
where present. Notebook scripts route from `lang`, checked against `ext`; mixed,
missing or conflicting labels remain unresolved. Structured notebook content retains
a proposed mixed-code classification; no kernel language is inferred from the
container label. Its per-language routing remains separate work without explicit
kernel evidence.

The candidate licence row for The Stack GitHub Issues records its pinned card's
Stack terms and original repository licence obligations; it is not a claim of one
uniform licence or approval of all underlying material. Classifications, terms,
preservation alerts, gold/harm approval and full-source scale still require review.

Authenticated range requests send credentials only to the HTTPS Hub origin.
Redirects strip authorization when leaving that origin and reject HTTP downgrades.
Tokens and signed URLs are excluded from evidence. Schema inspection is limited
to 8 MiB per asset and 128 MiB in aggregate; YAML's large footer needs 2.7 MiB.
Conversion keeps its separate per-asset and aggregate transfer budgets.
`--schema-cache` can reuse reviewed schema evidence only for matching repository,
immutable revision and asset path; it still checks live repository access. The
original observed schema report is retained with its hash alongside cached preparation.

```bash
# Use fresh paths. B2_DATA should point to the external Windows data directory.
python teams/01-data-a/onboarding/authorized_sources.py \
  --discovery out/b2-discovery --out out/b2-authorized-prepared-new
python teams/01-data-a/onboarding/batch_onboarding.py run \
  --catalog out/b2-authorized-prepared-new/source_catalog.json \
  --out "$B2_DATA/authorized-new" --evidence out/b2-authorized-evidence-new \
  --limit 64 --asset-mib 16 --total-mib 512
```

Batch execution now writes `source_evidence.json` directly alongside per-pack
reports and `summary.json`. Only count/hash/schema evidence belongs in Git; raw
acquisition, converted parts and cleaned parts stay on the external drive.

## Scope and current state

- `sources.json`: accepted-source registry, still empty pending B1/D1 (#959), G2 reconciliation and acceptance. The fixture registry is separate. `candidates.csv` records the fallback candidates in #959 as of the initial inspection; none are approved, and alternate slices/overlapping sources must be classified before registration. Candidate licence labels and upstream evidence URLs are recorded with caveats; they are preliminary, not authorization or a substitute for pinned-revision licence verification.
- `onboarding.py`: registry validation, non-destructive pack-table overlay, read-only cleaner/dedup preflight and bounded conversion of local staged JSONL or Parquet (single input asset per run). No network fetch, automatic licence acceptance, or automatic production registration.
- `examples/`: synthetic test records and a pinned public file-list fixture. No source document or benchmark text is included.
- `tests/`: validation/refusal, deterministic IDs, NFC-only text normalization and joiner preservation, and Parquet roundtrip/failure tests.

### Compatibility with the existing branch

The branch's `shards/pack_table.py` accepts a `{"packs": {...}}` table with four metadata fields plus the optional pair `license` / `license_source`. B2 requires all six for each new row. Existing rows are retained exactly as supplied; the current table includes licence/source fields for all 38 packs. Pin and verify the agreed licence revision when preparing a new job. No new capability lane is invented: the six existing lane names are used. Synthetic code belongs to the code lane unless the team changes that contract. Keep generator model/licence and attribution metadata outside the strict pack-table row; the existing pack table rejects extra fields. Do not change the production table until reviewed.

The pinned cleaner in `pipeline/clean.json` is `spec_v1_1/clean.py` (SHA-256 `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10`). Its explicit `SCOPE` and `_FAMILY` dispatch mean a new pack may pass through unchanged. The reference-pack mapping is a **proposal**, not a cleaner alias or proof of cleaning. `preflight` can statically list literal `SCOPE` memberships from a hash-checked cleaner; this does not establish runtime dispatch, shared F1 coverage or harm-test safety. No cleaner code is modified in this draft. When integrating, enforce NFC only (no global NFKC), preserve ZWJ/ZWNJ and test new/extended rules before adoption. The converter serializes mapped fields, then applies Unicode NFC only. It preserves compatibility characters (including ligatures, full-width forms and superscripts), ZWJ/ZWNJ, whitespace and indentation; it never applies NFKC. Canonical normalization is not full cleaning, and outputs remain `cleaned: false`. The evidence records the normalization form and Unicode database version.

`pipeline/clean_job.py` requires `lang_label` in addition to B2's three fields. Default conversion emits the exact three-field B2 contract. `--pipeline-schema` adds `lang_label` using the registry language value (verify source-specific label conventions before handoff). The manifest uses `pipeline/clean_manifest.py`'s `shards` and `total_docs` shape, with `split/pack/file`, rows, bytes, SHA-256. This is a candidate raw input, not evidence that the full pipeline has run.

`dedup/dedup.json` requires explicit new pack entries in `pack_order` and `licence_usable`; missing licences are not silently usable. Coordinate priority with KS and licence review with NT/SD. TSAI allows NC, ND and unstated licences under the lab policy; still record the actual licence and source, access and usage conditions. This is not independent authorization to distribute data. Use `unstated` with a documented licence-source record where appropriate.

## Run from repository root

```bash
B2=teams/01-data-a/onboarding
python "$B2/onboarding.py" validate
python -m pytest "$B2/tests" -q
```

Use the repository's existing PyArrow environment. If unavailable, install `requirements.txt` in an isolated environment (minimum version, not a production lock); record the exact tested version. The conversion tests skip without PyArrow, which is not a successful conversion test.

### Synthetic smoke (no network)

```bash
B2=teams/01-data-a/onboarding
FIXTURE="$B2/examples/sources.fixture.json"
INPUT="$B2/examples/sample.jsonl"
SHA=$(sha256sum "$INPUT" | cut -d' ' -f1)
python "$B2/onboarding.py" --registry "$FIXTURE" validate
python "$B2/onboarding.py" --registry "$FIXTURE" pack-overlay \
  --include-fixtures --out out/b2-fixture-pack-table.json
python "$B2/onboarding.py" --registry "$FIXTURE" preflight \
  --cleaner teams/01-data-a/spec_v1_1/clean.py \
  --cleaner-sha256 b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10
python "$B2/onboarding.py" --registry "$FIXTURE" convert \
  --pack en-b2-fixture --input "$INPUT" --input-sha256 "$SHA" \
  --format jsonl --split train --limit 3 --part-rows 2 --allow-fixture \
  --out out/b2-fixture
```

Expected **when PyArrow is installed**: three rows, two Parquet parts, three distinct document IDs (including for the identical texts). A second run to a fresh directory should produce matching hashes in the same pinned environment. Verify manifest compatibility with the existing clean-manifest validator:

```bash
python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'teams/01-data-a/pipeline')
import clean_manifest
p = Path('out/b2-fixture/manifest.json')
clean_manifest.validate(p, clean_manifest.sha256(p), {'train': 2})
print('Manifest shape validated (synthetic raw sample only)')
PY
```

This command and the PyArrow smoke are supplied for the branch checkout; not yet executed in the packaging environment. If a cleaner pin changes, use the approved current pin only after reviewing the change. Never insert the fixture pack into production.

## Single-asset conversion mechanics

These instructions describe the lower-level `onboarding.py` converter. Follow
the workflow above for the complete onboarding and training-admission process;
use the catalog/batch path for current broader pilots.

1. Keep candidate entries in a separate candidate registry or generated catalog.
   `examples/sources.fixture.json` illustrates the schema, but its values and
   fixture status must not be reused for a real source. `pilot_sources.json` is
   an example of a separate candidate registry. Keep `sources.json` for accepted
   sources; record generator/model terms outside the six-field metadata object.
2. Stage an authorized local asset and record its checksum, exact upstream path
   and immutable revision independently. The lower-level converter verifies the
   local checksum; recording a revision alone does not authenticate the asset
   against the Hub. Its default identity includes the asset digest, so repackaging
   changes IDs. Routed/stratified candidate paths can instead use upstream path
   and original ordinals; the production canonical-ID contract still needs review.
3. Use `--registry <candidate-registry>` for validation/preflight and explicit
   `--allow-candidate-sample` for conversion of a pinned candidate train Parquet.
   Candidate mode enforces its own sample limits and `pilot_asset` identity;
   ordinary conversion requires accepted status. JSONL acquisition/staging is
   supported by the batch adapters, but the lower-level candidate conversion mode
   accepts Parquet only. No implicit deduplication or heldout allocation occurs.
4. Add `--pipeline-schema` when staging input for the clean job; this adds
   `lang_label`, not cleaning approval. Mapping uses explicit flat string fields
   and separators. Invalid/missing text fails; blank staging is allowed only by
   the explicit single-field candidate option, for subsequent counted removal.
   Bound bytes/RAM as well as row counts for long documents.
5. Review `manifest.json`, `onboarding_evidence.json`, part hashes and physical
   schemas/IDs. Use fresh directories and stable inputs; the converter has no
   resume support. `pack-overlay` includes accepted sources (or explicitly
   requested synthetic fixtures), so it does not register candidate packs.
   Never change candidate status merely to bypass these checks. Conversion
   output alone is not cleaned or training-ready data.

## Initial real-source pilot

`pilot_sources.json` is a **separate candidate registry**, not an accepted-source list. OpenWebMath is proposed because #959 lists it as a MegaMath fallback and the upstream card and one asset can be pinned. `candidates.csv` now records a proposed classification, coordination owner, cleaning reference and remaining acceptance gate for all nine fallback candidates. The classifications are proposals, not verified unique-token supply or approvals. #941 also surveys peS2o and other data kinds; select an exact peS2o release/subset with SD before adding it as a pilot. Keep structured G10 sources in their own workstream.

### Source and metadata

- Hub: `open-web-math/open-web-math`, revision `2467608a559a4cf3e23b69c8d4e99fb94eb44e09`, train split. The [pinned card](https://huggingface.co/datasets/open-web-math/open-web-math/blob/2467608a559a4cf3e23b69c8d4e99fb94eb44e09/README.md) declares `text`, `url`, `date`, `metadata` string fields and ODC-By 1.0 plus Common Crawl terms. The text mapping is `text`; do not infer upstream article licensing or unique supply. This pilot keeps source identity and original row ordinal through the asset checksum and provisional ID, but does not retain all upstream per-document metadata in the B2 parquet.
- Proposed pack `math-openwebmath`: language `en`, script `Latn`, domain/lane `math`, licence and source in the registry. It is not written into the production pack table.
- [Pinned asset and SHA-256](https://huggingface.co/datasets/open-web-math/open-web-math/blob/2467608a559a4cf3e23b69c8d4e99fb94eb44e09/data/train-00000-of-00114-5a023365406cb9c4.parquet): `18d7ef70a6ef61f09c020950626d7e6e61d1300f3f85beddbd3b3c6801071a41`, about 236 MB. Obtain locally only if permitted by the source terms. The first 1,000 rows are a prefix smoke, not a random or representative sample.

### Cleaning review (candidate profiles; approval pending)

Use `math-megamath` as a reference, compare with `math-finemath`. Both are source-specific; `preflight` reports actual scope memberships from the approved hash-pinned cleaner. Shared math rules are candidates for transfer; MegaMath-only rules need separate source-specific justification. Inspect the rule implementations and preserve LaTeX, math compatibility characters, NFC and joiners; explicitly validate F1 and second-pass idempotence. The cleaner is generated from its spec sheet: coordinate any approved scope extension through the sheet/build process with AD, not by hand-editing generated `clean.py` or disguising the new pack as an existing one. Build new-source gold/harm evidence before enabling rules. Exact/near-copy overlap with MegaMath and FineMath, benchmark F2, dedup priority, canonical document IDs and train/heldout policy remain unresolved. Do not promote pilot parts into a training inventory.

### Run the pilot from repo root

```bash
B2=teams/01-data-a/onboarding
REG="$B2/pilot_sources.json"
REV=2467608a559a4cf3e23b69c8d4e99fb94eb44e09
ASSET=data/train-00000-of-00114-5a023365406cb9c4.parquet
SHA=18d7ef70a6ef61f09c020950626d7e6e61d1300f3f85beddbd3b3c6801071a41
mkdir -p out/b2-input
INPUT=out/b2-input/openwebmath.parquet
# Optional, approximately 236 MB; do not download if not authorized.
curl --fail --location --retry 2 \
  "https://huggingface.co/datasets/open-web-math/open-web-math/resolve/$REV/$ASSET" \
  --output "$INPUT"
printf '%s  %s\n' "$SHA" "$INPUT" | sha256sum -c -
python "$B2/onboarding.py" --registry "$REG" validate
python "$B2/onboarding.py" --registry "$REG" preflight \
  --cleaner teams/01-data-a/spec_v1_1/clean.py \
  --cleaner-sha256 b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10
python "$B2/onboarding.py" --registry "$REG" convert \
  --pack math-openwebmath --input "$INPUT" --input-sha256 "$SHA" \
  --format parquet --split train --limit 1000 --part-rows 250 \
  --pipeline-schema --allow-candidate-sample --out out/b2-openwebmath-pilot
```

Candidate mode requires explicit `--allow-candidate-sample`, candidate status, a matching registry and local asset SHA-256, upstream train Parquet, at most 10,000 rows and 1,000 rows/part. It does not change source acceptance, pack registration or production readiness. Candidate mode is distinct from fixture mode. The `train` directory denotes upstream split layout only, not authorization to train. Run only in a fresh output directory. `--pipeline-schema` adds `lang_label` for downstream schema compatibility; it does not authorize running the cleaner.

After conversion, verify the manifest and record count-only evidence:

```bash
python - <<'PY2'
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, 'teams/01-data-a/pipeline')
import clean_manifest
root = Path('out/b2-openwebmath-pilot')
p = root / 'manifest.json'
m = json.loads(p.read_text())
clean_manifest.validate(p, clean_manifest.sha256(p), dict(Counter(x['split'] for x in m['shards'])))
for part in m['shards']:
    assert clean_manifest.sha256(root / part['path']) == part['sha256']
print('Manifest and part hashes verified; pilot only')
print((root / 'onboarding_evidence.json').read_text())
PY2
```

`onboarding_evidence.json` reports elapsed seconds, rows/sec, NFC output UTF-8 bytes and MiB/sec, input asset bytes and output parquet bytes. Timing includes the two full input checksum reads and output part hashing; excludes download. This is conversion throughput, not tokenization throughput or whole-corpus performance. The evidence JSON contains variable wall-clock timing; the part files and manifest remain deterministic for the same pinned inputs and environment. Commit only reviewed count/hash evidence (no raw source data, source URLs containing credentials, or benchmark text). Real conversion and cleaning diagnostics have executed in the repository environment; their aggregate evidence is under `results/openwebmath-pilot/`.

## Remaining work before B2 closure

- [ ] Prepare the five new ranked sources and remaining acquisition/schema/language adapters; track all 49 non-Indic rows, exclude the seven held rows from pretraining and preserve Data B ownership of the 32 Indic rows.
- [ ] Agree production canonical IDs and split policy. Broader bounded Parquet pilots exist; additional formats, mixed record routing, full-source execution and resumability remain separate work.
- [ ] Close per-pack transfer/coverage decisions and two-reader gold/harm; regenerate reviewed production rules, pass actual-ID dispatch checks and adopt a new pin only after approval.
- [ ] Integrate accepted sources into coordinated pack/licence and dedup-priority tables; retain attribution and generator/model terms in the agreed metadata contract.
- [ ] Agree execution scale and submit sized full-source jobs; verify downstream dedup, adopted F2, ledger, shard, provenance and leak gates. F2 adoption stays pending despite merged #909/#1017/#1136; corpus-v1 history remains intact.
- [ ] Refresh #974 and the dedicated evidence-tracker workflow with reviewed results and delivery paths; obtain downstream training admission after all gates pass.

## Historical TSAI review follow-up

This records the original conversion-review requests. Current validation and
dispatch evidence are linked near the top of this README.

Run with the repository environment activated (do not count skips as passes):

```bash
set -o pipefail
B2=teams/01-data-a/onboarding
python -c 'import sys, pyarrow; print(sys.version); print("PyArrow", pyarrow.__version__)' && \
  python -m pytest "$B2/tests" -q -rs
```

The import check must succeed and pytest must report zero skips. Two new end-to-end Unicode tests cover JSONL and Parquet inputs; the original three conversion cases still run. Save the actual test output in the PR or a committed count-only evidence log. No accepted sources, real-data conversion or downstream integration are claimed by this review update.

## Initial validation (historical v1)

Packaging environment: Python 3.13; `python -m pytest tests -q` returned **20 passed, 3 skipped**. The three skipped tests require PyArrow (not installed and package installation unavailable). `python -m compileall -q onboarding.py tests` and default registry validation succeeded. No real dataset or Parquet conversion was executed here. Run the full test/smoke commands in the existing repo environment before reporting conversion evidence.

## Historical review-fix and pilot validation

Review-fix commit `8557d632`: owner reported **26 passed, zero skipped** in the repo Python 3.12 environment, with one non-blocking AnyIO pytest deprecation warning. Next WIP increment: packaging run **24 passed, 6 skipped** (PyArrow absent; five existing Parquet tests and one new candidate pilot roundtrip). Re-run all 30 tests in the repo environment; this does not substitute for real-source pilot evidence.

## Initial cleaning diagnostics and source inventory intake

See [CLEANING_TRIAL.md](CLEANING_TRIAL.md) for the pinned OpenWebMath diagnostic trial, optional new-source gold harm tests, and the historical inventory reconciliation. Conversion evidence records 1,000 documents in four parts at 946.62 docs/sec. The actual diagnostic has run; all profiles have nonzero second-pass changes and no gold, so their harm status is `NOT_TESTABLE`. This older pilot retains its own revision and manifest pins.

## Initial all-source MVP batch (29 November 2026)

This historical batch uses `inventory/new_sources_43854e40.csv`, pinned to #959 head `43854e40a974206bf458c011f8e01bde809f4e00` and original Git blob `a26d36d7cc98a1522255c1357e72076632825ee1`. The snapshot is normalized to LF in this checkout; the reconciliation verifies the original CRLF blob. It covers the original **35 non-Indic source rows**. Current ownership is tracked in the separate 81-row inventory above, including Data B's Indic queue. B1 overlap and licence checks are inherited claims, not B2 acceptance. NC, ND and unstated licences are allowed under TSAI's lab ruling; generator restrictions and actual terms still need review.

The reusable path is: inspect pinned cards/file lists, generate per-subset candidate configurations and metadata, read bounded upstream prefixes, convert, execute a candidate profile, verify parts and report every source's status. No source is silently omitted.

```bash
B2=teams/01-data-a/onboarding
python "$B2/reconcile_inventory.py" --out out/b2-current-review.csv
python "$B2/discover_sources.py" --out out/b2-discovery-new
python "$B2/batch_onboarding.py" prepare \
  --discovery out/b2-discovery-new --out out/b2-catalog-new
python "$B2/batch_onboarding.py" run \
  --catalog out/b2-catalog-new/source_catalog.json \
  --out out/b2-batch-new --evidence out/b2-evidence-new \
  --limit 64 --asset-mib 64 --total-mib 256
```

Use the existing Python 3.12 `llm` environment. Discovery caches public cards and file lists, resolves the three formerly missing revisions separately and records hashes. It never accepts gated terms. Preserve the generated catalog to replay those exact resolved revisions. Use fresh preparation/run/evidence directories. Discovery can reuse matching cache files, but requires a fresh `inspection.json` log destination.

`prepare` produces `source_catalog.json`, `cleaning_profiles.json`, a complete-only `pack_table.candidates.json`, `pack_metadata.csv` covering every proposed pack, and `metadata_blockers.csv` for null fields. New candidate exports use `candidate_packs` and deliberately cannot be supplied as a production `--pack-table`. All six complete metadata fields are checked by the existing row validator. Historical exports used the production-compatible `packs` shape; they remain historical inspection artifacts and must not be supplied to a training job. The catalog expands multi-subset sources: the recorded initial output has **133 candidate packs, 125 complete candidate metadata rows and eight incomplete rows**. Metadata classification and terms remain proposed; no production pack table is overwritten. Mixed programming-language sources remain blocked until routing is implemented rather than receiving a fabricated language. The AlgebraicStack increment below expands its original blocked row into separate language packs.

Adapters support Parquet, JSONL, gzip and zstd (through existing PyArrow), plus an explicit commit message/before/after renderer. HTTP range responses, offsets, sizes, per-asset and aggregate byte budgets are checked. The sample's checksum is **not** presented as the full upstream asset checksum. Original projected metadata and row ordinals are retained locally in `upstream_rows.jsonl`; staged sample hashes and immutable upstream identity are recorded separately. IDs are still provisional, and prefixes are not representative full-source samples.

The candidate profiles are executable and pin the existing cleaner. Math and English profiles use shared scope intersections through explicit rule adapters. `preserve-v1` applies NFC and a blank guard while preserving code/IR/markup; source-specific disease rules and privacy coverage remain pending for those sources. No production cleaner SCOPE or approved pin changes. Cleaned Parquet contains first-pass output only; the second pass measures idempotence without rewriting output. Gold is not generated or inferred. These profiles are not approved cleaners.

The final local batch executed **31 pack pilots across 20 source rows, 1,984 input documents**, with no execution errors. All executed converted/cleaned parts passed physical hash/schema/ID validation. The remaining **102 packs across 15 source rows** are explicitly blocked, chiefly by gated access, external content retrieval and unresolved language/structured mappings. The 64-row samples had zero second-pass changes, but compatibility/LaTeX alerts remain, and the larger historical OpenWebMath trial still has idempotence findings. Every harm result remains `NOT_TESTABLE` without gold.

Reviewed count/hash evidence and source coverage are under `results/batch-43854e40/`. Raw samples and cleaned Parquet stay under `out/`. `--reuse-data <prior-output>` reuses only samples matching source revision, asset path, mapping, sample/metadata hashes and row limit; it reruns conversion and cleaning into fresh outputs. `--pack <pack_id>` can select a retry, while every other pack is explicitly reported `not_run`. Do not treat a selective retry report as full inventory coverage.

Next delivery work: implement language routing and remaining structured/retrieval adapters; obtain existing authorized gated access; review metadata classifications, transferred rules and preservation alerts; complete required gold/harm approval; then agree and execute the full-source conversion scale. This batch is evidence of working bounded onboarding, not B2 closure or authorization to train.

## AlgebraicStack language routing

`language_routing.py` routes the pinned Proof-Pile-2 `algebraic-stack` training files using their explicit source-language names. It covers 16 languages: Agda, C, C++, Coq, Fortran, GAP, Haskell, Idris, Isabelle, Julia, Lean, Maple, Matlab, Python, R and TeX. The upstream card and file list are pinned at `901a9273a770e9d4138c5ddd91802f9c5c6cdc4b`; `examples/algebraic_stack_files.fixture.json` contains public file names only for offline tests.

Every one of the 79 training assets has an assignment: 78 assets route to the 16 language packs, and the notebook asset stays in an explicitly blocked `unresolved` group. `Jupyter Notebook` is a container label, not proof of a Python kernel. Unknown future file names also remain unresolved. The 19 test and 19 validation assets are recorded as exclusions. Edited catalogs cannot read held-out paths through the routed execution path: validation happens before acquisition.

Each routed pack retains the upstream subset `algebraic-stack`, records its full training-asset list and receives its own language metadata. Domain/lane stay `math`, with candidate classification pending review. The sample uses the first asset by name, preferring the explicit proof-step asset for Isabelle and Lean. This maps all assets but executes only one bounded asset prefix per language; it is not multi-asset or full-source conversion.

The runner cross-checks explicit record language claims against the asset route, accepting documented spelling aliases such as `C++`/`cpp`. Metadata can be a JSON object or the upstream JSON string. Conflicts and malformed metadata block the pack; known source assets without language claims use the path-derived language and report that count separately. The original metadata and zero-based source row ordinals remain in the local provenance sidecar.

All AlgebraicStack packs use `preserve-v1`; prose/math cleanup rules are not transferred onto code or formal proofs. Candidate-only `text_mapping.allow_blank: true` permits a single string field to retain blank records during staging. The profile's blank guard then drops and counts them, preserving the original ordinals and IDs of other documents. Null, non-string and missing text still fail. Accepted-source conversion retains its default blank-input refusal.

The new scoped catalog and count/hash evidence are in `results/algebraicstack-901a9273/`; earlier batch evidence is unchanged. The actual run converted 1,024 documents (64 per language), retained 1,021 unchanged staged texts and dropped three blank Lean proof-step records. Explicit metadata language claims matched for 768 records; 256 records used the known asset language without a record language label. All 32 converted/cleaned manifest sets passed hash/schema/ID checks, with no retained preservation alerts or second-pass changes. Fifteen nonblank pilots reproduced the initial run's manifest/part hashes. The notebook group is still blocked, so the source is not fully onboarded. Re-run the scoped catalog into fresh output directories, with `B2_DATA` set to an external data directory:

```bash
B2=teams/01-data-a/onboarding
python "$B2/batch_onboarding.py" run \
  --catalog "$B2/results/algebraicstack-901a9273/source_catalog.json" \
  --out "$B2_DATA/algebraicstack-new" --evidence out/b2-algebraicstack-new \
  --limit 64 --asset-mib 8 --total-mib 64
```

`prepare` now also writes `language_routing.json`. Regenerating the complete 35-row catalog produces 149 candidate packs, 141 complete metadata rows and eight incomplete rows; the initial 35-source execution has not been rerun. Notebook routing, per-source licence/cleaner approval and gold remain pending. No production registry, cleaner scope or pin is changed by this increment.

## OPC record-level language routing

`record_routing.py` handles all three subsets of the pinned `OpenCoder-LLM/opc-annealing-corpus` revision `078e4bc1d39725cccc18514d2e3278a3fe191110`. Real schema inspection found that `algorithmic_corpus` and `synthetic_code_snippet` use `lang` for programming language, while `synthetic_qa` uses `program_lang` for code and `lang` for natural language. Routing respects that distinction; it never interprets Q&A's `en`, `zh` or `ko` as a programming language.

`prepare` creates three executable source templates across the two B1 inventory rows. Their language remains null until records are read, so they are excluded from the complete metadata table at preparation time. During `run`, each selected template acquires one bounded prefix, partitions it once using explicit record labels, and instantiates separate candidate packs. Common aliases are normalized (`JS`, `TS`, `c#`, `Bash`, etc.). File extensions, when supplied, must agree with the programming-language claim. This is metadata routing, not a syntax classifier or a guarantee that every code block has one language.

Q&A is grouped by programming language **and** natural language. Its proposed script comes from the natural-language label (`en → Latn`, `zh → Hani`, `ko → Hang`); the code can also contain Latin characters. Natural language stays outside the strict six-field pack metadata and is recorded in routing evidence and provenance. These script/classification choices remain proposals requiring review. All packs retain the code lane/domain and use `preserve-v1`.

Missing, mixed, unknown or conflicting language labels, unsupported natural languages, incompatible extensions and non-string text are retained as explicit unresolved rows with original ordinals and reasons. They are not guessed, silently discarded or converted with invented metadata. Blank string records can reach the profile's counted blank guard. Every prefix must satisfy `input rows = routed rows + unresolved rows`.

Each routed group preserves its **original source-asset row ordinals**, including gaps. Its candidate IDs use the immutable source revision, source asset path, pack and original ordinal (`...upstream-path-row-v2-provisional`). Changing the prefix size or the local staged sample checksum therefore does not renumber an existing routed document. Input checksums are still independently verified. This new candidate-only identity option does not change the legacy ID scheme or settle the production canonical-ID contract.

The actual pilot acquired 64 rows from each subset's `1.jsonl` asset: **192 rows routed into 19 candidate packs covering 10 programming languages**, with zero unresolved rows in these prefixes. All 192 staged texts were retained unchanged, with no preservation alerts or second-pass changes. Synthetic Q&A included 53 English, nine Chinese and two Korean rows. These observed groups are not an exhaustive language inventory for the full sources, and generator/model licence evidence remains pending.

The runner saves verified source prefixes under `source_samples/` in the external data output. `--reuse-data` checks their identity, requested limit, mapping, record hash and original ordinals before rerouting them; it does not download the same prefix for every language group. Replay through the original templates, not the generated `observed_packs.json`, which records observed metadata only. A `--pack` selection refers to a template and reroutes that template's complete bounded prefix.

The scoped template catalog, observed metadata rows, routing counts and checksums are under `results/opc-078e4bc1/`. To repeat with `B2_DATA` set to your external data directory:

```bash
B2=teams/01-data-a/onboarding
python "$B2/batch_onboarding.py" run \
  --catalog "$B2/results/opc-078e4bc1/source_catalog.json" \
  --out "$B2_DATA/opc-new" --evidence out/b2-opc-new \
  --limit 64 --asset-mib 8 --total-mib 24
```

The new metadata table contains only the groups observed in these samples. Full-file/multi-asset coverage, source acceptance, licence/generator checks and cleaner/gold approval remain separate tasks. Other mixed-code sources with different schemas or external-content requirements remain blocked; the OPC field convention is not automatically applied to them.
