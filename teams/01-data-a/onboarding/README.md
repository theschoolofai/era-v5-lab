# G1 B2 — new source onboarding (WIP)

**Owner:** Vijay Patil (`patilvijay23`). Lab 5, build task 2. This is a draft, not a completed B2 or a production job request.

TSAI asks for each source outside the 38 sample packs: cleaning rules, a complete pack-table row (language, script, domain, lane, licence and licence source), and conversion to Parquet parts containing `doc_id`, `pack_id`, `text`. The downstream pack-table refusal, shard verification and provenance checks remain part of the handoff.

## Scope and current state

- `sources.json`: accepted-source registry, initially empty pending B1/D1 (#959) and G2 reconciliation. The fixture registry is separate. `candidates.csv` records the fallback candidates in #959 as of the initial inspection; none are approved, and alternate slices/overlapping sources must be classified before registration. Candidate licence labels and upstream evidence URLs are recorded with caveats; they are preliminary, not authorization or a substitute for pinned-revision licence verification.
- `onboarding.py`: registry validation, non-destructive pack-table overlay, read-only cleaner/dedup preflight and bounded conversion of local staged JSONL or Parquet (single input asset per run). No network fetch, automatic licence acceptance, or automatic production registration.
- `examples/`: synthetic test input only. No real dataset or benchmark content is included.
- `tests/`: validation/refusal, deterministic IDs, NFC-only text normalization and joiner preservation, and Parquet roundtrip/failure tests.

### Compatibility with the existing branch

The branch's `shards/pack_table.py` accepts a `{"packs": {...}}` table with four metadata fields plus the optional pair `license` / `license_source`. B2 requires all six for each new row. Existing rows are retained exactly as supplied; the branch's original 38 rows still need the licence restoration in #966. No new capability lane is invented: the six existing lane names are used. Synthetic code belongs to the code lane unless the team changes that contract. Keep generator model/licence and attribution metadata in the registry; the existing pack table rejects extra fields. Do not change the production table until reviewed.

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

## Onboard a real source

1. Select a genuinely new source from TK's inventory (#959), or a reviewed G2/SD candidate; confirm overlap with the 38, ownership, licence and exact revision. Post-training structured data remains with G10/#914 in v1.
2. Copy the fixture registry entry as a schema example into `sources.json`; replace all fixture values with verified metadata. Use `status: accepted` only after source acceptance; `cleaning.status: proposed` is fine for raw sample staging but not production. For generated data add generator model and licence evidence in registry metadata outside the six-field `metadata` object.
3. Stage an authorized local JSONL/Parquet asset and record its checksum and upstream path/revision independently. Conversion requires the input SHA-256, explicit format and split, positive row limit and new output directory. Source revision is a recorded claim; v1 does not authenticate it against the Hub. IDs are provisional SHA-256 of source ID, source revision, upstream split, pack ID, asset digest and original zero-based row ordinal. Reconcile with the existing canonical ID scheme before production. Repackaging upstream assets changes IDs. No implicit deduplication or train/heldout split is performed.
4. Run `pack-overlay`, `preflight` and `convert` using `--registry "$B2/sources.json"`; use `--pipeline-schema` only when preparing the downstream sample. Mapping supports one or several flat string fields with an explicit separator. Blank/non-string/missing fields fail the run, rather than silently dropping documents. Batching is by rows, not bytes; bound the part size for long documents.
5. Review resulting `manifest.json` and `onboarding_evidence.json`. Files are staged in a temporary directory and published only on successful conversion; use a single writer, stable local inputs and a fresh output directory. No resume support in v1; failed runs can be restarted from scratch. Do not commit raw outputs or access tokens.

## First real-source pilot (next WIP increment)

`pilot_sources.json` is a **separate candidate registry**, not an accepted-source list. OpenWebMath is proposed because #959 lists it as a MegaMath fallback and the upstream card and one asset can be pinned. `candidates.csv` now records a proposed classification, coordination owner, cleaning reference and remaining acceptance gate for all nine fallback candidates. The classifications are proposals, not verified unique-token supply or approvals. #941 also surveys peS2o and other data kinds; select an exact peS2o release/subset with SD before adding it as a pilot. Keep structured G10 sources in their own workstream.

### Source and metadata

- Hub: `open-web-math/open-web-math`, revision `2467608a559a4cf3e23b69c8d4e99fb94eb44e09`, train split. The [pinned card](https://huggingface.co/datasets/open-web-math/open-web-math/blob/2467608a559a4cf3e23b69c8d4e99fb94eb44e09/README.md) declares `text`, `url`, `date`, `metadata` string fields and ODC-By 1.0 plus Common Crawl terms. The text mapping is `text`; do not infer upstream article licensing or unique supply. This pilot keeps source identity and original row ordinal through the asset checksum and provisional ID, but does not retain all upstream per-document metadata in the B2 parquet.
- Proposed pack `math-openwebmath`: language `en`, script `Latn`, domain/lane `math`, licence and source in the registry. It is not written into the production pack table.
- [Pinned asset and SHA-256](https://huggingface.co/datasets/open-web-math/open-web-math/blob/2467608a559a4cf3e23b69c8d4e99fb94eb44e09/data/train-00000-of-00114-5a023365406cb9c4.parquet): `18d7ef70a6ef61f09c020950626d7e6e61d1300f3f85beddbd3b3c6801071a41`, about 236 MB. Obtain locally only if permitted by the source terms. The first 1,000 rows are a prefix smoke, not a random or representative sample.

### Cleaning review (proposed, not executed)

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

`onboarding_evidence.json` reports elapsed seconds, rows/sec, NFC output UTF-8 bytes and MiB/sec, input asset bytes and output parquet bytes. Timing includes the two full input checksum reads and output part hashing; excludes download. This is conversion throughput, not tokenization throughput or whole-corpus performance. The evidence JSON contains variable wall-clock timing; the part files and manifest remain deterministic for the same pinned inputs and environment. Commit only reviewed count/hash evidence (no raw source data, source URLs containing credentials, or benchmark text). The new code is tested with a synthetic stand-in; the real pilot has not yet been executed in the packaging environment.

## Remaining work before B2 closure

- [ ] Reconcile TK/G2/SD candidate inventories; add verified source-specific configurations for every agreed new source; record blocked/excluded sources and reasons.
- [ ] Confirm canonical doc ID, stable upstream asset identity and train/heldout assignment; extend to multi-asset and pinned Hub streaming conversion, resumable parts, bounded bytes/RAM and measured throughput.
- [ ] Approve cleaning profiles, extend real cleaner scope and shared F1 dispatch, test new sources (including idempotence and harm), update cleaner pin only via agreed follow-up.
- [ ] Complete licence and pack-table integration (#966/B6) and dedup priority/eligibility with KS. Extend generator metadata contract with G10/G11 if needed.
- [ ] Real source sample/full conversion evidence per accepted source; confirm TSAI's required execution scale and submit job request if needed. Run F2, dedup, shard verification and provenance integration; keep B2 outside current corpus-v1 scope.
- [ ] Update #937 with actual results, gaps and delivery paths. No assertion of production readiness until the above checks pass.

## TSAI review follow-up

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

## Review-fix and pilot validation

Review-fix commit `8557d632`: owner reported **26 passed, zero skipped** in the repo Python 3.12 environment, with one non-blocking AnyIO pytest deprecation warning. Next WIP increment: packaging run **24 passed, 6 skipped** (PyArrow absent; five existing Parquet tests and one new candidate pilot roundtrip). Re-run all 30 tests in the repo environment; this does not substitute for real-source pilot evidence.

## Next increment: cleaning diagnostics and source inventory intake

See [CLEANING_TRIAL.md](CLEANING_TRIAL.md) for the pinned OpenWebMath diagnostic trial, optional new-source gold harm tests, and reconciliation of the 35 preliminary #959 inventory rows. The committed pilot evidence records 30 tests passed, zero skipped; 1,000 documents converted, four parts, 946.62 docs/sec. The diagnostic is separate from production and has not yet run on the real pilot.
