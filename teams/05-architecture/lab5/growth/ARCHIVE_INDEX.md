# Archived supporting material

The complete pre-cleanup evidence tree is preserved at **`c8b210715620fc143a6cd83f4ad6354bc991788d`** ([browse immutable snapshot](https://github.com/udisinghania/era-v5-lab/tree/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth)). No original results or failures were erased. [ARCHIVE_INDEX.json](ARCHIVE_INDEX.json) records the exact path, byte length, SHA256, immutable URL and removal reason for all 55 archived files.

| Archived category | Why it is outside the main review tree |
|---|---|
| Seven early operator/status notes | Superseded by the complete recipe and current reports; avoids reading untrained early notes as current status |
| Historical diagnostic bundles and their reader | Optional dependency failures/logs, including the earlier 90-file and 25-file bundles; exact bytes remain available |
| Path inventory and old regression log | Large diagnostics duplicate the compact audits and source provenance |
| Tiny CPU rehearsal records | Later scoped GPU qualification is retained; CPU history is still preserved |
| Verbose trained-recovery logs and aggregate summaries | All eight actual kill proofs, full per-stage comparisons, runtime, plan and source hashes remain in the main tree |
| Eleven SVG exports | Embedded PNG figures and plotting data/source remain; the exact vector versions are available in the snapshot |
| Twenty-four separate completion files | Every field is retained in [one 42 KB receipt collection](evidence/kaggle-screen-v1/results/completion-receipts.json), indexed by original path and SHA256 |

## Verify the reduction

```sh
python teams/05-architecture/lab5/growth/audit_review_evidence.py
python teams/05-architecture/lab5/growth/audit_review_evidence.py --verify-archive-source
```

The first command checks the retained records without network access. The second additionally verifies the archived files against the original local Git objects and compares all 24 collected receipts with their exact original JSON contents. It never trains or fetches implicitly. If the original object is absent from a fresh clone, fetch it explicitly:

```sh
git fetch https://github.com/udisinghania/era-v5-lab.git c8b210715620fc143a6cd83f4ad6354bc991788d
```

To export the complete old evidence tree byte-for-byte without changing this checkout:

```sh
git archive --format=zip --output=../g5-evidence-archive.zip c8b210715620fc143a6cd83f4ad6354bc991788d teams/05-architecture/lab5/growth
```

Archived notes, code and notebooks retain their original scope. The split implementation is #1137. Analysis of excluded tensor/data payloads still requires the separately saved run outputs; Git preserves text/figures here, not those external payloads.
