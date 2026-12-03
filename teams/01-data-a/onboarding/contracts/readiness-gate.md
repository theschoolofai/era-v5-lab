# Offline readiness preflight v1

`readiness_gate.py` reads a draft execution request, a separate current assessment,
a hash-pinned decision registry and local safe evidence reports. It launches no
jobs and modifies no registry, configuration or training admission state.
Install the onboarding requirements into the existing Python environment first.

```bash
B2=teams/01-data-a/onboarding
python3 "$B2/readiness_gate.py" \
  --request /path/to/execution-request.json \
  --assessment /path/to/current-assessment.json \
  --decisions /path/to/reviewed-decisions.json \
  --decisions-sha256 <independently-reviewed-registry-sha256> \
  --evidence-root /path/to/safe-reports \
  --stage production
```

Exit 0 means offline preflight PASS; exit 1 means BLOCKED. Stdout is JSON.
The success report pins the request, assessment and decision registry. Do not
publish local input files containing private metadata. File pins bind exact bytes;
even reformatting a request requires re-binding evidence and decisions.

The execution-request schema remains draft/unapproved. Its status is never treated
as an authorization. All pins, limits, output locations and source selections must
be resolved for preflight; acquisition conservatively requires those fields too.

Current assessment shape (keep the historical baseline unchanged):

```json
{
  "schema_version": 1,
  "execution_request_sha256": "<request file hash>",
  "packs": [{
    "pack_id": "<actual B2 ID>",
    "implementation_revision": "<40 hex commit>",
    "gates": {
      "metadata_terms": {
        "status": "PASS", "blockers": [],
        "evidence": [{"path": "metadata-report.json", "sha256": "<file hash>"}]
      }
    },
    "approvals": {
      "source_selection": {"status": "APPROVED", "decision_reference": "decision-001"}
    }
  }]
}
```

Populate all gates and approvals needed by the requested stage. Pack IDs must
match the request exactly, without duplicates. Each report is JSON containing
`result: PASS`, `gate`, `pack_id`, `implementation_revision`, `cleaner_sha256`
and `execution_request_sha256`. A report hash is verified before parsing. Paths must stay inside the evidence root,
including after symlink resolution. Evidence reports must be metadata only.

For gold/harm, the reviewed `cleaner_adoption` decision must contain
`gold_harm_tiers`, a map keyed by pack ID. Set the value to `["R", "T"]` for
reference regression plus a transfer review, or `["R", "N"]` for reference
regression plus new gold. This field records the approved plan for the pack
under the same request hash. It does not approve the proposed quality strategy.

Submit each tier as a separate report under the pack's `gold_harm` evidence,
with `gate: gold_harm` and `tier: R`, `T` or `N` as appropriate. Every tier
report must bind the actual candidate cleaner, implementation and request.
Use the deployed candidate's `clean()` entry point for evidence used for
acceptance. A reference result describes the run on reference gold. The T or N
report must include nonempty `authors` and at least two distinct `reviewers`
who did not author the evaluated route. The validator compares those IDs
ignoring case and surrounding whitespace.

The preflight accepts exactly one scoped PASS report per approved tier.
A legacy PASS without a tier, reference-only evidence, a duplicate tier,
or an unapproved tier combination blocks production and training.
Acquisition requires the metadata gate and its own approval records.

Decision registry shape:

```json
{
  "schema_version": 1,
  "decisions": [{
    "id": "decision-001",
    "kind": "source_selection",
    "status": "APPROVED",
    "execution_request_sha256": "<request file hash>",
    "pack_ids": ["<actual B2 ID>"],
    "authority": "<authorized decision maker>",
    "reference": "<reviewable decision URL or immutable record>"
  }]
}
```

Each approval reference must match both the request and a registry entry with the
correct kind, exact request hash and applicable pack. Maintain this registry as a
separate reviewed orchestration artifact. Supply its expected hash from that
review, not from an untrusted contributor submission. Revocations require a new
registry/hash and a fresh check. The tool cannot authenticate a human identity,
decision URL, reviewer independence or authority; these are human review inputs.
It checks recorded bindings, not external approval authenticity.

Stage requirements:

| Stage | Required evidence gates | Required decisions |
| --- | --- | --- |
| acquisition | metadata_terms | source_selection, acquisition |
| production | All six tracker gates | source_selection, acquisition, cleaner_adoption, production_execution |
| training | All six tracker gates | All five, including training_admission |

PENDING, BLOCKED and NOT_APPLICABLE all block required gates in v1. No silent
waivers are supported. Historical votes cannot substitute for current reports.
Every report binds the whole request, conservatively requiring refreshed evidence
when its scope changes. No wall-clock expiry is inferred; an otherwise current
approval may require human revocation in the decision registry.

Limitations: no acquisition, resource enforcement, output-path safety enforcement,
Parquet/sidecar inspection, canonical ID adoption, report semantic verification,
production dispatch wiring or execution authorization is implemented here.
Production runners must consume this contract and enforce their own file and
resource guards; invoking those runners directly is not protected by this CLI.
