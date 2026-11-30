# V4 GSA document-boundary audit

This GSA-only audit reuses Sunil's provenance checker and reads unchanged V4
source. It does not modify 1(b), its config, the loader, or training.

## Pins and scope

- Integration: final 1(b) pin confirmed by Sunil on 30 November 2026, `4c65fc06fd6f5206b7e6ce243c61f3d1cac4df67`.
- V4: [The-School-of-AI/LLM](https://github.com/The-School-of-AI/LLM) at
  `2c18402e6394de37b7d6b1a1655c7ca878ad377f`.
- Model: `lightninglm/models/recurrence_model_1b_non_rev.py`.
- Config: `configs/v4_baseline_1b.yaml`, unchanged.
- [Packing contract #890](https://github.com/theschoolofai/era-v5-lab/pull/890):
  positive `doc_ids` identify windows; zero identifies padding. Attention is
  causal and restricted to equal window IDs. Padding queries may attend earlier
  padding and themselves, avoiding empty rows.

The boundary fixture uses metadata conventions only. It is not a complete
packed piece and does not replace #890's format validation. Sunil confirmed
that the existing integration revision is the final 1(b) pin. This audit branch
reuses #995 rather than maintaining a separate V4 integration.

The actual Model1B baseline is **non-reversible**. Full V4 isolation also needs
DeltaNet state handling, short-convolution resets and positions. Coordinate
those owners with Raj/Sunil after the GSA pass. Nothing here blocks Monday 1(b).

## Finding

The pinned GSA forward accepts `attention_mask`, then calls `_token_keep_mask`.
For pairwise masks, this helper retains only whether each key is valid for any
query. It cannot retain which document each query/key belongs to.

The indexer call uses `causal=True` and `is_training=False`, without document
metadata. Sparse attention receives a selected-key mask; that kernel is not
being accused of ignoring it. Document relationships are discarded upstream.

For `[1, 1, 2, 2, 2, 0]`, Boolean and zero/negative-infinity additive document
masks both normalize to six valid tokens. Causal token-validity masking permits
six cross-document edges between the real windows; the intended mask permits
zero. With fixed keys, zero Q/K and values one in window 1 and zero elsewhere,
the last query of window 2 returns `[0.4, 0.4]` without isolation and `[0, 0]`
with isolation. The document-2 loss has nonzero value gradients into window 1
without isolation; the intended mask makes those gradients exactly zero.

**This is a source finding and reference witness, not execution of full GSA.**
It does not execute top-k selection, RoPE, gates, projections or CUDA attention.
Filtering after top-k alone does not prove document-aware selection: other
documents can consume the key budget.

## Files

| Path | Purpose |
| --- | --- |
| `perfkit/gsa_audit.py` | Verified-source inspection, unchanged helper extraction, tiny reference and evidence report. |
| `jobs/gsa_audit.py` | CPU CLI; prints JSON and optionally writes a requested report. |
| `correctness/test_gsa_audit.py` | Dense-equation output/gradient comparisons, gradcheck, isolation, causality, validation and source checks. |

The helper executes from the verified source AST without importing V4's
CUDA/FLA stack. No V4 implementation is copied into this repository. Source
checks skip explicitly if the checkout is absent; wrong SHA or modified tracked
`lightninglm/` files fail verification.

## CPU commands and evidence

Use Python with PyTorch, PyYAML and pytest; CPU PyTorch suffices. From
`teams/06-performance`, fetch V4 once with Sunil's helper:

```bash
bash jobs/fetch_v4.sh
```

Alternatively use an existing checkout at the exact pin. The audit never
fetches automatically. Before pytest, set its location:

```bash
# Linux/macOS
export G6_V4_ROOT=/path/to/LLM
```

```powershell
# PowerShell
$env:G6_V4_ROOT = 'C:\path\to\LLM'
```

From the repository root:

```bash
python -B -m pytest teams/06-performance/correctness/test_gsa_audit.py --all-configs -q -rs -p no:cacheprovider
```

From `teams/06-performance`:

```bash
python -B jobs/gsa_audit.py --v4-root /path/to/LLM --out results/gsa_cpu_inspect.json
```

CPU-only cases use explicit CPU tensors; the guarded runtime cases execute GSA
on CUDA. Use the CPU-only selection below to exclude runtime cases.


Reports include V4/model/kernel hashes, G6 revision and dirty flag, config hash,
shape/seeds, CPU environment, source call sites and the witness. Timing is
`null`; full-model correctness is `not tested`.

## Completion and remaining work

Completed: source inspection, unchanged helper execution, independent CPU
references, actual GSA CUDA output/gradient checks and baseline leakage
characterization at the pin above. The confirmed final pin matches the tested
integration revision; it does not require changing the baseline.

Remaining:

1. Measure mask construction, indexer, sparse attention and clean GSA separately,
   including eager/compiled comparisons. Correctness instrumentation must stay
   outside timed regions; exclude compilation/warmup and record shape, precision,
   device, repeat count and candidate/source hashes.
2. Coordinate an experimental document-aware selection arm with Raj/Sunil,
   checking key budgets as well as masking. No production mask patch is included.
3. Assign DeltaNet state resets, short-convolution resets and positions for
   full-model isolation. The pinned Model1B is non-reversible; other reversible
   models need a separate audit.
4. Share the audit commit, evidence and remaining scope with Raj/Sunil.

No training speedup or full-model document-isolation claim is made.

## CUDA checks and reproduction


The same test file now exercises the real pinned GSA when CUDA is available.
Both arms use V4's indexer, projections, RoPE and gates; the reference arm
replaces only sparse attention with an independent FP64 definition at the
captured boundary. This is not an independent definition of the whole GSA.

Coverage: FP32/BF16; T=1/37/65/129; D=32 and baseline D=256; Boolean/additive
pairwise masks and 2D padding masks. Checks cover selected-key bounds, sinks,
causality, identical selections across arms, output, Q/K/V gradients, input and
non-indexer parameter gradients. Explicit relative-norm limits are FP32
1e-5 / 5e-5 and BF16 1e-2 / 3e-2. FP32 has a 1.01 output negative control.
Indexer parameter gradients are expected to be absent at this pin; this is
nondifferentiable-selection characterization, not a trained-indexer claim.

Two baseline leakage tests (seeds 1234/4321) perturb document 1 and check its
influence on document 2 outputs/input gradients. Passing means the known defect
reproduces, not that isolation works. Future-padding perturbations separately
check causality.

The boundary wrapper temporarily replaces a Python symbol in this process and
restores it after the forward, including exceptions. It never edits V4 files.
It is not thread-safe and must not be used for training or timing.

From the repository root, after setting G6_V4_ROOT, CPU/source checks only:

    python -B -m pytest teams/06-performance/correctness/test_gsa_audit.py --all-configs -k "not cuda" -q -rs -p no:cacheprovider

On an approved CUDA host with V4's compatible environment, strict mode makes
missing CUDA/dependencies/BF16 support fail instead of yielding all-skipped
success. Linux:

    G6_REQUIRE_GSA_CUDA=1 python -B -m pytest teams/06-performance/correctness/test_gsa_audit.py --all-configs -k cuda -q -rs -p no:cacheprovider --junitxml=results/gsa_cuda.xml -o junit_family=legacy

PowerShell:

    $env:G6_REQUIRE_GSA_CUDA = '1'
    python -B -m pytest teams/06-performance/correctness/test_gsa_audit.py --all-configs -k cuda -q -rs -p no:cacheprovider --junitxml=results/gsa_cuda.xml -o junit_family=legacy

JUnit properties record V4 provenance, GPU identity/capability, PyTorch/Triton
versions, shape/dtype, selection summaries and numerical errors. Record the
tested G6 SHA and working-tree status alongside XML; HEAD alone does not
identify uncommitted content. Local CUDA correctness was subsequently run; see the execution evidence below.

Default collection skips unavailable CUDA checks explicitly. Wrong/dirty pins,
kernel provenance mismatches, compilation failures and numerical errors fail.
GSA QK-normalization and zero-init experiment overrides are rejected.

Timing/compile comparisons, experimental document-aware selection and full-model
isolation remain pending. The baseline stays unchanged.
Expanded CPU validation: **29 passed, 12 explicitly skipped in 4.74s**,
including wrapper restoration and strict-mode policy checks, using the same
conda pytorch environment with CUDA execution disabled. The 12 skips are CUDA
runtime cases. A CUDA skip is not a GPU PASS.
## Local CUDA execution evidence (29 November 2026)

- Device: NVIDIA GeForce RTX 3060 Laptop GPU; BF16 supported.
- Environment: Python 3.12.12, PyTorch 2.6.0+cu118, Triton 3.9.0.
- V4 source: exact clean pin listed above; no V4 edits.
- G6: base 4c65fc06 plus the uncommitted audit files.
- Strict CUDA run: **12 passed, 29 deselected, no skips, 51.26s**.
- CPU rerun after the metric correction: **29 passed, 12 CUDA skips, 4.74s**.
- Worst reported FP32 nonzero-reference relative error: approximately 2.85e-7.
- Worst reported BF16 nonzero-reference relative error: approximately 1.58e-3.
- Both seeds reproduce baseline cross-document influence; this is evidence of
  the known isolation defect, not an isolation acceptance PASS.
- JUnit was saved to the local temporary directory as g6-gsa-cuda.xml.
  Test durations include compilation/initialization and are not performance data.

The initial single-key case exposed an audit-metric issue: exact-zero reference
Q/K gradients were compared using a purely relative norm. The real kernel had
tiny floating-point cancellation residuals. The audit now handles an entirely
zero reference explicitly with maximum-absolute bounds 1e-7 for FP32 and 1e-4
for BF16. Nonzero references retain the original relative limits. A CPU negative
control rejects an incorrect 1e-4 FP32 zero-reference gradient. Reported error
values for zero-reference tensors are absolute errors, not relative errors.

The run emitted Triton 3.9's unset FP-fusion-default warning. Its setting was
not changed for this audit. FLA was unavailable locally, but GSA's required
kernels loaded and executed; this does not establish DeltaNet/full-model support.

Reproduction from the repository root, with G6_V4_ROOT and
G6_REQUIRE_GSA_CUDA=1 set:

    python -B -m pytest teams/06-performance/correctness/test_gsa_audit.py --all-configs -k cuda -q -rs --tb=short -p no:cacheprovider --junitxml=results/gsa_cuda.xml -o junit_family=legacy

No training benchmark, mask-overhead timing or compile comparison was run.
## Final-pin handoff (30 November 2026)

Sunil's team-channel confirmation names 4c65fc06 as the final 1(b) pin and
explicitly clears the GSA audit handoff. This is the integration revision already
used by this audit; no baseline model/config update is required.

Verified config:

- Path: teams/06-performance/configs/v4_baseline_1b.yaml.
- Original Windows working-tree SHA256 (CRLF):
  ffa2d3f81a5f863493a8a832c2cf6aa7a7b7e307472626174c864d66fe619734.
- Final-pin Git-blob SHA256 (LF):
  d3e97dc2cb8da93a618a0239d9b98072594999c6d0597941f34983fa7530984a.
- Content is identical after normalizing CRLF to LF. The working-tree hash
  still matches the original CPU report; raw hashes differ only because of
  Windows checkout line endings, not configuration changes.
- Final-pin report smoke check: 1 passed, 40 deselected in 3.57s on CPU.
- Original audit implementation commit: 0e043fa0 (this handoff only updates
  documentation and the report's pin-status label).
- Existing component evidence: 29 CPU cases passed; 12 CUDA cases passed with
  no skips on RTX 3060 Laptop GPU, as detailed above.
- Mask-overhead timing and eager/compiled comparisons remain pending.
- Baseline cross-document influence is reproduced, not fixed. Full V4 isolation
  and production training correctness are outside this result.

The original CUDA run tested the audit working tree before its implementation
commit. This handoff does not represent a new CUDA or training run.