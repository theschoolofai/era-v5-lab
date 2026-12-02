# Kaggle reproduction guides

<a id="readme"></a>
> Reading context, 30 November: this is the archived Run 1 launcher. Read [the main study](../GROWTH_STUDY.md) for why Run 2 followed and what it found. Do not treat these historical inputs/overlays as the current upstream loader integration or new-main qualification.

**Historical frozen-run guide.** This describes its recorded experiment/package, not pending work or permission to run it on arbitrary current main. Use [REPRODUCTION_SCOPE.md](../REVIEW_AND_REPRODUCTION.md#reproduction-scope) and [current results](../RESULTS.md). The notebook bytes and original experiment pins are unchanged.

<a id="readme-archived-free-gpu-screening-launcher"></a>
## Archived free GPU screening launcher

These are the notebook and editable plan used to prepare the original screening
study. They are reproducibility artifacts for the uploaded package, not a launcher
qualified for the newly merged main. Do not run their source overlays over main
or an existing frozen run. Keep the original frozen code and data unchanged.

<a id="readme-inputs-and-paths"></a>
### Inputs and paths

Attach the original `g5-growth-kaggle.zip` dataset in Kaggle. Its SHA256 is
`8f92cf9fef6f87f20355696b9e6882f26f79f9e3ce7f679803eaeba2cf5eb357`.
The notebook locates that filename under `/kaggle/input`; enable free GPU x2.
The package contains `data/train/train.shard-windows.json`, its selected shard
windows and clearance receipts, `data/heldout/`, `artifacts/tokenizer_latest.json`
and `artifacts/raw_table_P32.npz`. These paths are relative to the package root,
not the repository root. Keep manifest-relative paths with their payload files.
The prepared pool has 128,231,333 loss targets including EOS; no new tokenization
is needed. The frozen study records individual input hashes. Raw data and weights
are external and must not be committed.

Working state is `/kaggle/working/g5-dt3-screen/screen-state`. Restore the complete
saved tree at the same path for recovery with the original environment. Do not
compare the advanced dense checkpoint with an eight-update replay; the notebook
uses a separate qualification namespace. Ordinary resume must not restart growth
or re-warm. Source and runtime changes require a new qualification and study pin.

<a id="readme-historical-interpretation-and-replay-boundaries"></a>
### Historical interpretation and replay boundaries

The original study uses FP32, 1M dense-source targets and 200k targets per
continuation, seeds 1234/1235. It screens four stages and includes matched
re-warm/no-re-warm arms. It is not the required 100M-500M-token result per growth
step. Its final expanded model is 115.69M parameters, above the prescribed ceiling.
The sealed acceptance precision text says BF16 incorrectly; resolved configs say
FP32. Record the discrepancy rather than modifying the frozen manifest.

Before a new-main launch: qualify native and G7 checkpoint paths independently,
retain main's optimizer/logger changes, integrate the notebook orchestration
without old source overlays, and freeze a new study. The probabilistic routing
window from #892 is not enabled here; its growth-window persistence and resume
proof remain a dependency. The #893 control is not interchangeable with our
converted parent: LR comparisons require identical converted weights, optimizer
policy, data order, batch and exposure.

Completed Run 1 metrics, conversion receipts and trained recovery results are imported and reported in the main study. The original screening and trained-recovery launchers remain here for reproduction. The obsolete checkpoint/#919 probe launchers were removed; their returned evidence is preserved in [the pinned dependency archive](../ARCHIVE_INDEX.md), with scope in [the archived qualification note](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/GPU_RUNTIME_QUALIFICATION.md).

<a id="trained-recovery"></a>
<a id="trained-recovery-bounded-recovery-from-trained-checkpoints"></a>
## Bounded recovery from trained checkpoints

**Historical frozen-run guide.** This describes its recorded experiment/package, not pending work or permission to run it on arbitrary current main. Use [REPRODUCTION_SCOPE.md](../REVIEW_AND_REPRODUCTION.md#reproduction-scope) and [current results](../RESULTS.md). The notebook bytes and original experiment pins are unchanged.

Prepared runner: `harness/trained_recovery_runner.py`; notebook:
`g5-trained-recovery.ipynb`; external package: `g5-trained-recovery.zip` (~3.6MB).
Use a fresh Kaggle free GPU x2 session, same Torch 2.11.0+cu130 runtime. Attach the code
package, the original saved notebook output containing the eight checkpoints,
and the existing data dataset if its data/artifacts are not already in that
output. Notebook inputs are read-only; no re-upload of 4.7GB weights is needed.

The new engineering plan is frozen separately. Per stage and seed, initialize
from the verified trained weights, real Muon/AdamW state, source sampler and RNG.
Six updates use original optimizer peak rates and a two-update warm-up followed
by a constant peak. This is a declared new schedule because original completed
WSD checkpoints have zero LR. No source optimizer momentum is reset. No new
expert/depth conversion occurs in this test, which starts after each trained
stage, not inside the original historical transition.

Run an uninterrupted baseline. In another process, atomically commit updates
one and two, compute update three's backward pass, publish a ready marker and
pause before optimizer/balancing mutation. The controller verifies committed
step two and sends actual SIGKILL, requiring exit code -9 on Linux. A new
process restores step two and finishes updates three through six without
restarting warm-up. Compare model, optimizer, data-stream state, next batch,
CPU/CUDA/Python/NumPy RNG, step, deterministic loss/LR/batch trace and identity
hashes. Require weights to change and the imported source to have nonzero
momentum, so zero-LR replay cannot masquerade as recovery. Keep signal proof,
source pins, import identity and comparisons in the text evidence ZIP.

Two seeds run concurrently on separate visible GPUs. Completed per-stage
comparisons are skipped only if their plan/source pins match. An incomplete
stage reruns in a new attempt directory; prior evidence is retained. New replay
payloads are removed only after successful comparison; original inputs remain
untouched. Any failed comparison stops that seed. The notebook terminates the
other process group on failure and exports text evidence, not more weights.

Tests: two tiny CPU checks pass for exact partial-backward discard/resume and
empty-batch rejection. They are not trained GPU SIGKILL evidence. The full prepared GPU test subsequently completed; see [trained recovery results](../RECOVERY_EVIDENCE.md#trained-recovery-results) for its eight audited stage/seed comparisons and original scope. This custom engineering loop reuses the lab
model, loss, optimizer, reader, sampler and atomic payload writer; it does not
certify the complete train_week2 trainer, G7 DCP, distributed execution,
conversion interrupted mid-write or scientific quality/full-budget results.
Additional exposure is recovery-test cost and must not be added to the original
screening budgets. Hardware rate/memory claims require the actual GPU run.

Package correction: include the fixed Team 4 KAS V2 NPZ fixture and verify
KASCodec construction before starting workers. The first Kaggle attempt failed
before any update because that fixture was absent. Its source/data/checkpoints
are unchanged. Packaged codec construction now passes in an isolated extraction.

The package also includes the original p1536 unigram counts and supporting
fixture/count assets from the uploaded run package. A new CPU-only preflight
constructs and strictly restores all eight real trained checkpoints, checking
exact weight and optimizer-state hashes before any recovery updates. All eight
local import checks pass; see the `evidence/trained-checkpoint-inputs/import-preflight.txt` entry in [the pinned dependency archive](../ARCHIVE_INDEX.md).
No forward, backward or optimizer update occurs during this preflight.

<a id="original-experiment-preflight"></a>
<a id="original-experiment-preflight-growth-experiment-preflight"></a>
## Growth experiment preflight

**Historical frozen-run guide.** This describes its recorded experiment/package, not pending work or permission to run it on arbitrary current main. Use [REPRODUCTION_SCOPE.md](../REVIEW_AND_REPRODUCTION.md#reproduction-scope) and [current results](../RESULTS.md). The notebook bytes and original experiment pins are unchanged.

This package runs bounded engineering checks through the existing G5 trainer and
Muon/AdamW implementations. It is not a scientific training launch or a selected
growth recipe. The original working growth checkout is unchanged.

<a id="original-experiment-preflight-pinned-inputs"></a>
### Pinned inputs

- Grouping: #913 at `80989a6ed5a691fd9946822c59b146f8a6638f43`.
- Resume/LR: #899 at `67dc1f46566635520bfd694188f65e5e0bb27644`.
- Exact-zero guard: #919 at `271a4bfc4d2519a6571f89855ecbc49cf881b00b`.
- Growth implementation: source snapshot from `g5-lab5-growth-approach`, plus the
  engineering shard bridge. Every packaged file is listed in source-manifest.json.
- Frozen p1536 tokenizer and raw byte table are included as local artifacts.
- Fixtures contain 78 whole documents from 39 non-math sample-v0 shards, 57,274
  content tokens and 78 EOS targets. This is coverage testing, not mixture selection.
- The six validation documents are a short whole-document subset of the pinned
  G5 heldout. Their BPB is not the full official score.

<a id="original-experiment-preflight-approved-evaluation-contract-g9-clarification-28-nov"></a>
### Approved evaluation contract (G9 clarification, 28 Nov)

Use final heldout_v1: 1,059 documents in 15 slices, sha256
`21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb`.
The source sidecar and slice manifest are in its `data/` directory on main.
Pin approved fingerprints v2 explicitly, set sha256
`2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`.
The complete machine-readable contract is included as `g9-evaluation-contract.json`.

Run training-pool clearance from the full lab checkout with
`--fingerprints teams/09-evaluation/fingerprints/v2 --id-field id --text-field text`.
Use the full set, without exclusions. Add `--exclude heldout_g5_v1` only when checking
the protected heldout file itself. G9 reports zero of 1,059 heldout documents flagged
on v2 and on the provisional v3 revision named in their reply.

V3 remains an explicit supplementary audit and is not a baseline merge prerequisite.
G9's abbreviated v3 hash `2a235987...0557e90` differs from the MATH-enabled revision
`876f3b86...91061a` we inspected. Keep receipts bound to the exact set hash; do not
transfer the zero-match claim between revisions or silently change the shared default.

<a id="original-experiment-preflight-boundary-decision"></a>
### Boundary decision

The user requested EOS retention on 28 Nov. Each document retains its original EOS
as a training target. The first input is BOS, followed by shifted content tokens;
later windows use the preceding content token. EOS has zero text bytes but receives
next-token loss and is included in the loss-target token count. Each document's EOS
is present once. No target crosses into another document. Positions restart per piece.

Training metrics separate content tokens and EOS targets. Evaluation still uses
the native text-only DocumentWindows path and original heldout UTF-8 denominator.
The shared Team 5/6 format note must record the same boundary decision before a
scientific comparison is frozen. Packing and TST are not enabled by this preflight.

<a id="original-experiment-preflight-environment"></a>
### Environment

Use Python 3.10+ and an installed CUDA PyTorch build with native bf16 support.
The local GPU check used PyTorch 2.5.1, CUDA 12.1, free GPU (8 GiB).
Do not substitute fp16 silently. Every new machine must run this preflight first.

Additional dependencies: numpy, PyYAML, tokenizers, pytest. Pyarrow is needed only
to rebuild the fixture from the downloaded ZIP. No remote dataset download is needed.

<a id="original-experiment-preflight-run-from-the-extracted-package-root"></a>
### Run from the extracted package root

```bash
python teams/05-architecture/harness/preflight_growth.py --fixture data/preflight-128 --tokenizer artifacts/tokenizer_latest.json --byte-table artifacts/raw_table_P32.npz --out runs/dense --device cuda --batch-size 4
python teams/05-architecture/harness/preflight_growth.py --fixture data/preflight-128 --tokenizer artifacts/tokenizer_latest.json --byte-table artifacts/raw_table_P32.npz --out runs/upcycle --device cuda --batch-size 4 --parent runs/dense/native --transition upcycle
python teams/05-architecture/harness/preflight_growth.py --fixture data/preflight-128 --tokenizer artifacts/tokenizer_latest.json --byte-table artifacts/raw_table_P32.npz --out runs/depth --device cuda --batch-size 4 --parent runs/upcycle/native --transition depth
python teams/05-architecture/harness/preflight_growth.py --fixture data/preflight-128 --tokenizer artifacts/tokenizer_latest.json --byte-table artifacts/raw_table_P32.npz --out runs/experts --device cuda --batch-size 4 --parent runs/depth/native --transition experts
```

Each command performs four updates by default, writes native checkpoints, and
records its exact commands, config, source hashes, metrics and preflight.json.
Transitions consume pinned parent/template checkpoints through prepare_growth_stage.py.
Experts inherit trained source weights; no randomly initialized expert replaces them.
Outputs must be fresh directories. These checkpoints remain engineering artifacts.

To verify package paths on CPU without a CUDA card:

```bash
python teams/05-architecture/harness/preflight_growth.py --fixture data/preflight-8 --tokenizer artifacts/tokenizer_latest.json --byte-table artifacts/raw_table_P32.npz --out runs/cpu-check --device cpu --shape tiny --steps 2
```

For the eight-path engineering comparison, including three depth maps and ordinary
stop/resume checks on seven converted paths:

```bash
python teams/05-architecture/harness/check_native_growth_pipeline.py --repo . --work runs --out runs/native-eos-evidence --tokenizer artifacts/tokenizer_latest.json --byte-table artifacts/raw_table_P32.npz --data data/preflight-8 --prepared-shards
```

Run `verify_package.py` before using the bundle; it checks the sealed file hashes.
The scripts generate new arm directories under the extracted package. They do not
need a Git checkout, access to the original D: directory, or GitHub credentials.

<a id="original-experiment-preflight-before-scientific-training"></a>
### Before scientific training

1. Freeze the selected training pool, mixture, sequence/batch schedule and two seeds
   (1234 and 1235). Obtain approved full-set v2 clearance for the selected pool.
   Keep any supplementary MATH-enabled audit explicit and revision-pinned for
   selected AoPS-derived sources; do not wait for a v3 merge to use the approved baseline.
2. Resolve lineage-versus-continuation counting for the prescribed token budget.
   Record source, incremental and cumulative exposure in every result.
3. Complete quality-mode growth orchestration and the Team 7 lazy-state/DCP path.
   The smoke gate remains intact; these scripts do not bypass it.
4. Integrate @deepjyotisaha's routing window once its implementation exists. Persist the
   remaining completed-update count and sampling RNG; leave shared experts active.
5. Compare candidate depth maps and recovery/LR policies on real matched runs before
   selecting a recipe. The four-step probes do not select one.
6. Finish the two target growth recipes and eight-GPU feasibility tables using the
   revised provisional #906 specs. B3's 4.0% active ratio and FP32 memory limit remain
   deviations/constraints; production scale has not been decided.

No sustained training, Kaggle upload, PR modification or team message is part of
this preflight package.
