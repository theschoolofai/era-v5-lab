# Growth experiment preflight

**Historical frozen-run guide.** This describes its recorded experiment/package, not pending work or permission to run it on arbitrary current main. Use [REPRODUCTION_SCOPE.md](../REPRODUCTION_SCOPE.md) and [current results](../RESULTS.md). The notebook bytes and original experiment pins are unchanged.

This package runs bounded engineering checks through the existing G5 trainer and
Muon/AdamW implementations. It is not a scientific training launch or a selected
growth recipe. The original working growth checkout is unchanged.

## Pinned inputs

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

## Approved evaluation contract (G9 clarification, 28 Nov)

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

## Boundary decision

The user requested EOS retention on 28 Nov. Each document retains its original EOS
as a training target. The first input is BOS, followed by shifted content tokens;
later windows use the preceding content token. EOS has zero text bytes but receives
next-token loss and is included in the loss-target token count. Each document's EOS
is present once. No target crosses into another document. Positions restart per piece.

Training metrics separate content tokens and EOS targets. Evaluation still uses
the native text-only DocumentWindows path and original heldout UTF-8 denominator.
The shared Team 5/6 format note must record the same boundary decision before a
scientific comparison is frozen. Packing and TST are not enabled by this preflight.

## Environment

Use Python 3.10+ and an installed CUDA PyTorch build with native bf16 support.
The local GPU check used PyTorch 2.5.1, CUDA 12.1, RTX 3070 Laptop (8 GiB).
Do not substitute fp16 silently. Every new machine must run this preflight first.

Additional dependencies: numpy, PyYAML, tokenizers, pytest. Pyarrow is needed only
to rebuild the fixture from the downloaded ZIP. No remote dataset download is needed.

## Run from the extracted package root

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

## Before scientific training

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
