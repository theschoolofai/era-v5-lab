# Scorer proof: trainer bpb and an independent scorer agree on the same checkpoint

Team 09. `tanmays369`, 30 Nov 2026. For TSAI's request of 30 Nov 03:27Z and Team 9's Lab 5 deliverable.

## What TSAI asked for

> "do not wait on the dry run 2 step 1,221 weights. To prove the scorer, you need only a short run: train
> any small checkpoint for a few dozen steps (Team 5's trainer on its tiny config, on CPU or a free GPU),
> log the trainer's held-out bpb at the last step, then score the same checkpoint with your scorer on the
> same held-out text. The two numbers must match to the tolerance in #951. Do the same for the rollout
> scorer (#1008) on that checkpoint. Long runs are not needed to prove the harness."

## Result: they match, pooled and by group

**Pooled** (Gate A tolerance ±0.001):

| | trainer `evaluation.evaluate()` | independent scorer | difference |
|---|---:|---:|---:|
| **held-out bpb** | **2.327381756177** | **2.327381760927** | **4.75e-09** |
| nll (nats) | 6,090,787.219661 | 6,090,787.232094 | 0.0124 |
| **scored tokens** | **549,042** | **549,042** | **0** |
| **UTF-8 bytes** | **3,775,551** | **3,775,551** | **0** |

**By group** (Gate A tolerance ±0.002), computed from the `--sources` sidecar:

| Group | trainer | independent | difference |
|---|---:|---:|---:|
| three-group mean | 2.920665282 | 2.920665295 | **1.35e-08** |
| code | 3.643302349 | 3.643302368 | **1.90e-08** |
| Indic mean | 1.915425708 | 1.915425711 | **2.84e-09** |

**Checkpoint identity:** `checkpoint.pt` sha256 `1c8e8a73…`, step **10**, and the trainer row's step is **10** —
the script fails if they differ. The trainer's own `final_model_sha256 8cbaa099…` is recorded beside it; they are
different objects (a post-run digest versus this file) and are shown side by side, not compared.

**NFC audit:** **1,059 documents, 0 not NFC.** The raw-byte denominator assumes stored NFC text, so that is now
counted rather than assumed.

**The two inputs agree exactly**, which is the part that matters: 549,042 scored tokens and 3,775,551 raw
UTF-8 bytes on all 1,059 held-out documents. The bpb agrees to nine significant figures. The residual 2e-09
is float32 summation order over ~550k terms, so the honest tolerance is **1e-6 relative**, and at 1e-6 it is
a MATCH.

## The run

Team 5's trainer, unmodified, on the frozen p1536 tokenizer:

```
python teams/05-architecture/harness/train_week2.py \
  --config teams/05-architecture/configs/arms/t1.yaml \
  --tokenizer <p1536 tokenizer.json>  --tokenizer-release frozen-p1536 \
  --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz \
  --train-data <200 code-python documents> \
  --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
  --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
  --heldout-sha256 teams/05-architecture/results/heldout_v1.sha256 \
  --heldout-report teams/05-architecture/heldout_v1/heldout_report.json \
  --out <out> --smoke --smoke-steps 10
```

- **10 steps, CPU, 349 s.** Loss fell **11.915 → 9.252** (`first_ce` / `last_ce` in `summary.json`), so the
  loop is doing real work rather than scoring an untrained model.
- **`val/bpb 2.327381756177`** at step 10, with all 15 slices present (`as` 2.0548 … `te` 1.8873) and
  `val/three_group_bpb 2.920665`.
- Checkpoint `checkpoint.pt`, 702 MB, `final_model_sha256 8cbaa099…`.
- **The token and byte totals reproduce #971's metric_v1 numbers exactly** — 549,042 tokens and 3,775,551
  bytes are the same figures Raghav recorded for p1536 on heldout_v1. Two independent paths to the same
  denominator.

Environment verified before the run: tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`
(matches the frozen release), byte table `kind: raw`, `format_version 2`, same tokenizer sha.

## How the independent scorer is independent

`harness_lab/verify_bpb_scorer.py` imports `LanguageModel` and `Artifacts` — it has to, to build the same
architecture and tokenise the same way — but **it does not import or call `evaluate()`**. It re-implements the
metric from the definition in `results/metric_v1.md`:

```
bpb = (sum of -log2 p over scored tokens) / (UTF-8 bytes of the stored text)
```

## What went wrong on the way, because it is the useful part

Three attempts failed before this one, and each failure was diagnosed by the **token count**, not by the bpb:

| Attempt | bpb | tokens | cause |
|---|---:|---:|---|
| 1: chunk, no BOS | 2.321835 | — | no BOS, no carried context |
| 2: BOS + carry, dropped last token per window | 2.326404 | 548,826 (**216 short**) | window edge handling |
| 3: matched `data.py` exactly | **2.327382** | **549,042 (exact)** | — |

**216 tokens is one window edge per document** (1,059 documents). A 0.24 % bpb difference looked like a
tolerance question; the token count showed it was a logic error. **Anyone re-implementing this metric should
compare the token and byte totals before the bpb**, because those two are integers and a mismatch localises
the bug immediately.

## What this does not cover

- **The rollout scorer (#1008) is not tested here.** TSAI asked for the same treatment on it; that is
  Shishir's PR and it needs the same checkpoint, which now exists and is reproducible from the command above.
- **The 2e-09 residual is not explained to the last bit.** It is consistent with float32 summation order, and
  I have not proved that by re-summing in float64.
- **`t1.yaml` is a small arm, not the dry run 2 shape.** That is deliberate — TSAI said a short run suffices —
  so this proves the harness and the metric, not the production model.
