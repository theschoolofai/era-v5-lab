Sourav Dhar · GitHub @sourav-dhar · Team 12 rotation, for Team 5

# Mac early screen: R, AR, IM (details)

**Proxy results, not a production claim. Not a recommendation for our model's design.** The summary and the reading are in `../README.md`; this file has the per-slice numbers, the telemetry and the steps to reproduce. The generated table file is `results/summary.md` (made by `build_summary.py` from `results/R.json`, `AR.json`, `IM.json`).

**Label: early screen on a Mac GPU, below the 49M to 100M protocol: dry run 2's 176M-parameter shape (outside the 49M to 100M range), about 1.6M real tokens (5,285 per step x 300; protocol: 100M to 500M), one seed (1234; protocol: at least 2), 300 of 1,221 steps, rows of 1024, fp32, trainer in smoke mode, not bit-reproducible on MPS; proposed, to be tested to TSAI's protocol.**

The trainer ran with `--smoke --smoke-steps 1221`, so it marks each run `SMOKE_NOT_A_QUALITY_RESULT`.

## Setup

Dry run 2 model (16 experts, 8 layers, 512 wide, KAS V2 head, Muon/AdamW, wsd schedule over 1,221 steps), rows of 1024 tokens x 8 rows = 8,192 input positions per step, stopped at step 300 of 1,221 (`--stop-after 300`), seed 1234, fp32, Apple-silicon GPU (MPS, torch 2.15) with the MPS patch, the same training file (sha256 `0ceb7c1e...`) and the full held-out set (1,059 documents, sha256 `21c6e4b2...`) in every arm. Bits per byte = held-out NLL / UTF-8 bytes on the full held-out set; rows of 1024, so not comparable with the 2048-row numbers in #892. Step-0 bpb is the untrained model (the KAS head carries a unigram prior).

## Per-slice bpb at step 300

Setup: as above; group means as the harness reports them (`groups/english_bpb`, `groups/code_bpb`, `groups/indic_mean_bpb`, `three_group_bpb`), one run per arm.

| Arm | english | code | indic mean | three-group |
|---|---|---|---|---|
| R | 2.0717 | 3.6691 | 2.2785 | 2.6731 |
| AR | 2.0060 | 3.6346 | 2.1142 | 2.5850 |
| IM | 1.9882 | 3.6654 | 2.1504 | 2.6013 |

Setup: as above; step 0 and step 300, R arm, from `results/R.json`.

| group | step 0 | step 300 |
|---|---|---|
| english | 3.1894 | 2.0717 |
| code | 4.1425 | 3.6691 |
| science | 3.0337 | 1.9590 |
| indic mean | 1.6240 | 2.2785 |

The training text is English only, so English and science fall and the Indic mean rises; the pooled number is a mixture of both movements. Dry run 2 shows the same pattern (`../../router_balance/dryrun2_report.md`: English -1.42, science -1.42, every Indic slice +0.18 to +0.58 between step 0 and step 1221).

## Noise and optimisation, against dry run 2

- **Noise.** Dry run 2's pooled bpb moved by up to 0.29 between consecutive evaluations (2.0653 at step 850, 2.3596 at step 900), more than every gap in the screen (AR -0.139 and IM -0.113 against R, IM +0.026 against AR). No noise figure exists for the screen itself: one seed.
- **Clipping.** Dry run 2 clipped 222 of 1,221 steps (median gradient norm 0.821). The screen clipped 300 of 300 steps in all three arms (median gradient norm 3.16 for R, 2.05 for AR and IM). The screen's optimisation therefore differs from dry run 2's in a way this note does not explain; rows of 1024 is one candidate.
- **Router.** In all three arms the busiest expert in some layer holds about 50% of the picks by step 100 (from step 40 in R, from step 80 to 100 in AR and IM) and stays there to step 300 (the early collapse of #892).
- **Fill.** 5,285 scored tokens per step on average, out of 8,192 input positions.

## Loop telemetry in IM

Setup: as above, IM arm only, from `results/IM.json` (`loop_gain_abs_mean_every_10`, `loop_exit_nll`).

- The gates opened: the mean absolute gain went from 0.0015 at step 10 to 0.046 at 50, 0.17 at 100, 0.36 at 200 and 0.49 at 300, so the zero-initialised gate opens within a few hundred steps under Muon here.
- Early-exit probe (mean next-token NLL on 8 held-out windows after 1, 2 and 3 passes): 6.603, 6.485, 6.418 at step 300.

Neither is a quality claim.

## Costs, measured on this Mac GPU (not transferable to a CUDA GPU)

Setup: as above; median seconds per step after warm-up, real tokens per second, and the MPS driver total seen at a logged step (no true peak counter); trainer wall time 38, 39 and 65 minutes for R, AR and IM.

| Arm | s/step (median) | real tok/s | MPS driver memory (GB) |
|---|---|---|---|
| R | 6.32 | 832 | 13.8 |
| AR | 6.51 | 810 | 14.3 |
| IM | 11.04 | 476 | 17.3 |

IM's step is 1.75 times R's.

## The MPS patch

`mps_patch.diff` is a local patch used only to run the screen on a Mac GPU; it is not proposed. It adds an mps device choice, mps cache release and synchronisation, a memory counter, a warn-only deterministic-algorithms setting and float32 buffers where mps has no float64. MPS is not bit-reproducible here (the KAS head's backward uses a non-deterministic accumulate on MPS, so a rerun can differ). The screen ran on the harness at `5efdecae` plus the looped patch plus the MPS patch; the four harness files are identical at `1712677c`, and the MPS patch applies on top of `harness_loop.patch` at `1712677c` (checked with `git apply --check`).

The sha256 recorded in the results files, `aa4387febc00...`, is that of the diff body without the header note; `awk "/^diff --git/{f=1} f" mps_patch.diff | shasum -a 256` reproduces it. The sha256 of the committed file, header included, is different (`43f22f48539c...`).

## Reproduce

In a scratch copy of `1712677c` (macOS with an MPS torch):

1. Apply `harness_loop.patch` and `screen/mps_patch.diff`.
2. Copy `arms/*.yaml` to `configs/arms/looped/`, `screen/configs/{r,ar,im}_s300.yaml` to `configs/arms/screen/` and `screen/configs/runtime_screen300.yaml` to `configs/`.
3. Build the training text with `screen/make_train_data.py` (it needs the sample-v0 shard and the frozen p1536 tokenizer, which are not in this repository; the training file's sha256 is `0ceb7c1e3734a02c076bf1d8c302e1bcedc3b624ea53559d2e7270b309d8f984`).
4. Run `bash screen/run_screen_arm.sh R|AR|IM <out> <train.jsonl> <tokenizer.json> <byte table.npz>` from the scratch root (trainer time was 38, 39 and 65 minutes for R, AR and IM).
5. Run `screen/build_results.py`, then `screen/build_summary.py` (usage in their docstrings).

The held-out file is `heldout_v1.jsonl` (1,059 documents, sha256 `21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb`).

The recorded sha256 of the config files are in `results/*.json`. They equal the committed files, except that the comments of `arms/ar_attn_res.yaml` and `arms/im_loop_middle.yaml` were edited after the runs (comment lines only; no key changed), so the recorded values of those two are those of the files as run.
