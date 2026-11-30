Sourav Dhar · GitHub @sourav-dhar · Team 12 rotation, for Team 5

# Looped transformers: a personal research note, not a proposal for the trainer

**Proxy results, not a production claim. Not a recommendation for our model's design.**

Personal research on looped transformers, kept as a note. I am a Team 12 rotation member; this is not Team 5's work, and I may have got things wrong, so please correct me.

## Terms (Team 5 lead, CAP 30 Nov 16:28 IST)

> A looped middle block is a separate question from design task 6, so it stays outside those four comparisons and outside #946. The block on main stays one stream. Your early screen can stay your note: off by default, labeled below the 49M to 100M protocol, and out of config v1. I am not taking it into the trainer.

- **Off by default:** with both new keys absent the patched harness equals the base commit bit for bit (live check, `tests/looped_switches_off_check.py`).
- **Below the protocol:** everything is a proxy or an early screen (the Mac screen: about 1.6M real tokens, one seed, 176M parameters, 300 of 1,221 steps).
- **Out of config v1 and not in the trainer:** nothing under `harness/`, `configs/` or `tests/` changes; the harness change is a text patch applied to a scratch copy; the arm files live here.

## In one minute

- The released Inkling 2 Mini declares 3 passes, so every other count is out of distribution; its loss is lowest at 3, and 1 pass costs +51.6% [49.3, 53.9].
- The variable-loop research model, trained for 1 to 5 passes, loses 3.5% [3.3, 3.8] at 1 pass and gains 0.1% at 4 or 5, so most of the released model's 1-pass penalty comes from running it off its trained count; a gap of about 2 points over English remains for Indic and code.
- NVFP4 and IQ4_NL differ by at most 0.0006 bpb pooled. Generation is close to linear in layer visits (41.9, 21.9 and 12.7 tok/s at 1, 3 and 6 passes); weights are shared, KV grows per pass.
- Part B: a patch adds four arms (AR, IM, IL, SM); 30 checks pass, 29 of 29 planted bugs are caught, and the Team 5 suite is unchanged (473 passed, 12 skipped, 485 collected).
- Mac early screen (176M parameters, about 1.6M real tokens, one seed, 300 steps): no ranking; IM's step costs 1.75 times R's.

## Part A: Inkling 2 Mini on a Mac

Setup: Apple M6 Mac, 32 GB, llama.cpp aa631e0 (Metal), ctx 2048, 180 held-out documents (15 slices, 532,013 scored bytes), one run per cell; bpb = total NLL in nats / (scored UTF-8 bytes x ln 2); point estimate [95% interval of a slice-stratified document bootstrap, 2,000 resamples, seed 0]. Not comparable with llama-perplexity or the Team 5 harness. The released file declares `loop.count = 3`, so every other count is out of distribution (OOD).

| passes | released IQ4_NL, bpb | variable-loop model, bpb |
|---|---|---|
| 1 | 0.7486 [0.7247, 0.7708] (OOD) | 0.5080 [0.4886, 0.5275] |
| 2 | 0.7040 [0.6794, 0.7258] (OOD) | 0.4983 [0.4793, 0.5177] |
| 3 | 0.4937 [0.4744, 0.5125] | 0.4908 [0.4719, 0.5100] |
| 4 | 0.5918 [0.5706, 0.6122] (OOD) | 0.4901 [0.4714, 0.5091] |
| 5 | 0.5652 [0.5436, 0.5856] (OOD) | 0.4901 [0.4713, 0.5090] |
| 6 | 0.5085 [0.4890, 0.5277] (OOD) | 0.4906 [0.4719, 0.5095] (outside its training range) |

The released model is best at its declared 3 passes. The variable-loop model, trained for 1 to 5 passes, loses only 3.5% [3.3, 3.8] at 1 pass, so most of the released model's 1-pass penalty comes from running it off its trained count. The same holds for the Indic and code gap: on the released model 1 pass costs 26% more on English, 48 to 68% on each Indic slice and 65% on code; on the variable-loop model, 1.8% on English and about 3 to 5% on Indic and code. A small excess over English remains (Indic +2.1 points [+1.6, +2.8], code +2.2 [+1.4, +3.0], relative; not resolved per byte). These are two checkpoints, so this does not measure what the loop is worth against a model trained without it. Per-slice tables, NVFP4, speed and memory: `inkling2_mini/README.md`.

## Part B: the loop in Team 5's harness (a patch)

Setup: dry run 2 shape (512 wide, 8 layers, 16 routed experts top-2 plus 1 shared, KAS head); parameters from `arithmetic/arm_arith.py`; the lab runs experts densely. All arms are off by default.

| arm | what it is | new keys (`model.`) | stored parameters | layer applications |
|---|---|---|---|---|
| R | dry run 2's model | none | 176,398,881 | 8 |
| AR | attention residuals, blocks of 2, no loop | `attn_res_block: 2` | 176,407,073 | 8 |
| IM | AR plus Inkling's loop over the middle half (core 2-5, 3 passes) | `attn_res_block: 2`, `layer_loop: {kind: inkling, start: 2, end: 6, passes: 3, gate_rank: 16}` | 176,939,553 | 16 |
| IL | the loop over the last half (core 4-7) | as IM with `start: 4, end: 8` | 176,939,553 | 16 |
| SM | SMELT: middle half repeated twice on R | `layer_loop: {kind: repeat, start: 2, end: 6, passes: 2}` | 176,398,881 | 12 |

- **Patch:** `harness_loop.patch` (4 files, +312/-10, base `1712677c`) applies to a scratch copy only; how, and the design choices, are in `PATCH.md`.
- **Checks:** `run_checks.sh` gives 30 passed, 50 subtests (CPU); the switches-off check is live (base and patched harness, fresh interpreters, bit for bit). `run_checks.sh --planted`: 29 of 29 planted bugs caught.
- **Suite:** `pytest teams/05-architecture` on this branch collects the same 485 tests as the base commit and gives 473 passed, 12 skipped; nothing of this folder is collected.
- **Limits:** the reference forward is a transcription of llama.cpp checked on a small model; Inkling's own layer internals are not ported; how Thinking Machines trained the gate is not known to me.

## Mac early screen (R, AR, IM)

Early screen on a Mac GPU, below the 49M to 100M protocol: dry run 2's 176M-parameter shape, about 1.6M real tokens (5,285 per step x 300), one seed (1234), 300 of 1,221 steps, rows of 1024, fp32, trainer in smoke mode, not bit-reproducible on MPS; proposed, to be tested to TSAI's protocol.

| Arm | step-0 bpb | step-300 bpb | English step 300 | Indic mean step 300 | s/step | real tok/s | MPS memory (GB) |
|---|---|---|---|---|---|---|---|
| R | 2.1612 | 2.3822 | 2.0717 | 2.2785 | 6.32 | 832 | 13.8 |
| AR | 2.1640 | 2.2435 | 2.0060 | 2.1142 | 6.51 | 810 | 14.3 |
| IM | 2.1640 | 2.2690 | 1.9882 | 2.1504 | 11.04 | 476 | 17.3 |

Pooled held-out bpb at step 300 is above step 0 in all three arms because the training text is English only: for R the Indic mean rose from 1.62 to 2.28 while English fell from 3.19 to 2.07 (dry run 2 shows the same pattern). Dry run 2's pooled bpb moved by up to 0.29 between consecutive evals (`lab5/router_balance/dryrun2_report.md`), more than any gap here (AR -0.139, IM -0.113 against R). With one seed, clipping on all 300 steps and an early router collapse in every arm, no ranking is claimed. Measured cost on this Mac: IM's step is 1.75 times R's (11.04 s against 6.32 s), 476 against 832 real tokens per second, 17.3 against 13.8 GB MPS driver memory. Telemetry and reproduce steps: `screen/README.md`.

Cost arithmetic for a protocol-size test is in `arithmetic/README.md`. It is arithmetic only: no values are proposed, no job is requested, and whether anything runs is TSAI's decision.

## What this does not show

- Anything about our model: Part A is a public model, the screen is 176M parameters for 300 steps, and nothing here is a recommendation for our design.
- That looping helps at the protocol's size, depth, width, expert count or data mix (8 layers against Inkling's 24, 16 experts against 128, one English shard).
- A ranking of R, AR and IM: one seed, 300 steps, clipping on every step, early router collapse.
- What the loop is worth: two checkpoints, no model trained without the loop; 180 short documents, one quantisation, no downstream tasks.
- That DSpark or any other draft helps (that is the G12 pull request, with its own limits).

## Data and licences

- **Licences.** `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/TML-d24-varloop-research` are Apache-2.0 (the ggml-org GGUF pages declare none of their own). Held-out text: ODC-By 1.0 (C4, FineWeb-2, OpenWebMath, peS2o) and MIT (The Vault), per `heldout_manifest.json` of `teams/05-architecture/heldout_v1`.
- **Contamination.** `heldout_v1` is held out from our course model, not from Inkling: its sources are public and may be in Inkling's training data. The numbers are about how loss moves with the pass count, not about absolute quality.
- **Held-out text is not in this folder;** only document ids and losses are.

## Sources

- Thinking Machines, release post: https://thinkingmachines.ai/news/inkling-2-mini/.
- Variable-loop model card: https://huggingface.co/thinkingmachines/TML-d24-varloop-research at revision `91a57fe2`.
- ggml-org GGUF pages (revisions in `inkling2_mini/results/files.json`): https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF at `0bdc5806` (the KL numbers I did not measure) and https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF at `7af7f5e1`.
- transformers 5.24.1 (PyPI), `models/inkling2_loop`, for the `_init_weights` reading in `PATCH.md`.
- SMELT: arXiv 2609.01343 (equations 8 and 9, used for arm SM).
- Attention Residuals, Kimi Team, arXiv 2603.15031, as cited by the Inkling post.

## Files

| folder or file | what it is |
|---|---|
| `PATCH.md`, `harness_loop.patch` | the harness change (base `1712677c`), how to apply it, design choices, checks |
| `arms/` | the four arm files (AR, IM, IL, SM); R is `dryrun2.yaml` |
| `tests/`, `run_checks.sh` | 30 checks (not collected by `pytest teams/05-architecture`) and the runner, which patches a scratch copy |
| `planted_bugs.py`, `planted_bugs_results.txt` | 29 planted bugs and which check caught each (`--planted` rewrites the results file) |
| `inkling2_mini/` | Part A: scripts, tools, numbers, commands, detailed tables |
| `screen/` | the Mac screen: scripts, configs, a local MPS patch (not proposed), numbers |
| `arithmetic/` | parameter arithmetic per arm; cost arithmetic (not proposed, not requested) |
