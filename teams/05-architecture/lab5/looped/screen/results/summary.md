Setup: dry run 2 model (16 experts, 8 layers, 512 wide, KAS V2 head, Muon/AdamW, wsd schedule over 1,221 steps), rows of 1024 tokens x 8 rows = 8,192 input positions per step, stopped at step 300 of 1,221 (`--stop-after 300`), seed 1234, fp32, Apple-silicon GPU (MPS, torch 2.15) with the mps patch (`mps_patch.diff`; sha256 of the diff body, header note excluded, aa4387febc00), same training file (sha 0ceb7c1e...) and the full held-out set (1,059 documents, sha 21c6e4b2...) in every arm.

**Label: early screen on a Mac GPU, below the 49M to 100M protocol: dry run 2's 176M-parameter shape (outside the 49M to 100M range), about 1.6M real tokens (5,285 per step x 300; protocol: 100M to 500M), one seed (1234; protocol: at least 2), 300 of 1,221 steps, rows of 1024, fp32, trainer in smoke mode, not bit-reproducible on MPS; proposed, to be tested to TSAI's protocol.**

| Arm | Steps done | Step-0 bpb | Step-300 bpb | vs R | vs AR | Train loss, last 50 | s/step (median) | Real tok/s | Peak memory (GB, MPS driver) |
|---|---|---|---|---|---|---|---|---|---|
| R | 300 | 2.1612 | 2.3822 | - | - | 6.5670 | 6.32 | 832 | 13.8 |
| AR | 300 | 2.1640 | 2.2435 | -0.1387 | - | 6.3271 | 6.51 | 810 | 14.3 |
| IM | 300 | 2.1640 | 2.2690 | -0.1131 | +0.0256 | 6.2579 | 11.04 | 476 | 17.3 |

Bits per byte = held-out NLL / UTF-8 bytes on the full held-out set (rows of 1024, so not comparable with the 2048-row numbers in #892). Step-0 bpb is the untrained model (the KAS head carries a unigram prior).

Reading: pooled held-out bpb at step 300 is above step 0 in all three arms (R 2.382 vs 2.161, AR 2.243 vs 2.164, IM 2.269 vs 2.164) because the training text is English only: for R the Indic mean rose from 1.62 to 2.28 while English fell from 3.19 to 2.07 and code from 4.14 to 3.67 (dry run 2 shows the same pattern). The pooled gaps therefore mostly measure drift on scripts the arms never trained on. Dry run 2's pooled bpb moved by up to 0.29 between consecutive evaluations (2.0653 to 2.3596, steps 850 to 900, `lab5/router_balance/dryrun2_report.md`), more than any gap here (AR -0.1387, IM -0.1131 against R, IM +0.0256 against AR). With one seed, clipping on all 300 steps and an early router collapse in every arm, no ranking is claimed.

Costs, measured on this Mac GPU and not transferable to a CUDA GPU: IM's step is 1.75 times R's (11.04 s against 6.32 s median), real tokens per second 476 against 832. Peak memory is the MPS driver total seen at a logged step (no true peak counter). Router: in all three arms the busiest expert in some layer holds about 50% of the picks by step 100 (from step 40 in R, from step 80 to 100 in AR and IM) and stays there to step 300 (the early collapse of #892). Gradient clipping at 1.0 applied on every one of the 300 steps in all three arms (median gradient norm 3.16 for R, 2.05 for AR, 2.05 for IM); dry run 2 clipped 222 of 1,221 steps (median 0.821), so this screen's optimisation differs from dry run 2's in a way not explained here (rows of 1024 is one candidate).

Per-slice bpb at step 300 (group means as the harness reports them):

| Arm | english | code | indic mean | three-group |
|---|---|---|---|---|
| R | 2.0717 | 3.6691 | 2.2785 | 2.6731 |
| AR | 2.0060 | 3.6346 | 2.1142 | 2.5850 |
| IM | 1.9882 | 3.6654 | 2.1504 | 2.6013 |
