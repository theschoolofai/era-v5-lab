# Wide benchmark pass: results (G12, week 4)

**sarvam-1: Q8_0 loses nothing measurable; Q4_K_M loses 2.9 points on MMLU and 4.0 to 7.6 points on every Indic
reading task, Kannada worst.** The 200-item stand-in set showed no loss for either format (#643). For an Indic model
the evidence supports serving **Q8_0, not Q4_K_M**.

**Granite 3.0 3B-A800M (MoE) shows the same pattern in English:** Q8_0 −0.04 on MMLU (no loss), Q4_K_M −2.31
(p < 0.001), section 6. On all three models (with gemma-2-2b, below) Q4_K_M fails the proposal's MMLU test and Q8_0 passes everything.

**gemma-2-2b (base) loses less at Q4_K_M:** MMLU −1.46 (p < 0.001, so it still fails the proposal's p < 0.01 rule),
no Indic task significant at p < 0.01, Q8_0 within ±0.8 points of bf16 on all 12 tasks (section 7).

**sarvam-1 at Q6_K and Q5_K_M (section 10):** Q6_K passes the proposal (MMLU −0.01, no task at p < 0.01). Q5_K_M
fails on MMLU by the p < 0.01 rule (−0.70, p 0.002), a quarter of Q4_K_M's loss, and passes every Indic task.

**Granite Q5_K_M, scored with check 4 of the guard in warn mode (section 11, #857):** it passes (MMLU −0.24, p 0.41;
ARC-C +0.60, p 0.43). These numbers are labelled "check 4 warn mode" and kept out of the ship table.

**Check 3 (section 12, #998):** TSAI answered on 29 Nov that the check-3 limit stays 0.05 for every format. Granite's
Q6_K **fails check 3 (0.0784), not shipped**, and sarvam-1's Q3_K_M **fails check 3 (0.0862), not shipped**. Granite
Q6_K, quantized twice from one bf16 conversion as TSAI asked, gives two byte-identical files, both 0.0784, as on 26 Nov.
Section 12 shows where the gap sits; TSAI decides what follows.

Scope and sample sizes: [`../../docs/wide_benchmark_scope.md`](../../docs/wide_benchmark_scope.md). Approved job
requests: [`../../jobs/2026-11-22-wide-bench-sarvam1.md`](../../jobs/2026-11-22-wide-bench-sarvam1.md),
[`../../jobs/2026-11-22-wide-bench-granite30-3b.md`](../../jobs/2026-11-22-wide-bench-granite30-3b.md). The runs were
made on a member's own Kaggle quota, as the lab said on #714; section 5 lists where they differ from the requests.

## 1. sarvam-1: scores

`sarvamai/sarvam-1` @ `e9607337286d`, llama.cpp b11669 GGUF files (output layer Q8_0 in every quantized file),
llama-cpp-python 0.3.36 in-process on Kaggle 2 × Tesla T4, `n_ctx` 4,096 (no request truncated in any run), seed 42.
Accuracy in %; ARC-C is `acc_norm`, every other task `acc`. Chance is 25% on every task.

| Task | Items | Shots | bf16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|---:|---:|
| MMLU | 14,042 | 0 | 48.89 | 48.65 | 45.95 |
| ARC-C | 1,172 | 0 | 51.11 | 50.26 | 49.74 |
| Belebele Kannada | 900 | 5 | 57.67 | 57.11 | 50.11 |
| Belebele Hindi | 900 | 5 | 59.22 | 58.89 | 54.56 |
| Belebele Telugu | 900 | 5 | 52.22 | 52.22 | 47.22 |
| Belebele Tamil | 900 | 5 | 56.11 | 56.11 | 51.89 |
| Belebele Bengali | 900 | 5 | 51.22 | 50.00 | 47.22 |
| MILU Kannada (control) | 2,500 | 5 | 27.96 | 28.00 | 27.44 |
| MILU Hindi (control) | 2,500 | 5 | 29.96 | 29.68 | 28.96 |
| MILU Telugu (control) | 2,500 | 5 | 28.92 | 28.44 | 26.88 |
| MILU Tamil (control) | 2,500 | 5 | 29.24 | 29.44 | 27.08 |
| MILU Bengali (control) | 2,500 | 5 | 28.52 | 28.32 | 27.44 |

| | bf16 | Q8_0 | Q4_K_M | Q3_K_M |
|---|---:|---:|---:|---:|
| GGUF size | 5.05 GB | 2.69 GB | 1.58 GB | not scored (section 4) |
| Guard test (`test_llamacpp_lm.py`), prefix-cache diff | PASS, 0.0001 | PASS, 0.0093 | PASS, 0.0074 | **FAIL, 0.0862**: fails check 3, not shipped |
| Scoring time, all 12 tasks | 3.6 h | 1.4 h | 1.3 h (over three runs, each task counted once) | |

## 2. sarvam-1: each format against bf16 on the same items

Difference in points (format minus bf16), 95% CI from the paired variance, b = right in bf16 and wrong in the format,
c = the reverse, McNemar's exact test. Same statistics as `../eval_mini/paired.py`. Full table:
[`paired_sarvam-1.md`](paired_sarvam-1.md). **Bold**: p < 0.01.

| Task | Q8_0 | p | Q4_K_M | p |
|---|---|---:|---|---:|
| MMLU | −0.24 (−0.59 to +0.11) | 0.188 | **−2.94** (−3.58 to −2.30) | < 0.001 |
| ARC-C | −0.85 (−1.80 to +0.09) | 0.110 | −1.37 (−3.05 to +0.32) | 0.137 |
| Belebele Kannada | −0.56 (−1.55 to +0.44) | 0.383 | **−7.56** (−10.05 to −5.06) | < 0.001 |
| Belebele Hindi | −0.33 (−1.42 to +0.76) | 0.690 | **−4.67** (−7.13 to −2.20) | < 0.001 |
| Belebele Telugu | +0.00 (−1.31 to +1.31) | 1.000 | **−5.00** (−7.60 to −2.40) | < 0.001 |
| Belebele Tamil | +0.00 (−0.97 to +0.97) | 1.000 | **−4.22** (−6.59 to −1.85) | 0.001 |
| Belebele Bengali | −1.22 (−2.43 to −0.01) | 0.071 | **−4.00** (−6.45 to −1.55) | 0.002 |
| MILU Kannada (control) | +0.04 (−0.47 to +0.55) | 1.000 | −0.52 (−1.79 to +0.75) | 0.459 |
| MILU Hindi (control) | −0.28 (−0.86 to +0.30) | 0.419 | −1.00 (−2.35 to +0.35) | 0.162 |
| MILU Telugu (control) | −0.48 (−1.11 to +0.15) | 0.169 | **−2.04** (−3.40 to −0.68) | 0.004 |
| MILU Tamil (control) | +0.20 (−0.43 to +0.83) | 0.620 | **−2.16** (−3.54 to −0.78) | 0.003 |
| MILU Bengali (control) | −0.20 (−0.86 to +0.46) | 0.635 | −1.08 (−2.41 to +0.25) | 0.126 |

## 3. What it shows

- **Q8_0 is indistinguishable from bf16 on every task.** No p is under 0.07. On MMLU the interval is ±0.35 points, so
  a 1-point loss is ruled out, which the 200 to 570 item tasks of eval-mini could not do. Between 1.7% and 4.5% of
  items change answer, in both directions about equally.
- **Q4_K_M fails sarvam-1 under `docs/bitwidth_proposal.md`.** MMLU −2.94 sits just inside the −3 point limit, but the
  proposal also fails a task at McNemar p < 0.01, and MMLU's p is below 0.001 (2,117 of 14,042 items flip, 15%; OLMoE's
  Q4_K_M flipped 7.5%). ARC-C (−1.37, p 0.137) is inside its −2 limit.
- **Indic reading drops 1.4 to 2.6 times as many points as English.** The proposal sets no limit for Indic tasks; by
  the same p < 0.01 rule all five Belebele languages fail at Q4_K_M. Measured as the share of each task's margin
  above chance that Q4_K_M loses:

  | Task | bf16 above chance | Lost at Q4_K_M | Share lost |
  |---|---:|---:|---:|
  | ARC-C | 26.1 | 1.37 | 5% |
  | MMLU | 23.9 | 2.94 | 12% |
  | Belebele Hindi | 34.2 | 4.67 | 14% |
  | Belebele Tamil | 31.1 | 4.22 | 14% |
  | Belebele Bengali | 26.2 | 4.00 | 15% |
  | Belebele Telugu | 27.2 | 5.00 | 18% |
  | **Belebele Kannada** | 32.7 | **7.56** | **23%** |

- **Kannada drops most**, as week 3's KL and same-top-1 measures on Kannada text predicted (#643), now on a benchmark
  at p < 0.001. One model, one seed: read it as a measurement on sarvam-1, not a rule for every Indic model.
- **The 200-item stand-in set missed all of this.** On it, sarvam-1's Q4_K_M scored MMLU +2 against bf16 (#643).
- **MILU is a control, not evidence.** sarvam-1 scores 28 to 30% on it at bf16, 3 to 5 points above chance, so most of
  its flips are noise. Even so, Q4_K_M's Telugu and Tamil drops are significant and bring both close to chance.

## 4. Q3_K_M: not scored (guard test)

sarvam-1 Q3_K_M failed check 3 of `../eval_mini/test_llamacpp_lm.py` in two separate runs, with the same value both
times: scoring with the prefix cache moved a score by **0.0862 nats** against scoring from scratch (limit 0.05).
Checks 1 and 2 passed (log p(' Paris') −0.537 in scoring and in generation; off-by-one value −6.067), so the
shifted-logprob bug is not back. At 3 bits the cached and uncached computations differ more (bf16 0.0001, Q8_0
0.0093, Q4_K_M 0.0074). The guard was not loosened to get a number; Q3_K_M is reported as **fails check 3 (0.0862),
not shipped** (TSAI's answer on #998, 29 Nov: the limit does not change for any format, so no rerun at a higher limit
is planned; section 12). The ship decision does not depend on it: the proposal already drops Q3_K_M, and Q4_K_M already
fails.

## 5. Provenance and differences from the job requests

- **Compute:** the member's Kaggle quota (2 × Tesla T4 throughout), not a TSAI job, as the lab said on #714.
- **MILU capped at the first 2,500 items per language** (`--cap 2500`) to fit one member's 30 GPU-hour quota. MMLU
  (no subject has 2,500 items) and ARC-C run in full. lm_eval takes the first N items, so every format scored the
  same items.
- **Belebele added** (22 Nov), after bf16 scored MILU at 28 to 30%. Five 5-shot tasks of 900 items, as in G9's
  eval-mini v0. This changed `run_wide_gguf.py` from runner sha256 `46190a8ab3e9ba2f` to `66f9de0b6b168f49`; the
  change only adds the Belebele entries, so MMLU, ARC-C and MILU are scored the same way by both.
- **Which runner scored what.** bf16: MMLU, ARC-C and MILU by `46190a8a…`, Belebele by `66f9de0b…` (its
  `summary.json` shows the last pass's hash). Q8_0: all 12 by `66f9de0b…`. Q4_K_M: three runs, because an interactive
  session was lost after it finished: MMLU and ARC-C (run 1, `66f9de0b…`; run 2, `46190a8a…`, **byte-identical
  per-item results**), MILU (run 2), Belebele (run 3, `66f9de0b…`). Every run quantized the same 1,581,512,288-byte
  Q4_K_M file; its sha256 `21f41881…` matches #643 (job smoke, `../../jobs/evidence/2026-11-22-wide-bench-sarvam1/`).
- **Eval firewall:** per-item rows hold only task, doc_id, filter and the metric. No item text, prompt or answer was
  written anywhere.

## 6. Granite 3.0 3B-A800M (MoE)

`ibm-granite/granite-3.0-3b-a800m-base` @ `142d2c8e3f7f` (32 layers, 40 experts with top-8, router F32 in every file),
one committed Kaggle run (2 × Tesla T4, 23 Nov, runner `66f9de0b6b168f49`), full MMLU and ARC-C, no cap, nothing
truncated. English tasks only: Granite 3.0 is not trained on Indic languages. Full paired table:
[`paired_granite-3.0-3b-a800m.md`](paired_granite-3.0-3b-a800m.md).

| | bf16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| GGUF size | 6.75 GB | 3.59 GB | 2.08 GB |
| Guard test, prefix-cache diff | PASS, 0.0434 | PASS, 0.0097 | PASS, 0.0424 |
| Scoring time (MMLU + ARC-C) | 1.6 h | 0.5 h | 0.4 h |
| MMLU (14,042) | 47.46 | 47.41 | 45.15 |
| ARC-C (1,172) | 46.50 | 46.16 | 46.25 |

| Task | Q8_0 against bf16 | p | Q4_K_M against bf16 | p |
|---|---|---:|---|---:|
| MMLU | −0.04 (−0.40 to +0.31) | 0.844 | **−2.31** (−3.01 to −1.60) | < 0.001 |
| ARC-C | −0.34 (−1.23 to +0.54) | 0.572 | −0.26 (−1.87 to +1.36) | 0.836 |

- **Q8_0 is indistinguishable from bf16** (4.6% of MMLU items change answer, evenly in both directions).
- **Q4_K_M fails on MMLU by the proposal's p < 0.01 rule** (point estimate −2.31, inside the −3 limit). 18% of MMLU
  items change answer (sarvam-1: 15%, OLMoE: 7.5%), which fits week 3's finding that the 1B Granite sibling drifts
  more than OLMoE at Q4_K_M (KL 0.065 against 0.023). It loses 10% of its MMLU margin above chance (sarvam-1: 12%).
- **ARC-C does not move** at either format. With 1,172 items it cannot rule out a drop of about 2 points.
- **The guard margin on this MoE held:** prefix-cache diff 0.0434 (bf16), 0.0097 (Q8_0), 0.0424 (Q4_K_M), all under
  0.05, as the lab asked us to watch. Q3_K_M was left out of this run (sarvam-1 Q3_K_M failed the same check, section 4).
- **Q6_K and Q5_K_M (26 Nov): not scored, guard test.** Run with `../eval_wide.ipynb` on Kaggle 2 × T4 (MMLU and ARC-C,
  no cap), as assigned by the Team 12 lead. Checks 1 and 2 pass for both, so the shifted-logprob bug is not back.
  - **Q6_K fails check 3:** the prefix cache moves a score by **0.0784** nats (limit 0.05), above bf16's 0.0434 and
    Q4_K_M's 0.0424, so the margin above does not hold at Q6_K. It also fails check 4: the easy item's right answer
    scores −1.60 and a wrong one −1.53.
  - **Q5_K_M passes check 3 just under the limit (0.0498)** and fails check 4: right answer −1.84, a wrong one −1.84 at two
    decimals, and the wrong one is higher.
  - The guard was not loosened (as in section 4). Logs: `raw/granite-3.0-3b-a800m/logs/`.
  - Q5_K_M was scored on 29 Nov with check 4 in warn mode (#857): section 11. Q6_K is not scored: it fails check 3
    (0.0784), not shipped; its 29 Nov rebuild is in section 12.

## 7. gemma-2-2b (base)

`google/gemma-2-2b` @ `c5ebcd40d208`, same pipeline as sarvam-1 (llama.cpp b11669 GGUF files, llama-cpp-python 0.3.36
in-process, runner `66f9de0b6b168f49`, notebook `ed6d96a75919`), one committed Kaggle run per format (2 × Tesla T4,
24 and 25 Nov), all 12 tasks, MILU capped at 2,500 items per language as for sarvam-1, nothing truncated. Full paired
table: [`paired_gemma-2-2b.md`](paired_gemma-2-2b.md).

**Guard prompt.** Base gemma-2-2b ranks " Paris" 8th after "The capital of France is", so the guard test's checks 1
and 2 cannot run on the default prompt. These runs set `EVAL_GUARD_CONTEXT="The capital of France is the city of"`
(theschoolofai/era-v5-lab#789, open); the four checks and the 0.05 tolerance are unchanged.

| | bf16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| GGUF size | 5.24 GB | 2.78 GB | 1.85 GB |
| Guard test: log p(' Paris'), prefix-cache diff | PASS, −0.349, 0.0000 | PASS, −0.370, 0.0000 | PASS, −0.535, 0.0000 |
| Scoring time, all 12 tasks | 5.7 h | 3.1 h | 3.0 h |

Accuracy in % (ARC-C `acc_norm`, every other task `acc`), and each format against bf16 on the same items. **Bold**:
p < 0.01.

| Task | Items | bf16 | Q8_0 | Q4_K_M | Q8_0 against bf16 | p | Q4_K_M against bf16 | p |
|---|---:|---:|---:|---:|---|---:|---|---:|
| MMLU | 14,042 | 49.57 | 49.58 | 48.11 | +0.01 (−0.21 to +0.22) | 1.000 | **−1.46** (−2.00 to −0.92) | < 0.001 |
| ARC-C | 1,172 | 49.57 | 49.74 | 48.38 | +0.17 (−0.24 to +0.58) | 0.688 | −1.19 (−2.47 to +0.08) | 0.087 |
| Belebele Kannada | 900 | 40.89 | 41.22 | 38.56 | +0.33 (−0.56 to +1.23) | 0.629 | −2.33 (−4.97 to +0.30) | 0.099 |
| Belebele Hindi | 900 | 48.89 | 49.00 | 49.56 | +0.11 (−0.61 to +0.83) | 1.000 | +0.67 (−1.30 to +2.64) | 0.581 |
| Belebele Telugu | 900 | 38.78 | 38.78 | 38.56 | +0.00 (−0.97 to +0.97) | 1.000 | −0.22 (−2.65 to +2.20) | 0.928 |
| Belebele Tamil | 900 | 45.44 | 45.11 | 44.33 | −0.33 (−1.28 to +0.62) | 0.648 | −1.11 (−3.54 to +1.31) | 0.419 |
| Belebele Bengali | 900 | 46.89 | 46.11 | 44.89 | −0.78 (−1.99 to +0.43) | 0.281 | −2.00 (−4.52 to +0.52) | 0.142 |
| MILU Kannada (control) | 2,500 | 29.52 | 29.80 | 29.28 | +0.28 (−0.26 to +0.82) | 0.382 | −0.24 (−1.60 to +1.12) | 0.773 |
| MILU Hindi (control) | 2,500 | 30.48 | 30.28 | 30.24 | −0.20 (−0.84 to +0.44) | 0.625 | −0.24 (−1.61 to +1.13) | 0.775 |
| MILU Telugu (control) | 2,500 | 29.48 | 29.60 | 28.04 | +0.12 (−0.47 to +0.71) | 0.791 | −1.44 (−2.79 to −0.09) | 0.042 |
| MILU Tamil (control) | 2,500 | 30.04 | 29.84 | 28.84 | −0.20 (−0.76 to +0.36) | 0.576 | −1.20 (−2.58 to +0.18) | 0.100 |
| MILU Bengali (control) | 2,500 | 30.16 | 30.48 | 29.96 | +0.32 (−0.31 to +0.95) | 0.382 | −0.20 (−1.52 to +1.12) | 0.812 |

- **Q8_0 is indistinguishable from bf16 on every task** (no p under 0.28; 0.5% to 3.4% of items change answer). On
  MMLU the interval is ±0.2 points.
- **Q4_K_M fails gemma-2-2b on MMLU by the proposal's p < 0.01 rule**, though the point estimate (−1.46) is half of
  sarvam-1's and well inside the −3 limit. 10.6% of MMLU items change answer (sarvam-1 15%, Granite 18%). It loses 6%
  of its MMLU margin above chance (sarvam-1 12%, Granite 10%).
- **No Indic task drops significantly at p < 0.01.** Kannada and Bengali Belebele lose about 2 points (15% and 9% of
  their margin above chance), but with 900 items neither interval excludes zero. Unlike sarvam-1, gemma-2-2b's Indic
  reading at bf16 is 13.8 to 23.9 points above chance, against 26.2 to 34.2 for sarvam-1, so there is less to lose.
- **MILU is again only a control:** gemma-2-2b scores 29.5 to 30.5% at bf16. Q4_K_M's Telugu drop (p 0.042) is the
  only one under 0.05.

### gemma-2-2b at Q6_K and Q5_K_M (26 Nov)

Assigned by the Team 12 lead on 26 Nov. Same model and revision, runner (`66f9de0b…`), guard prompt
(`EVAL_GUARD_CONTEXT`), `CAP = 2500`, `n_ctx` 4,096, seed 42 and Kaggle 2 × Tesla T4 as the rows above; output layer
(the tied token embedding) Q8_0; nothing truncated. Run on a member's own Kaggle quota with `../eval_wide.ipynb`.

| | Q6_K | Q5_K_M |
|---|---:|---:|
| GGUF size | 2.29 GB | 2.07 GB |
| Guard test: log p(' Paris'), prefix-cache diff | PASS, −0.420, 0.0000 | PASS, −0.437, 0.0000 |
| Scoring time, all 12 tasks | 3.2 h | 3.2 h |

| Task | Items | bf16 | Q8_0 | Q6_K | Q5_K_M | Q4_K_M | Q6_K against bf16 | p | Q5_K_M against bf16 | p |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| MMLU | 14,042 | 49.57 | 49.58 | 49.46 | 49.66 | 48.11 | −0.11 (−0.40 to +0.18) | 0.472 | +0.09 (−0.29 to +0.46) | 0.682 |
| ARC-C | 1,172 | 49.57 | 49.74 | 50.34 | 49.06 | 48.38 | +0.77 (+0.04 to +1.50) | 0.064 | −0.51 (−1.49 to +0.46) | 0.392 |
| Belebele Kannada | 900 | 40.89 | 41.22 | 40.33 | 39.22 | 38.56 | −0.56 (−1.69 to +0.58) | 0.442 | −1.67 (−3.52 to +0.19) | 0.101 |
| Belebele Hindi | 900 | 48.89 | 49.00 | 48.89 | 48.44 | 49.56 | +0.00 (−1.19 to +1.19) | 1.000 | −0.44 (−1.95 to +1.06) | 0.665 |
| Belebele Telugu | 900 | 38.78 | 38.78 | 38.67 | 38.11 | 38.56 | −0.11 (−1.28 to +1.06) | 1.000 | −0.67 (−2.44 to +1.10) | 0.539 |
| Belebele Tamil | 900 | 45.44 | 45.11 | 45.78 | 44.44 | 44.33 | +0.33 (−0.80 to +1.46) | 0.701 | −1.00 (−2.67 to +0.67) | 0.298 |
| Belebele Bengali | 900 | 46.89 | 46.11 | 47.33 | 45.44 | 44.89 | +0.44 (−0.93 to +1.82) | 0.636 | −1.44 (−3.35 to +0.46) | 0.171 |
| MILU Kannada (control) | 2,500 | 29.52 | 29.80 | 29.24 | 30.28 | 29.28 | −0.28 (−1.10 to +0.54) | 0.566 | +0.76 (−0.30 to +1.82) | 0.183 |
| MILU Hindi (control) | 2,500 | 30.48 | 30.28 | 30.60 | 30.92 | 30.24 | +0.12 (−0.63 to +0.87) | 0.834 | +0.44 (−0.54 to +1.42) | 0.425 |
| MILU Telugu (control) | 2,500 | 29.48 | 29.60 | 29.60 | 28.80 | 28.04 | +0.12 (−0.73 to +0.97) | 0.853 | −0.68 (−1.73 to +0.37) | 0.234 |
| MILU Tamil (control) | 2,500 | 30.04 | 29.84 | 29.84 | 29.44 | 28.84 | −0.20 (−1.00 to +0.60) | 0.694 | −0.60 (−1.62 to +0.42) | 0.284 |
| MILU Bengali (control) | 2,500 | 30.16 | 30.48 | 30.88 | 29.84 | 29.96 | +0.72 (−0.10 to +1.54) | 0.105 | −0.32 (−1.35 to +0.71) | 0.594 |

- **Both pass the proposal:** no task is under p 0.01 at either format, and no drop comes near a limit. MMLU moves
  −0.11 (Q6_K) and +0.09 (Q5_K_M), against Q4_K_M's −1.46.
- **Q5_K_M passes on gemma-2-2b.** Its largest drop is Belebele Kannada −1.67 (p 0.101); the lowest p at either format
  is Q6_K's ARC-C gain (+0.77, p 0.064).
- Q6_K is 82% and Q5_K_M 74% of Q8_0's size (2.29 and 2.07 against 2.78 GB). Logs: `raw/gemma-2-2b/logs/`.

## 8. All three models together

| Model | Format | MMLU against bf16 | Indic (Belebele, 5 languages) | Under the proposal |
|---|---|---|---|---|
| sarvam-1 (dense, Indic) | Q8_0 | −0.24, p 0.19 | −1.22 to +0.00, all p ≥ 0.07 | pass |
| sarvam-1 | Q6_K | −0.01, p 1.00 | −1.78 to −0.11, all p ≥ 0.029 | pass |
| sarvam-1 | Q5_K_M | −0.70, p 0.002 | −1.89 to +0.89, all p ≥ 0.057 | fail (MMLU) |
| sarvam-1 | Q4_K_M | −2.94, p < 0.001 | −4.00 to −7.56, all p ≤ 0.002 | fail |
| sarvam-1 | Q3_K_M | not scored | not run | fails check 3 (0.0862), not shipped (section 4) |
| Granite 3.0 3B-A800M (MoE, English) | Q8_0 | −0.04, p 0.84 | not run | pass |
| Granite 3.0 3B-A800M | Q6_K | not scored | not run | fails check 3 (0.0784), not shipped (section 12) |
| Granite 3.0 3B-A800M | Q5_K_M (check 4 warn mode, section 11) | −0.24, p 0.41 | not run | pass, outside the ship table |
| Granite 3.0 3B-A800M | Q4_K_M | −2.31, p < 0.001 | not run | fail |
| gemma-2-2b (dense, multilingual) | Q8_0 | +0.01, p 1.00 | −0.78 to +0.33, all p ≥ 0.28 | pass |
| gemma-2-2b | Q6_K | −0.11, p 0.47 | −0.56 to +0.44, all p ≥ 0.44 | pass |
| gemma-2-2b | Q5_K_M | +0.09, p 0.68 | −1.67 to −0.44, all p ≥ 0.10 | pass |
| gemma-2-2b | Q4_K_M | −1.46, p < 0.001 | −2.33 to +0.67, all p ≥ 0.099 | fail (MMLU) |

On all three models Q4_K_M's MMLU loss is real once the benchmark has enough items, and Q8_0's is not measurable. On
the Indic model the Indic tasks lose the most; on gemma-2-2b, a general model with weaker Indic reading, they do not
drop significantly.

## 9. Files and rerun

| Path | What |
|---|---|
| `raw/<model>/<format>/<task>.samples.jsonl` | per-item results (task, doc_id, filter, metric) |
| `raw/<model>/<format>/summary*.json` | run metadata and one record per task (sarvam-1 Q4_K_M: one file per run) |
| `raw/sarvam-1/logs/` | guard-test and quantize logs of the sarvam-1 Q6_K / Q5_K_M run (section 10) |
| [`paired_sarvam-1.md`](paired_sarvam-1.md), [`paired_granite-3.0-3b-a800m.md`](paired_granite-3.0-3b-a800m.md), [`paired_gemma-2-2b.md`](paired_gemma-2-2b.md) | the paired tables, written by `../paired.py` |
| `raw/granite-3.0-3b-a800m/q6k_check3/` | the Q6_K check-3 rebuild (section 12): results, per-position files, logs, notebook and its two source scripts |
| `raw/<model>/check4warn_*` | a check 4 warn-mode rerun (#857): `environment.json`, `scores_long.csv` (with the `guard` label and `ship_table` flag) and `reproduction.json` (the rerun's files against the committed ones, by `../reproduce.py`) |

Rebuild a paired table, from this folder: `python ../paired.py raw/sarvam-1 --base bf16 --out paired_sarvam-1.md`
(Granite: `raw/granite-3.0-3b-a800m`; gemma-2-2b: `raw/gemma-2-2b`). Rerun a format: `../eval_wide.ipynb` on Kaggle, `CAP = 2500`, the model and revision above, and `TASKS` for
a subset.

Rebuild a `check4warn_reproduction.json` (section 11 here, section 7 of the Llama file) from the rerun's Kaggle
output, from this folder: `python ../reproduce.py --this <output>/eval_mini_out/runs_<formats>_full --committed
raw/<model> --formats <formats> --what "<the file's own what string>" --out raw/<model>/check4warn_reproduction.json`.
It records the sha256 of both files for each format and task; where they agree, the committed file is the rerun's file
byte for byte. `paired.py --out` does not write the warn-mode footnote of `paired_granite-3.0-3b-a800m.md` and
`paired_llama-3.2-1b-instruct.md`; add it back after a rebuild.

## 10. sarvam-1: Q6_K and Q5_K_M (26 Nov)

Assigned by the Team 12 lead on 26 Nov. Same model and revision, llama.cpp b11669 GGUF files (output layer Q8_0),
llama-cpp-python 0.3.36 in-process on Kaggle 2 × Tesla T4, `n_ctx` 4,096 (no request truncated), seed 42,
`CAP = 2500`, runner `run_wide_gguf.py` `66f9de0b…` (as Q8_0; bf16's MMLU, ARC-C and MILU were scored by `46190a8a…`,
which scores them the same way, section 5). Run on a member's own Kaggle quota with `../eval_wide.ipynb`. Accuracy
in %; the other columns are from section 1.

| Task | Items | Shots | bf16 | Q8_0 | Q6_K | Q5_K_M | Q4_K_M |
|---|---:|---:|---:|---:|---:|---:|---:|
| MMLU | 14,042 | 0 | 48.89 | 48.65 | 48.88 | 48.19 | 45.95 |
| ARC-C | 1,172 | 0 | 51.11 | 50.26 | 51.45 | 50.34 | 49.74 |
| Belebele Kannada | 900 | 5 | 57.67 | 57.11 | 57.56 | 56.67 | 50.11 |
| Belebele Hindi | 900 | 5 | 59.22 | 58.89 | 58.56 | 57.33 | 54.56 |
| Belebele Telugu | 900 | 5 | 52.22 | 52.22 | 51.67 | 53.11 | 47.22 |
| Belebele Tamil | 900 | 5 | 56.11 | 56.11 | 55.78 | 55.44 | 51.89 |
| Belebele Bengali | 900 | 5 | 51.22 | 50.00 | 49.44 | 49.67 | 47.22 |
| MILU Kannada (control) | 2,500 | 5 | 27.96 | 28.00 | 28.48 | 27.16 | 27.44 |
| MILU Hindi (control) | 2,500 | 5 | 29.96 | 29.68 | 29.76 | 29.56 | 28.96 |
| MILU Telugu (control) | 2,500 | 5 | 28.92 | 28.44 | 27.88 | 27.72 | 26.88 |
| MILU Tamil (control) | 2,500 | 5 | 29.24 | 29.44 | 28.76 | 29.00 | 27.08 |
| MILU Bengali (control) | 2,500 | 5 | 28.52 | 28.32 | 28.84 | 27.92 | 27.44 |

| | Q6_K | Q5_K_M |
|---|---:|---:|
| GGUF size | 2.11 GB | 1.84 GB |
| Guard test (`test_llamacpp_lm.py`), prefix-cache diff | PASS, 0.0232 | PASS, 0.0347 |
| Scoring time, all 12 tasks | 1.5 h | 1.4 h |

Against bf16 on the same items (statistics as in section 2; full table in [`paired_sarvam-1.md`](paired_sarvam-1.md)).
**Bold**: p < 0.01.

| Task | Q6_K | p | Q5_K_M | p |
|---|---|---:|---|---:|
| MMLU | −0.01 (−0.38 to +0.36) | 1.000 | **−0.70** (−1.14 to −0.25) | 0.002 |
| ARC-C | +0.34 (−0.69 to +1.37) | 0.627 | −0.77 (−1.96 to +0.43) | 0.262 |
| Belebele Kannada | −0.11 (−1.40 to +1.18) | 1.000 | −1.00 (−2.98 to +0.98) | 0.380 |
| Belebele Hindi | −0.67 (−1.86 to +0.53) | 0.362 | −1.89 (−3.72 to −0.06) | 0.057 |
| Belebele Telugu | −0.56 (−1.92 to +0.80) | 0.522 | +0.89 (−1.08 to +2.86) | 0.440 |
| Belebele Tamil | −0.33 (−1.62 to +0.95) | 0.736 | −0.67 (−2.61 to +1.28) | 0.576 |
| Belebele Bengali | −1.78 (−3.28 to −0.27) | 0.029 | −1.56 (−3.35 to +0.24) | 0.114 |
| MILU Kannada (control) | +0.52 (−0.24 to +1.28) | 0.213 | −0.80 (−1.75 to +0.15) | 0.118 |
| MILU Hindi (control) | −0.20 (−1.03 to +0.63) | 0.704 | −0.40 (−1.31 to +0.51) | 0.440 |
| MILU Telugu (control) | −1.04 (−1.85 to −0.23) | 0.015 | −1.20 (−2.22 to −0.18) | 0.026 |
| MILU Tamil (control) | −0.48 (−1.32 to +0.36) | 0.307 | −0.24 (−1.25 to +0.77) | 0.698 |
| MILU Bengali (control) | +0.32 (−0.49 to +1.13) | 0.501 | −0.60 (−1.56 to +0.36) | 0.255 |

- **Q6_K passes the proposal.** MMLU does not move (−0.01, p 1.000). Two tasks are under 0.05 and none under 0.01:
  Belebele Bengali −1.78 (p 0.029; Q8_0 also loses 1.22 there, p 0.071) and MILU Telugu −1.04 (p 0.015).
- **Q5_K_M fails on MMLU by the p < 0.01 rule:** −0.70 (−1.14 to −0.25), p 0.002, well inside the −3 point limit and
  a quarter of Q4_K_M's −2.94. Every other task has p ≥ 0.026, so it passes the Indic tasks.
- On MMLU the loss grows Q8_0 −0.24, Q6_K −0.01, Q5_K_M −0.70, Q4_K_M −2.94; on the five Belebele languages the
  worst drop is Q8_0 −1.22, Q6_K −1.78, Q5_K_M −1.89, Q4_K_M −7.56. Q6_K is 78% of Q8_0's size (2.11 against 2.69 GB).
- One model and one seed, as in section 3.

## 11. Granite 3.0 3B-A800M: Q5_K_M with check 4 of the guard in warn mode (29 Nov, #857)

TSAI approved #857 (a check-4 miss can be a warning for quantized files; checks 1 and 2 stay strict; every result
scored under it says so and stays out of the ship table). The Team 12 lead asked for the same setting on every format
of a model, and for Llama first (`RESULTS_llama-3.2-1b-instruct.md`, section 7). Same model, revision, runner
(`66f9de0b6b168f49`), full MMLU and ARC-C (no cap, nothing truncated), `n_ctx` 4,096, seed 42 and output layer as
section 6. The notebook is `../eval_wide.ipynb` (version b8a11b4740b1) with `GUARD = {"EVAL_GUARD_CHECK4": "warn"}`
([`raw/granite-3.0-3b-a800m/eval_wide_granite30_3b_check4warn.ipynb`](raw/granite-3.0-3b-a800m/eval_wide_granite30_3b_check4warn.ipynb)),
run on a member's own Kaggle quota on **2 × Tesla T4**. bf16, Q8_0, Q4_K_M and Q5_K_M were all scored under that
setting. Q6_K was not run: it also misses check 3 (0.0784 against the 0.05 limit, section 6), and warn mode covers
check 4 only. #857 also added a check-3 limit option (`EVAL_GUARD_CACHE_TOL=0.10`); TSAI answered on #998 (29 Nov) that
the limit does not change for any format, so it is not used. Granite Q6_K (0.0784) and sarvam-1 Q3_K_M (0.0862) are
shown as "fails check 3, not shipped"; section 12 has the Q6_K rebuild.

| Task | Items | Shots | bf16 | Q5_K_M (check 4 warn mode) |
|---|---:|---:|---:|---:|
| MMLU | 14,042 | 0 | 47.46 | 47.22 |
| ARC-C | 1,172 | 0 | 46.50 | 47.10 |

| | Q5_K_M |
|---|---:|
| GGUF size | 2.43 GB (36% of bf16, 67% of Q8_0) |
| Guard test (`test_llamacpp_lm.py`) | checks 1 to 3 PASS (prefix-cache diff 0.0498); check 4 **warning**: right answer −1.84, a wrong one −1.84 at two decimals (the wrong one higher), as on 26 Nov |
| Scoring time, 2 tasks | 26 min |

Q5_K_M (check 4 warn mode) against bf16 on the same items (statistics as in section 2; full table in
[`paired_granite-3.0-3b-a800m.md`](paired_granite-3.0-3b-a800m.md)):

| Task | Q5_K_M (check 4 warn mode) | p | b / c |
|---|---|---:|---:|
| MMLU | −0.24 (−0.77 to +0.30) | 0.406 | 758 / 725 |
| ARC-C | +0.60 (−0.69 to +1.88) | 0.435 | 26 / 33 |

- **Q5_K_M passes on Granite under `docs/bitwidth_proposal.md`:** no task near the p < 0.01 rule, and the MMLU interval
  (−0.77 to +0.30) is far from the −3 limit. 10.6% of MMLU items change answer (Q8_0 4.6%, Q4_K_M 18.3%), evenly
  in both directions.
  It loses 1% of bf16's MMLU margin above chance (Q4_K_M: 10%). Q5_K_M now passes on two models (gemma-2-2b and,
  in warn mode, Granite) and fails MMLU on two (sarvam-1; Llama-3.2-1B-Instruct in warn mode).
- **The setting changes nothing for formats that pass check 4.** bf16, Q8_0 and Q4_K_M, scored again under it, give
  the same answer on every item as section 6's files: 14,042 and 1,172 of 14,042 and 1,172 for each format, and each
  rerun file has the same sha256 as the committed one
  ([`raw/granite-3.0-3b-a800m/check4warn_reproduction.json`](raw/granite-3.0-3b-a800m/check4warn_reproduction.json),
  rebuilt with `../reproduce.py`, section 9). Those three reruns are labelled "check 4 warn mode" in
  `check4warn_scores_long.csv` and are not used in any table; section 6's default-scored files stay the record.
- **The check-3 values are the same as before:** 0.0434 (bf16), 0.0097 (Q8_0), 0.0424 (Q4_K_M) and 0.0498 (Q5_K_M),
  as section 6 reports for 23 Nov and the 26 Nov Q5_K_M log shows (`raw/granite-3.0-3b-a800m/logs/`
  `test_llamacpp_lm_Q5_K_M.log`), so on the same hardware they do not look like run-to-run noise.
- **Labels:** every Q5_K_M number above and in the paired table was scored with check 4 in warn mode and is kept out of
  the ship table (`raw/granite-3.0-3b-a800m/Q5_K_M/guard.json`; `ship_table` False in `check4warn_scores_long.csv`).
- One model, one seed and one runtime, as in section 3. English only.
- Files: `raw/granite-3.0-3b-a800m/Q5_K_M/` (per-item rows, `summary.json` and `guard.json`, no item text); in
  `raw/granite-3.0-3b-a800m/logs/`, the four guard logs of this run (`*_check4warn.log`) and its Q5_K_M quantize log;
  `check4warn_environment.json`, `check4warn_scores_long.csv` and `check4warn_reproduction.json` beside them.

## 12. Granite Q6_K rebuilt, check 3 rerun, and where the gap is (29 Nov, TSAI's answer on #998)

**What TSAI asked** (comment on #998, 29 Nov 09:16 UTC). The check-3 limit does not change: `EVAL_GUARD_CACHE_TOL` stays
at its value for every format, and a limit is not raised after a result misses it, and never for one or two formats only.
The reason given: Granite Q6_K misses check 3 (0.0784) while Q5_K_M (0.0498) and Q4_K_M (0.0424) pass, and a format with
more bits should not have a larger cache gap, which points to the run or the build. To do: (1) Granite Q6_K and
sarvam-1 Q3_K_M stay out of the ship table; (2) rebuild Granite Q6_K once from the same base revision and run check 3
again, recording both values and the build hashes; (3) if it still misses, report the check-3 gap per layer or per
position; then TSAI decides; (4) show both formats as "fails check 3, not shipped", with the number.

**What was run.** Guard test only, no benchmark scored and none downloaded (`environment.json`, `no_benchmark_items`:
no dataset cache before or after, no scoring script run). Same model and revision as sections 6 and 11
(`ibm-granite/granite-3.0-3b-a800m-base` @ `142d2c8e`), llama.cpp b11669 (commit `620d2225`), llama-cpp-python 0.3.36
with CUDA, Kaggle 2 × Tesla T4 on a member's own quota (about 42 minutes). The bf16 GGUF was converted once from that
revision; every quantized file has the output layer at Q8_0, as in the earlier runs. Q6_K was then quantized **twice
from that one bf16 file** (the "rebuild"), and Q5_K_M and Q4_K_M once. The guard test `../eval_mini/test_llamacpp_lm.py`
is unchanged (`n_ctx` 512, seed 42, check-3 limit 0.05), with the one setting of section 11, `EVAL_GUARD_CHECK4=warn`.
After each guard test, `src/check3_diag.py` repeats the guard's check 3 with the same four requests and splits the
number by position; it also repeats each pass once more (the noise floor) and runs once more on the CPU
(`n_gpu_layers=0`) as a control. The notebook is `eval_wide_granite30_3b_q6k_check3.ipynb` (the shared cells of
`../eval_wide.ipynb` version b8a11b4740b1, unchanged, plus the diagnostic); `src/build_notebook.py` builds it.

| File (Granite 3.0 3B-A800M) | sha256 (first 12) | Size (bytes) | Check 3 (limit 0.05) | Check 4 (warn mode) | CPU control, check-3 quantity |
|---|---|---:|---|---|---:|
| bf16 | `9b0633e5e551` | 6,754,445,120 | pass, 0.0434 | passes | 0.0000 |
| Q6_K, build 1 | `0b02856a0dd9` | 2,794,563,392 | **fails, 0.0784** | warning: right −1.60, a wrong one −1.53 | 0.266 |
| Q6_K, build 2 (same bf16 file) | `0b02856a0dd9` | 2,794,563,392 | **fails, 0.0784** | the same warning | 0.266 |
| Q5_K_M | `c98dc33156ce` | 2,425,235,264 | pass, 0.0498 | warning: right −1.84, a wrong one −1.84 | 0.173 |
| Q4_K_M | `7a401a2e5bbf` | 2,077,632,320 | pass, 0.0424 | passes | 0.411 |

Full hashes are in `check3_results.json`. The two Q6_K files have the same sha256 (`0b02856a0dd9…`), so the second
quantization is byte-identical to the first.

- **Rebuilding did not change the result.** Both Q6_K builds fail at 0.0784, the value of 26 Nov. The other three give
  the values of 23 and 26 Nov to four decimals (bf16 0.0434, Q5_K_M 0.0498, Q4_K_M 0.0424). The 26 Nov runs recorded no
  GGUF sha256, so the two builds of this run are the "both build hashes" TSAI asked for, and nobody should read them as
  matching the 26 Nov file byte for byte; that was not checked.
- **What ties this run to 26 Nov.** The 26 Nov `raw/granite-3.0-3b-a800m/logs/quantize_Q6_K.log` matches this run's
  `q6k_check3/logs/quantize_Q6_K.log` line for line except the two timing lines (quantize time 79651.10 ms against
  66179.40 ms, and the total), and the Q5_K_M logs match the same way (131727.67 ms against 130405.53 ms); so do the bf16
  size (6,754,445,120 bytes, the same in `check4warn_environment.json`) and the Q5_K_M and Q4_K_M sizes. The 26 Nov file
  came from its own conversion in another Kaggle session and also gave 0.0784, which is the closest thing to an
  independent rebuild; it is not a hash match.
- **The gap is deterministic.** Repeating the cached pass and repeating the fresh pass each give exactly the same
  numbers (largest difference 0.0 in all ten runs), so the gap is not run-to-run noise.

**TSAI's reading on #998 (29 Nov, 18:21 UTC).** The per-position file (`check3_positions_all.csv`) shows that the worst position is the same one for Q6_K and Q5_K_M and close to bf16's, so the gap looks like a run or cache effect at one position. Q5_K_M's 0.0498 is 0.0002 under the 0.05 limit and Q6_K's 0.0784 is above it; the limit is unchanged, and TSAI decides the next step. In the file (GPU): Q6_K's and Q5_K_M's largest row difference is at request 3, row 19 (0.0784 and 0.0498). bf16's is one row earlier, in request 1: row 18, 0.0477 (a reused row). Check 3 sums a request's continuation rows, and row 19 moves the other way by 0.0043, so bf16's check 3 is 0.0434. At request 3, row 19, bf16 differs by 0.0139.

**Reading the numbers.** The guard has four requests: the same question with four answers, numbered from 0 here
(request 0 = the first answer, request 3 = the fourth). Check 3 is the largest, over the four requests, of
|score with the prefix cache − score from scratch|, where a score sums the continuation (answer) tokens' log-probabilities.
In the cached pass, requests 1 to 3 reuse the first 19 cache rows of the request before and evaluate only the last two
or three tokens (never one); the fresh pass evaluates each request whole. A position is a row of the model's output:
row p scores token p+1, so "position 19" is the row that scores the second continuation token (continuation index 1).
`check3_positions_all.csv` has one row per scored row, context rows included, 84 per file and mode.

**Where the gap is (GPU, per request).**

| Request | bf16 | Q6_K | Q5_K_M | Q4_K_M |
|---|---:|---:|---:|---:|
| 0 (scored first, nothing reused) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 1 | **0.0434** | 0.0035 | 0.0027 | **0.0424** |
| 2 | 0.0037 | 0.0058 | 0.0047 | 0.0082 |
| 3 | 0.0185 | **0.0784** | **0.0498** | 0.0212 |
| Check 3 (largest) | 0.0434 | 0.0784 | 0.0498 | 0.0424 |

- **Q6_K's and Q5_K_M's maxima are at the same place:** request 3, position 19 (token id 3876), 0.0784 and 0.0498. For
  Q6_K the cached log-probability there is −0.2457 against −0.1672 from scratch; for Q5_K_M −0.2695 against −0.3192. The
  signs differ, so it is not one direction. The first continuation token of that request (position 18, a reused row) is
  identical in both passes for both files. bf16's and Q4_K_M's maxima are on request 1 instead (0.0434 and 0.0424;
  bf16's largest single position there is 18, Q4_K_M's 19).
- **For the quantized files the difference is on the continuation tokens only.** On the GPU, context positions differ by
  0.0 exactly for Q6_K, Q5_K_M and Q4_K_M, and so does every reused row; all non-zero differences are in rows the cached
  pass recomputed (position 19 and later). bf16 on the GPU also differs on context positions (up to 0.129).
- The top-1 token is the same at every position, cached against fresh, in all four GPU files. The largest difference
  of a single vocabulary entry in any row is larger than the continuation tokens' (0.74 for Q6_K, 0.59 for Q5_K_M),
  but the guard scores only the continuation tokens.
- **The gap does not follow the bits, as TSAI said, but with four requests the check is the maximum of four numbers.**
  On request 3, Q6_K is the largest of the four files; on request 1 it is one of the two smallest (0.0035, with
  Q5_K_M's 0.0027), while Q4_K_M's 0.0424 and bf16's 0.0434 come from request 1.

**CPU control (`n_gpu_layers=0`, same files).** bf16 gives 0.0000 exactly: cached and fresh are the same at every
position (to the six decimals the files keep). All three quantized files differ much more than on the GPU: Q6_K 0.266,
Q5_K_M 0.173, Q4_K_M 0.411 (the same for both Q6_K builds). The order is again not by bits (Q5_K_M lowest). On the CPU
the largest continuation gap is at row 18 (a reused row, computed in request 0's 24-token batch against the fresh
21 to 22-token batch), and context rows differ too: 51 to 54 of the 57 reused rows per quantized file are non-zero
(largest 0.14, 0.20 and 0.48 for Q6_K, Q5_K_M, Q4_K_M). The top-1 token changes at 3 positions for Q6_K (row 18 of
requests 1 to 3, the first answer token), at 2 for Q4_K_M (context row 6 of requests 1 and 2), and at none for Q5_K_M.

**Reading, with the limits of what was measured.**

- Rebuilding gives two identical files and the same value as 26 Nov, and the repeated passes give no noise, so the miss
  does not look like a one-off or a bad build; it looks like a property of this file with this runtime on this hardware.
- The gap is a cached-against-fresh difference on the continuation tokens. On the GPU only the rows the cached pass
  recomputes in its 2 to 3 token batch differ, while the fresh pass computes them inside the whole request. The same
  position carries Q5_K_M's 0.0498, so Q6_K's number is of the same kind as the passing formats', only larger on this
  request.
- bf16 on the CPU gives exactly 0, while every quantized file differs there, and more than on the GPU. I think this is
  consistent with the quantized matrix kernels giving slightly different numbers depending on how many tokens are
  evaluated together: on the GPU only the rows of the 2 to 3 token batch differ, on the CPU every row can differ. That
  fits a batch-shape dependence of the kernels better than a fault in the Q6_K file; it was not tested directly.
- **Per layer was not measured.** The diagnostic keeps the final log-probabilities of every position, not the hidden
  states of each layer, so it cannot say in which layer the difference starts. Whether MoE routing near-ties (the
  earlier guess) or the quantized matmul causes it is not separated here.
- Four requests, one prompt, one model, one runtime (b11669, CPU and T4). The scoring runs use `n_ctx` 4,096 and
  one request at a time; check 3 here is at the guard's `n_ctx` 512, and the effect on the benchmark scores is not
  measured.

**Result, as TSAI asked.** Granite 3.0 3B-A800M Q6_K: **fails check 3 (0.0784), not shipped.** sarvam-1 Q3_K_M:
**fails check 3 (0.0862), not shipped** (section 4). The limit stays at 0.05, neither is scored, and neither is in the
ship table. TSAI decides what follows.

Files, all under `raw/granite-3.0-3b-a800m/q6k_check3/` (no benchmark item text; the diagnostic's files hold token ids
and numbers, and the guard's own easy prompt is in `test_llamacpp_lm.py`):

| Path | What |
|---|---|
| `check3_results.json` | per file: sha256, size, guard line, check-3 and check-4 result, GPU and CPU diagnostic summary |
| `check3_positions_all.csv` | one row per scored row (context and continuation), all files and both modes (840 rows = 5 files × 2 modes × 84) |
| `check3/` | per file and mode: `check3_diag_*.json`, `check3_positions_*.csv`, `check3_requests_*.csv` |
| `environment.json` | settings, versions, GPU, llama.cpp commit, the no-benchmark record |
| `logs/` | the guard tests (`test_llamacpp_lm_*.log`), the diagnostics and the four quantize logs; the `sitecustomize` / `wrapt` line at the top of the guard and diagnostic logs is Kaggle's image, as in the earlier logs (the quantize logs do not have it) |
| `eval_wide_granite30_3b_q6k_check3.ipynb`, `src/` | the notebook as run, `check3_diag.py` and `build_notebook.py`; to rerun `check3_diag.py` from the repo, copy it next to `../eval_mini/llamacpp_lm.py` (it imports that file from its own folder, where the notebook writes it) |
