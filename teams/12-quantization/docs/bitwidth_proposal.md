# Bit-width proposal (G12), version 2

**Proposal v2, 27 Nov 2026. Serve Q8_0 and keep bf16 as the reference. Q6_K is the candidate when the file must be smaller. Do not ship Q5_K_M or Q4_K_M. Do not keep Q3_K_M or Q2_K.** TSAI decides the serving bit width at Gate 4.

This replaces version 1 (13 Nov), which was written from eval_mini's 200 to 570 items per task. The wide pass ([`eval_wide/results/RESULTS.md`](../eval_wide/results/RESULTS.md)) scores full MMLU (14,042 items), ARC-C (1,172) and Belebele (900 per language) on four public models, and shows what eval_mini could not: **Q4_K_M fails MMLU by the p < 0.01 rule on all four models**, although its point drops (−0.9 to −2.9) look small. A fifth model, Qwen2.5-Coder-1.5B (MMLU and ARC-C only), was added on 30 Nov and gives the same result for Q4_K_M (−1.52, p < 0.001). Version 1's "ship Q4_K_M when it passes" no longer selects any model. Every quantized file keeps `output.weight` at Q8_0 and the router (`ffn_gate_inp`) at F32.

**Update, 30 Nov 2026 (still version 2):** Qwen2.5-Coder-1.5B, scored by Soma Korada (SomaKorada07) in #1081, is added as the fifth model in the evidence table and in the counts that follow from it. No limit and no format decision changed; the ship decision stays with TSAI.

## What changed from version 1

| | Version 1 (13 Nov) | Version 2 (27 Nov, updated 30 Nov) |
|---|---|---|
| Evidence | eval_mini, 1,870 items in five tasks; a full format ladder only on OLMoE | wide pass, full splits, five models, three to five formats each |
| Default format | bf16, and Q4_K_M when it passes | **Q8_0** (bf16 as the reference) |
| Q4_K_M | passed on 6 of 10 models | fails MMLU at p ≤ 0.001 on 5 of 5 wide-pass models |
| Indic tasks | no limit (OLMoE sat at chance) | Belebele has a proposed limit (below); MILU stays a control |
| Open question | next format to measure | how to treat formats the guard test stops (below); TSAI answered on 29 Nov (#998): the check-3 limit stays |

## Formats

| Decision | Formats | Why |
|---|---|---|
| Ship | bf16 (reference), **Q8_0** (default) | Q8_0 passes on 5 of 5 models: no p below 0.07 on any task, MMLU interval about ±0.35 points on sarvam-1. It is 53% of bf16's size. |
| Candidate, when size matters | Q6_K | Passes on the 4 models where it was scored (sarvam-1, gemma-2-2b, Llama-3.2-1B, Qwen2.5-Coder-1.5B); on Qwen its MMLU is −0.34 (95% interval −0.64 to −0.05, p 0.027), which passes the rule (p is not under 0.01), but the interval excludes zero: a small measured loss. On Granite it fails check 3 (0.0784) and is not shipped (`RESULTS.md` section 12). 41% to 44% of bf16, about 80% of Q8_0. On sarvam-1 its Indic reading leans slightly negative (pooled −0.69, p 0.028), so confirm on the lab's own model before shipping it. |
| Do not ship | Q5_K_M | Fails MMLU on sarvam-1 (−0.70, p 0.002), on Llama-3.2-1B-Instruct (−0.76, p 0.001; scored with check 4 in warn mode, so outside the ship table, #927) and on Qwen2.5-Coder-1.5B (−0.85, p < 0.001; guard at defaults, #1081); passes gemma-2-2b and Granite 3.0 3B-A800M (−0.24, p 0.41; check 4 warn mode, outside the ship table). It saves only 4 to 5 percentage points of bf16's size over Q6_K, which does not buy the risk. |
| Do not ship | Q4_K_M | Fails MMLU on all five models (−0.9 to −2.9, every p ≤ 0.001), and loses 4.0 to 7.6 points on every Belebele language of the Indic model. |
| Do not keep | Q3_K_M, Q2_K | Q3_K_M misses OLMoE's MMLU (−4.2, p 0.004) and HumanEval+ (−3.7, p 0.031), and sarvam-1's Q3_K_M did not pass the guard test. Q2_K misses ARC-C, HellaSwag, MMLU and GSM8K on OLMoE. |

A model is not given a quantized format until it has been scored against its own bf16. The limits are not raised to make a format pass.

## Evidence: five models, paired against each model's bf16

Difference in points, format minus bf16, McNemar p in brackets, on the same items. Sizes are the GGUF files, with the share of the model's bf16 file. **Bold**: p < 0.01. Source: [`RESULTS.md`](../eval_wide/results/RESULTS.md) (sarvam-1, Granite 3.0 3B-A800M, gemma-2-2b), [`RESULTS_llama-3.2-1b-instruct.md`](../eval_wide/results/RESULTS_llama-3.2-1b-instruct.md), and, for Qwen2.5-Coder-1.5B (a coder base model, not an instruct model; scored by SomaKorada07 in #1081 on Kaggle 2×T4, revision `df3ce67c`, llama.cpp b11669, guard checks 1 to 4 at their defaults, MMLU and ARC-C only, one seed), [`e2e/results/qwen2.5-coder-1.5b/paired.md`](../e2e/results/qwen2.5-coder-1.5b/paired.md) with two-decimal differences recomputed from its per-item samples with [`eval_wide/paired.py`](../eval_wide/paired.py)'s statistics. The two Q5_K_M rows marked "check 4 warn mode" (Granite and Llama, added 29 Nov) were scored with the guard's check 4 as a warning (#857, `RESULTS.md` section 11 and the Llama file's section 7); they stay outside the ship table.

| Model | Format | Size (share of bf16) | MMLU | Largest drop in the other tasks | Under the proposal |
|---|---|---|---|---|---|
| sarvam-1 (dense, Indic) | Q8_0 | 2.69 GB (53%) | −0.24 (0.19) | Belebele Bengali −1.22 (0.071) | pass |
| | Q6_K | 2.11 GB (42%) | −0.01 (1.00) | Belebele Bengali −1.78 (0.029) | pass |
| | Q5_K_M | 1.84 GB (36%) | **−0.70 (0.002)** | Belebele Hindi −1.89 (0.057) | fail (MMLU) |
| | Q4_K_M | 1.58 GB (31%) | **−2.94 (< 0.001)** | Belebele Kannada **−7.56 (< 0.001)** | fail |
| Granite 3.0 3B-A800M (MoE, English) | Q8_0 | 3.59 GB (53%) | −0.04 (0.84) | ARC-C −0.34 (0.57) | pass |
| | Q6_K | 2.79 GB (41%) | not scored | | fails check 3 (0.0784), not shipped (quantized twice on 29 Nov: two identical files, both 0.0784 as on 26 Nov, `RESULTS.md` section 12) |
| | Q5_K_M (check 4 warn mode) | 2.43 GB (36%) | −0.24 (0.41) | none (ARC-C +0.60, 0.43) | pass, outside the ship table |
| | Q4_K_M | 2.08 GB (31%) | **−2.31 (< 0.001)** | ARC-C −0.26 (0.84) | fail (MMLU) |
| gemma-2-2b (dense, multilingual) | Q8_0 | 2.78 GB (53%) | +0.01 (1.00) | Belebele Bengali −0.78 (0.28) | pass |
| | Q6_K | 2.29 GB (44%) | −0.11 (0.47) | Belebele Kannada −0.56 (0.44) | pass |
| | Q5_K_M | 2.07 GB (39%) | +0.09 (0.68) | Belebele Kannada −1.67 (0.101) | pass |
| | Q4_K_M | 1.85 GB (35%) | **−1.46 (< 0.001)** | Belebele Kannada −2.33 (0.099) | fail (MMLU) |
| Llama-3.2-1B-Instruct (dense) | Q8_0 | 1.32 GB (53%) | +0.11 (0.39) | none (ARC-C and Belebele Hindi are gains) | pass |
| | Q6_K | 1.09 GB (44%) | +0.12 (0.50) | Belebele Hindi −1.33 (0.065) | pass |
| | Q5_K_M (check 4 warn mode) | 0.98 GB (39%) | **−0.76 (0.001)** | Belebele Hindi −0.33 (0.81) | fail (MMLU), outside the ship table |
| | Q4_K_M | 0.87 GB (35%) | **−0.89 (0.001)** | Belebele Hindi −1.33 (0.24) | fail (MMLU) |
| Qwen2.5-Coder-1.5B (dense, coder base model; English tasks only) | Q8_0 | 1.65 GB (53%) | +0.02 (0.91) | none (ARC-C +0.43, 0.36) | pass |
| | Q6_K | 1.33 GB (43%) | −0.34 (0.027) | ARC-C −0.43 (0.42) | pass; MMLU interval −0.64 to −0.05 excludes zero (small measured loss) |
| | Q5_K_M | 1.18 GB (38%) | **−0.85 (< 0.001)** | none (ARC-C +0.26, 0.74) | fail (MMLU) |
| | Q4_K_M | 1.04 GB (34%) | **−1.52 (< 0.001)** | ARC-C −0.94 (0.29) | fail (MMLU) |

What it shows:

- **Q8_0 is the one format that is clean on every model.** The lowest p on any task of any model is 0.071 (sarvam-1 Belebele Bengali, −1.22), then 0.11 (sarvam-1 ARC-C, −0.85).
- **Q6_K passes on four models and fails check 3 on Granite (0.0784, not shipped).** On Qwen2.5-Coder-1.5B its MMLU is −0.34 (95% interval −0.64 to −0.05, p 0.027): it passes the rule (p is not under 0.01), but the interval excludes zero, so it is a small measured loss, not a zero as for Q8_0 (+0.02, p 0.91). On the other three models its MMLU p is 1.00, 0.47 and 0.50. Llama's Q6_K ran on two GPUs where its other formats ran on one; the split's share of its per-item differences is not measured ([`RESULTS_llama-3.2-1b-instruct.md`](../eval_wide/results/RESULTS_llama-3.2-1b-instruct.md), section 6).
- **Q5_K_M splits the models:** MMLU −0.70 on sarvam-1, −0.76 on Llama and −0.85 on Qwen2.5-Coder-1.5B (fail) against +0.09 on gemma-2-2b and −0.24 on Granite (pass); the Llama and Granite numbers are in check 4 warn mode, Qwen's is not. A format that passes on some models and not on others cannot be a default.
- **Q4_K_M's loss is small per item but real:** 9% to 18% of MMLU items change answer (sarvam-1 15%, Granite 18%, gemma-2-2b 11%, Llama 10%, Qwen 9%). On MMLU the point limit alone would pass Q4_K_M on every model (−0.9 to −2.9 against −3); the p < 0.01 rule is what fails it, because the full split is large enough to see a 1 to 3 point loss. Whether that loss is acceptable for the size it saves is the trade-off for TSAI:

| | Q6_K | Q4_K_M |
|---|---|---|
| File size, share of Q8_0's | 78% to 83% | 58% to 67% |
| MMLU against bf16 | 0.0 to 0.3 points (4 models; p 0.47 to 1.00 on three; Qwen −0.34, p 0.027, interval excludes zero) | 0.9 to 2.9 points (p ≤ 0.001; 5 models) |
| Indic reading against bf16 (sarvam-1, pooled) | −0.69 (p 0.028) | −5.09 (p < 0.0001) |

## Indic reading (sarvam-1, Belebele, five languages)

sarvam-1 is the only model with five Indic languages well above chance (51% to 59% at bf16). MILU stays at 28% to 30% there and is a control only. Belebele pooled over the five languages (4,500 items), paired against bf16, by [`eval_wide/pooled.py`](../eval_wide/pooled.py):

| Format | Per language (Kannada, Hindi, Telugu, Tamil, Bengali) | Pooled difference (95% CI) | McNemar p |
|---|---|---|---:|
| Q8_0 | −0.56, −0.33, 0.00, 0.00, −1.22 | −0.42 (−0.92 to +0.08) | 0.118 |
| Q6_K | −0.11, −0.67, −0.56, −0.33, −1.78 | −0.69 (−1.28 to −0.09) | 0.028 |
| Q5_K_M | −1.00, −1.89, +0.89, −0.67, −1.56 | −0.84 (−1.70 to +0.01) | 0.059 |
| Q4_K_M | −7.56, −4.67, −5.00, −4.22, −4.00 | **−5.09 (−6.20 to −3.98)** | < 0.0001 |

Q8_0, Q6_K and Q5_K_M all lean slightly negative (−0.4 to −0.8), which no single 900-item language can show; the pooled test puts Q6_K just under p 0.05 (0.028) and the other two above it. Q4_K_M's loss is an order of magnitude larger and hits Kannada hardest (23% of its margin above chance, against 12% for MMLU). The other models do not test this: gemma-2-2b's Indic reading is weaker (14 to 24 points above chance) and no Belebele language drops under p 0.01 at any format; Llama's Kannada, Telugu, Tamil and Bengali sit at chance, and Granite 3.0 is not trained on Indic languages, and Qwen2.5-Coder-1.5B was not scored on Belebele.

## Drop limit per task

Version 1's limits stand for the tasks it set them for, and a task also fails at McNemar p < 0.01. The limit is on the paired point estimate (format minus bf16); a drop equal to the limit passes; a gain does not fail. The wide pass adds the full-split sizes and one new row.

| Task | Items (v1 / wide) | Drop limit | What the wide pass shows |
|---|---|---|---|
| ARC-C | 500 / 1,172 | −2 | no format on any model is under −1.4 |
| MMLU | 570 / 14,042 | −3 | sarvam-1 Q4_K_M −2.94 is just inside the point limit and fails on p; the p rule decides |
| HellaSwag, GSM8K, TruthfulQA-mc2, HumanEval+, MBPP+ | v1 only | −2, −4, −2, −3, −3 | not rerun on the wide pass; v1's limits and results stand for OLMoE and the other v1 models |
| **Belebele, per language (new, proposed)** | 900 | **−3** | sarvam-1: Q8_0, Q6_K and Q5_K_M are all within 1.9 points of bf16 on every language; every language of Q4_K_M is −4.0 or worse. gemma-2-2b's Q4_K_M reaches −2.33 (Kannada) |

The Belebele limit is a proposal for TSAI: on sarvam-1, the model that tests it best, no format other than Q4_K_M comes within 1.1 points of it. Perplexity ratio and KL are not gates.

## Formats the guard test stopped

`eval_mini/test_llamacpp_lm.py` runs before scoring. Checks 1 and 2 test that scores are not shifted by one position; check 3 that scoring with the prefix cache equals scoring from scratch (limit 0.05 nats); check 4 that the model ranks the right answer of an easy item first. The guard was not loosened for the runs in this table.

| Model | Format | Check that stopped it | Value |
|---|---|---|---|
| sarvam-1 | Q3_K_M | 3 (prefix cache), in two runs | 0.0862. **Fails check 3, not shipped** |
| Granite 3.0 3B-A800M | Q6_K | 3 and 4 | 0.0784; right −1.60, wrong −1.53. **Fails check 3, not shipped.** Quantized twice on 29 Nov (#998) from one bf16 conversion: the two files are byte-identical, both 0.0784, as on 26 Nov |
| Granite 3.0 3B-A800M | Q5_K_M | 4 | right −1.84, wrong −1.84 |
| Llama-3.2-1B-Instruct | Q5_K_M | 4 | right −0.96, wrong −0.92 |

Qwen2.5-Coder-1.5B (#1081): none of its five files was stopped. Guard checks 1 to 4 ran at their defaults (strict) on bf16, Q8_0, Q6_K, Q5_K_M and Q4_K_M, and check 3's largest value is 0.0028 (Q4_K_M).

Granite's check 3 does not follow bit width: 0.0434 (bf16), 0.0097 (Q8_0), 0.0424 (Q4_K_M), 0.0498 (Q5_K_M), 0.0784 (Q6_K). The 29 Nov rebuild (`RESULTS.md` section 12) quantized Q6_K twice from one bf16 conversion and got two byte-identical files, both 0.0784, as on 26 Nov; the gap is a cached-against-fresh difference on the continuation tokens (on the GPU, none on the context positions), the same position carries Q5_K_M's 0.0498, and on the CPU every quantized file differs more while bf16 gives 0. That fits a dependence of the quantized kernels on batch shape better than a bad Q6_K build; whether MoE routing near-ties or the matrix kernel causes it, and in which layer, was not measured. Check 4 asks whether the model is strong enough for the prompt, not whether scoring is correct, and bf16 passed it in every case; three of the ten Q6_K and Q5_K_M runs stopped on it by 0.07 nats or less. **Since 28 Nov (#857):** a check-4 miss can be a warning for quantized files (`EVAL_GUARD_CHECK4=warn`); every result scored that way says so and stays outside the ship table. The two Q5_K_M runs it stopped were scored under it: Llama fails MMLU (#927) and Granite passes (`RESULTS.md` section 11). Granite Q6_K also misses check 3, which warn mode does not cover. **TSAI's answer (29 Nov, #998):** the check-3 limit does not change (`EVAL_GUARD_CACHE_TOL` keeps its value for every format; 0.10 is not used). Granite Q6_K and sarvam-1 Q3_K_M are shown as "fails check 3, not shipped" (0.0784 and 0.0862), neither is scored, and Q6_K is still not shown on a mixture-of-experts model. The Granite Q6_K rebuild TSAI asked for is in `RESULTS.md` section 12, with TSAI's reading of it (#998: the worst position is the same for Q6_K and Q5_K_M and close to bf16's, so the gap looks like a run or cache effect at one position); TSAI decides what follows.

## What this does not show

- **All five models are public stand-ins.** None is the lab's model (KE2/KAS head, 16 routed and 1 shared expert). The first format to ship needs the same pass on the lab's own checkpoint, against its own bf16.
- **One seed, one runtime** (llama.cpp b11669, llama-cpp-python 0.3.36, scored one request at a time), and Kaggle T4 GPUs. Serving speed and throughput are not measured here.
- **Indic evidence is one model.** Llama's four of five Indic languages are at chance, Granite is English-only, gemma-2-2b is weaker in Indic. Qwen2.5-Coder-1.5B has English tasks only: Belebele was left out because, in #1081's smoke run, every request was truncated at 4,096 tokens with its tokenizer (80 of 80).
- MILU is capped at the first 2,500 items per language; Llama has only Belebele Hindi.

## Serving defaults that follow

- **Weights:** Q8_0, with bf16 as the reference. The Ollama release built in [`ollama/`](../ollama/README.md) ships BF16 and Q8_0 and no Q4_K_M, which matches this proposal.
- **KV cache:** fp8 first. On sarvam-1 in vLLM 0.33.0, an fp8 KV cache gives 1.94 times bf16's tokens with next-token NLL within noise (+0.0006) and 18–19% more tokens per second (two runs, `serving/kv_cache/README.md`); vLLM's TurboQuant presets hold fewer tokens than fp8 on the dry-run-2 shape (T2, 8 layers; computed from vLLM's slot sizes, not run), so they are not a better option there. One model, a proxy, no task scores: [`serving/kv_cache/`](../serving/kv_cache/README.md).

## Before the main run ships

1. Run the wide pass (full MMLU and ARC-C, Belebele in the Indic languages) on the lab's checkpoint for bf16, Q8_0 and Q6_K, with `eval_wide/` as it is. Check the truncated-request count: Llama's Indic scripts needed `n_ctx` 12,288 where sarvam-1 fits in 4,096; Qwen2.5-Coder-1.5B's tokenizer truncated every Belebele request of #1081's smoke run at 4,096.
2. Ship Q8_0 if it passes; ship Q6_K only if it also passes and TSAI accepts the size gain; otherwise bf16.
3. Re-measure the Ollama export's cost (head bias, router bias, tokenizer) on the real checkpoint ([`ollama/`](../ollama/README.md)).

## Appendix: version 1 evidence (eval_mini)

Kept for the record. These cells come from eval_mini's 200 to 570 items per task and can hide a 1 to 3 point loss: the wide pass found a significant MMLU loss for Llama-3.2-1B-Instruct where the table below says "yes". The OLMoE ladder and the format limits above still come from this evidence.

### Q4_K_M against the limits, version 1

| Model | Worst drop | Inside the limits |
|---|---|---|
| OLMoE-1B-7B | MMLU −1.9 | yes |
| Llama-3.2-1B-Instruct | GSM8K −4.0 | yes (equal to the GSM8K limit; p 0.23). Wide pass: MMLU −0.89, p 0.001, fails |
| Phi-3-mini-4k-instruct | GSM8K −3.0 | yes |
| Qwen3-4B | MMLU −2.5 | yes on the point limit. The 95% interval is −4.7 to −0.2 (p 0.049), so record the cell. p is not under 0.01, so it is not a reject. |
| Qwen3-4B-Thinking-2507 | GSM8K −2.0 | yes |
| SmolLM3-3B | ARC-C −1.8, MMLU −1.8 | yes. GSM8K is +6.5 (p 0.019), a gain. |
| Sarvam-30B | GSM8K **−9.5** | no (p 0.037; interval −17.9 to −1.1) |
| Granite-4.2-3B | ARC-C **−2.6**, MMLU **−3.7**, TruthfulQA-mc2 **−2.6** | no. MMLU p 0.014, interval −6.5 to −0.9. TruthfulQA interval −4.9 to −0.3. GSM8K is +5.0 and does not offset the other three. |
| Gemma-4-E2B-it | HellaSwag **−3.8**, GSM8K **−14.0** | no. GSM8K p < 0.001, interval −20.8 to −7.2. HellaSwag p 0.028, interval −6.9 to −0.6. TruthfulQA is +5.7 and does not offset GSM8K. |
| Nemotron-3.5-Bolt-E4B | GSM8K **−13.0** | no (p < 0.001; interval −18.9 to −7.1). MMLU is −2.5, inside the point limit, with interval −4.9 to −0.0 (p 0.065). |

### Version 1 limits and OLMoE ladder

| Task | Items | Drop limit | OLMoE Q4_K_M | OLMoE Q3_K_M | What sets the number |
|---|---|---|---|---|---|
| ARC-C | 500 | −2 | +0.2 | −0.2 | Q4 and Q3 are inside the noise. Q2_K is −7.6. |
| HellaSwag | 400 | −2 | −0.2 | −1.2 | Same pattern. Q2_K is −4.5. |
| MMLU | 570 | −3 | −1.9 | **−4.2** | The cut between Q4 and Q3. Q4's interval still includes zero (p 0.13). |
| GSM8K | 200 | −4 | +1.0 | −1.5 | Q2_K is −5.5 (p 0.052). The widest Q4 drop that the paired test does not call a loss is Llama-3.2-1B at −4.0 (p 0.23). |
| TruthfulQA-mc2 | 200 | −2 | −0.5 | −0.6 | No format on the ladder misses this. The largest move is Q2_K at +1.5. |
| HumanEval+ | 164 | −3 | −1.8 | **−3.7** | Q3 is the first significant code loss (p 0.031). Only OLMoE has this task. |
| MBPP+ | 378 | −3 | −0.5 | −1.6 | Same bar as HumanEval+. Q3 fails on HumanEval+, not here. |

Sources: [`eval_mini/results/RESULTS.md`](../eval_mini/results/RESULTS.md), [`eval_code_indic/results/RESULTS.md`](../eval_code_indic/results/RESULTS.md), [`runs/runs.csv`](../runs/runs.csv), [`bitwidth_vs_drop.md`](bitwidth_vs_drop.md) (the OLMoE ladder, bits per weight against drop), and the paired tables under `eval_mini/results/`.
