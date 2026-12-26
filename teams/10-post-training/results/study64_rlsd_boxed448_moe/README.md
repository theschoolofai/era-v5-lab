# Study 64: Firewall-Clean Reference-Conditioned RLSD Under 100% Muon-Only BF16 Stochastic Rounding

> **Public-model method study, no claim about the capstone model.**

Evaluates whether firewall-clean, reference-conditioned self-distillation (`RLSD`, using answer-stripped reference work from MIT-licensed `EleutherAI/hendrycks_math` `train` at revision `21a5633873b6a120296cce3e2df9d5550074f4a3`) improves online RLVR over fresh GRPO (`G`) under literally **100% Muon-only zero-master `BF16_SR`** (`lr = 1e-4`, `momentum = 0.95`, 5 BF16 Newton-Schulz iterations, zero AdamW, zero FP32 master weights, fused single-pass Triton `Philox4x32-10 + #2349 BF16_SR`) on the public 64-expert MoE model `allenai/OLMoE-1B-7B-0125-Instruct` (`b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`).

All `3,136` trainable 2D matrices (`16` layers x (`4` attention + `64 x 3` routed experts)) are updated exclusively by `StrictMuonOnlyBF16SR`, while all `16` routers, 1D norms, embeddings, and `lm_head` remain frozen and SHA-256 verified before and after every run (`8/8` runs bit-identical).

## Executive Verdict: Retain `G` (`promote = False`)

- **Do NOT port answer-stripped `RLSD` (`S`) into the RL training loop. Retain standard Muon-only `BF16_SR` GRPO (`G`).**
- **All `8/8` training runs (`4` arms x `2` counterbalanced seeds `6411` [`S,G,D,P`] and `6412` [`P,D,G,S`], `24` updates/run, `1,536` rollouts/run at `max_new_tokens = 448`) and all `9` sealed evaluations (`384` untouched problems x `2` paired draws/seed) completed cleanly on `one cloud GPU` (`STUDY64_VERIFY_PASS`, `0` nonfinites, `0` frozen-weight drift, identical step-1 rollout hashes per seed).**
- **Key primary-source finding:**
  - Plain 100% Muon-only zero-master `BF16_SR` GRPO (`G`) lifted unseen strict `pass@1` by **`+8.79 pp`** (`34.11% -> 42.90%`, Bonf-4 family-95% CI `[+4.49, +13.15]`, seeds `+8.85 / +8.72 pp`) in 24 updates with zero AdamW and zero FP32 master copies.
  - Answer-stripped `RLSD` (`S`, `43.16%`) failed to beat `G` (**`S - G = +0.26 pp`**, Bonf-4 `[-3.39, +3.71]`, seeds `+0.78 / -0.26 pp`) and lost to its own placement-scrambled negative control `P` (**`S - P = -2.47 pp`**, Bonf-4 `[-5.73, +0.78]`, seeds `-3.12 / -1.82 pp`).
  - Exact-length partner reference `D` (`40.62%`) actively hurt GRPO (**`D - G = -2.28 pp`**, mean length `+30.9` tokens, cap rate `+4.04 pp`).
  - Placement-scrambled control `P` (`45.64%`, exploratory **`P - G = +2.73 pp`** nominal 95% `[+0.20, +5.27]`, Bonf-4 `[-0.46, +5.92]`, seeds `+3.91 / +1.56 pp`) won on both seeds almost entirely via completion-rate gains (`40/42 = 95.2%` of net `P - G` strict hits came from cap-discordant pairs; conditional accuracy given formatting was flat across all arms at `64.19%-65.27%`).

## Data Firewall, Disjoint Splits, and Pilot Gate

- **Pinned MIT Source:** `EleutherAI/hendrycks_math` `train` (`21a5633873b6a120296cce3e2df9d5550074f4a3`) joined to the MATH-500-excluded task manifest (`task_sha256 = 9a8e0fb42e8d21a7b7a2f6614618d4f822aebc469c0e3b5931d83f2aacf70eb6`). Zero closed-model text, zero held-out benchmark items, and zero prompt/solution/completion text committed in `out/`.
- **Leak-Free Disjoint Split (`manifest_sha256 = 801428c6...`):** From `1,340` unique Level 1-2 integer-gold keys, `192` previously piloted IDs were excluded, leaving `1,148` untouched problems deterministically partitioned into `384` sealed evaluation IDs, `64` pilot IDs, and `700` training candidates (`244` numeric-exclusion-clean stripped bodies, `81` exact-length disjoint pairs, first `48` pairs = `96` distinct training IDs).
- **Pre-Run Pilot Gate (`pilot.json`, `64 x 8 = 512` draws):** Passed (`natural_eos = 326/512 [63.7%]`, `formatted = 241/512 [47.1%]`, `strict = 157/512 [30.7%]`, `last_int = 202/512 [39.5%]`, `mixed = 41/64`).

## Complete Sealed Evaluation Results (`384 x 2` Paired Draws/Seed; Pooled `n = 1,536`/Arm, `U` `n = 768`)

| Arm | Description | Strict `pass@1` (`6411` / `6412`) | Last-Int `pass@1` (`6411` / `6412`) | Formatted (`6411` / `6412`) | Capped (`6411` / `6412`) | Mean Len (`6411` / `6412`) | Strict \| Formatted | Format \| EOS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `U` | Unmodified base checkpoint | `34.11%` (`262`) | `43.36%` (`333`) | `51.30%` (`394`) | `26.30%` (`202`) | `322.2` | `66.50%` | `69.61%` |
| `D` | Exact-length partner stripped ref | `40.62%` (`306`/`318`) | `47.07%` (`360`/`363`) | `62.24%` (`470`/`486`) | `28.65%` (`219`/`221`) | `341.8` (`337.7`/`345.9`) | `65.27%` | `87.23%` |
| `G` | Fresh Muon `BF16_SR` GRPO (`m = 1`) | `42.90%` (`330`/`329`) | `48.31%` (`372`/`370`) | `66.28%` (`504`/`514`) | `24.61%` (`189`/`189`) | `310.9` (`303.7`/`318.2`) | `64.73%` | `87.91%` |
| `S` | RLSD own answer-stripped ref | `43.16%` (`336`/`327`) | `50.13%` (`396`/`374`) | `66.34%` (`518`/`501`) | `21.61%` (`148`/`184`) | `300.7` (`296.3`/`305.1`) | `65.06%` | `84.63%` |
| `P` | Cyclic-shifted `q_S` negative control | `45.64%` (`360`/`341`) | `52.02%` (`401`/`398`) | `71.09%` (`544`/`548`) | `18.88%` (`165`/`125`) | `288.1` (`303.0`/`273.2`) | `64.19%` | `87.64%` |

### Paired Problem-Cluster Bootstrap Contrasts (`PCG64(6499)`, `20,000` Replicates, `384` Problems)

| Contrast | Mean (pp) | Nominal 95% CI | Bonf-4 Family-95% CI (`[0.625, 99.375]`) | Seed `6411` / `6412` (pp) | Improved / Worse IDs | Gate Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `S - U` (primary) | `+9.05` | `[+6.05, +12.04]` | `[+5.21, +12.89]` | `+9.64` / `+8.46` | `+136 / -63` | PASS |
| `S - G` (primary) | `+0.26` | `[-2.47, +2.99]` | `[-3.39, +3.71]` | `+0.78` / `-0.26` | `+102 / -92` | FAIL |
| `S - D` (primary) | `+2.54` | `[-0.33, +5.34]` | `[-1.11, +6.12]` | `+3.91` / `+1.17` | `+119 / -92` | FAIL |
| `S - P` (primary) | `-2.47` | `[-5.01, +0.07]` | `[-5.73, +0.78]` | `-3.12` / `-1.82` | `+95 / -117` | FAIL (reversed) |
| `G - U` (exploratory) | `+8.79` | `[+5.40, +12.24]` | `[+4.49, +13.15]` | `+8.85` / `+8.72` | `+136 / -77` | Muon BF16_SR gain |
| `P - U` (exploratory) | `+11.52` | `[+8.33, +14.71]` | `[+7.42, +15.69]` | `+12.76` / `+10.29` | `+148 / -64` | Strongest gain |
| `P - D` (exploratory) | `+5.01` | `[+2.21, +7.81]` | `[+1.43, +8.59]` | `+7.03` / `+2.99` | `+125 / -75` | Cleared Bonf-4 |
| `P - G` (exploratory) | `+2.73` | `[+0.20, +5.27]` | `[-0.46, +5.92]` | `+3.91` / `+1.56` | `+108 / -81` | Exploratory lead |

## Exact Paired Mechanism Partition (`1,536` Matched Draws)

Decomposing every paired strict-hit difference into (1) both draws formatted, (2) both finished before cap with differing format compliance, and (3) exactly one draw hitting the `448`-token cap:

| Paired Contrast | Both Formatted | Both Finished, Format Differs | Only One Capped | Total Net Strict Hits |
| --- | ---: | ---: | ---: | ---: |
| `P - G` | `+4` | `-2` | `+40` | `+42` (`+2.73 pp`) |
| `P - S` | `-12` | `+39` | `+11` | `+38` (`+2.47 pp`) |
| `S - G` | `+4` | `-21` | `+21` | `+4` (`+0.26 pp`) |
| `D - G` | `+4` | `-6` | `-33` | `-35` (`-2.28 pp`) |

### Mechanistic Interpretation

1. **Answer-Stripped Format Suppression in `S`:** Before clipping, `A_i q_it ~= A_i + a * |A_i| * (d_it - mean_i(d))` adds the *same signed reference-lift direction* on both winning and losing rollouts. Because the firewall-stripped reference omits `\boxed{<int>}` and EOS, `S` suppresses answer-closure tokens (`format | EOS` dropped to `84.63%` vs `87.91%` in `G` and `87.64%` in `P`). Its `+21` cap-discordant wins over `G` were canceled exactly 1-for-1 by `-21` finished-but-unformatted losses.
2. **Length Inflation in Partner Control `D`:** Injecting an unrelated problem's partial work rewards generic continuation boilerplate while penalizing problem-specific transitions, inflating mean length (`310.9 -> 341.8`, completed responses `266.2 -> 299.2`) and driving `-33` of `-35` lost strict hits via token caps.
3. **Completion-Efficiency Anomaly in `P`:** `P` preserves exact per-sequence multiplier statistics while decoupling token-level placement from the reference. Conditional accuracy given formatting stayed flat (`64.19%` vs `64.73%`), while `95.2%` (`40/42`) of `P - G` strict wins came from lower cap rates (`18.88%` vs `24.61%`, `-5.73 pp`). Whether a zero-reference multiplicative token-credit jitter reproduces this completion gain requires a dedicated multi-seed follow-up rather than assuming a reasoning improvement here.
4. **Decode & Optimizer Hot-Path Optimization:** Caching the frozen FP32 `lm_head` projection weight (`FP32Head.cache_weight`) and deferring nonfinite detection to a single end-of-batch device-OR check in `generate_counter_stream` eliminated per-step `lm_head.weight.float()` casts and per-token GPU-to-CPU synchronizations, cutting `64 x 448` batched rollout generation to `28.56 s` on `one cloud GPU` (vs `53.8 s` for `64 x 128` prior to caching/sync batching). **Lab Rule 6 gradient-coverage check (`test_s64.py::test_fp32_head_gradient_coverage_parity`):** running forward and backward through `token_logprobs` on the tiny OLMoE fixture with `FP32Head` caching OFF vs ON produces the exact same non-zero gradient parameter list (`6/6` trainable parameter tensors covering all `16/16` logical 2D matrices: `q/k/v/o_proj.weight`, `experts.gate_up_proj`, `experts.down_proj`; `lm_head.weight` frozen with `grad = None` in both) and bit-identical gradients (`max_abs_diff = 0.0`).

## Scope Limits

- Evaluated on a public 64-expert MoE model over `24` online RLVR updates across `2` seeds on MIT `hendrycks_math` Level 1-2 integer problems (`max_new_tokens = 448`, frozen routers/norms/embeddings/`lm_head`). Makes no claim about unstripped references, longer RL horizons, or behavior at the production scale TSAI sets.
- `out/` is committed byte-identically from the completed run (`SHA256SUMS.txt` verified).

## Reproduction & Verification

```bash
python teams/10-post-training/results/study64_rlsd_boxed448_moe/verify_s64.py \
  --out teams/10-post-training/results/study64_rlsd_boxed448_moe/out
python -m pytest -q teams/10-post-training/results/study64_rlsd_boxed448_moe/test_s64.py
```

Expected output: `STUDY64_VERIFY_PASS ... "promote": false, "status": "complete"` and all unit tests passing on `CPU`.
