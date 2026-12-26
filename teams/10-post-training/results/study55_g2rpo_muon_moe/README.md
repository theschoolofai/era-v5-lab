> **Public-model method study, no claim about the capstone model.**

# Study 55: Geometric GRPO (`G^2RPO`) Zero-Embedder vs Neural Clustering on Muon-on-All-2D-Matrices `BF16_SR` MoE RLVR

Controlled 4-arm evaluation of **Geometric GRPO (`G^2RPO`, ICML 2026, PMLR 306)** advantage shaping under **Muon on all trainable 2D matrices with pure-BF16 Stochastic Rounding (`BF16_SR`, matching PR `#2349`)** (and `AdamW` on 1D norms) on a 64-expert MoE surrogate (`allenai/OLMoE-1B-7B-0125-Instruct`), testing whether zero-embedder lexical TF-IDF clustering (`A1_G2RPO_ZeroEmb`) preserves mode diversity and improves held-out math solving relative to vanilla GRPO (`A0_GRPO_MuonSR`), a norm-matched random-permutation control (`A2_G2RPO_MatchedRandomCtrl`), and a semantic neural embedder (`A3_G2RPO_MiniLM`).

## Summary Verdict

- **Do NOT port lexical TF-IDF `G^2RPO` into `rl-loop/train.py`.** `A1_G2RPO_ZeroEmb` suffered a verbosity/truncation shortcut (`+18.4%` longer completions and `>2x` token-limit truncations vs `A0`/`A2`) and lost significantly to `A2_G2RPO_MatchedRandomCtrl` on `pass@1` (`-4.10 pp`, `95% CI [-8.01, -0.59]`) and to `A3_G2RPO_MiniLM` on `pass@4` (`-3.44 pp`, `95% CI [-7.21, -0.33]`).
- **Muon-on-2D `BF16_SR` RLVR transfers cleanly to 64E MoE:** Zero-master-weight `BF16_SR` lifted held-out GSM8K `pass@1` by `+21.9` to `+26.0 pp` (`49.41% -> 71.29%..75.39%`) and `pass@8` by `+10.9` to `+14.1 pp` (`79.69% -> 90.63%..93.75%`) in 12 KL-free RLVR steps (`1,152` rollouts/arm) with `WikiText K3 < 0.0071` and zero router weight drift across all 16 layers.
- **Semantic `A3_G2RPO_MiniLM` resisted verbosity inflation and led on `pass@4` (`90.31%`), `pass@8` (`93.75%`), token entropy (`0.1562`), and lowest WikiText NLL drift (`2.9042`)**, while matching `A0` on `pass@1` (`73.83%` vs `73.63%`). At 12 steps / 64 problems (single seed), its paired 95% CIs vs `A0`/`A2` cross zero; revisit semantic `G^2RPO` only if longer-horizon RLVR on native checkpoints shows late-stage entropy collapse, and always calibrate DBSCAN `eps` on Step-0 base rollouts.

## Scope & Provenance

- **External MoE surrogate:** `allenai/OLMoE-1B-7B-0125-Instruct` at pinned revision `b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e` (`6.9B` total / `1.3B` active, `16` layers, `64` routed experts `top_k=8`, pure `bfloat16` weights, all `16` router matrices frozen and SHA-256 verified before and after every arm).
- **Optimizer:** Muon `BF16_SR` on all trainable 2D matrices (`muon_lr=1e-4`, `wd=0.0`, `ns_steps=5`, zero FP32 master weights) + `AdamW` (`1e-5`) on 1D norms; embeddings and `lm_head` frozen (`FP32` logits).
- **Datasets (pinned revisions):**
  - Math RLVR & held-out evaluation: `openai/gsm8k` (`main`, revision `740312add88f781978c0658806c59bc2815b9866`; `12` RLVR steps x `8` prompts x `12` rollouts = `1,152` rollouts/arm from the official `train` split at `T=1.0`, `kl_coef=0`; evaluated on `64` held-out `test`-split problems x `8` draws = `512` rollouts/arm at `T=0.7`, `max_new_tokens=256`). Recorded in Team 9's access list via companion PR `#2396`. No GSM8K item enters any capstone data pool, template, or training set, and no benchmark text, answers, or completions are committed (`failure_examples` dropped; only aggregate `failure_counts` and binary hit vectors remain).
  - General-text retention & expert load: `Salesforce/wikitext` (`wikitext-2-raw-v1` test, revision `b08601e04326c79dfdd32d625aee71d232d685c3`; `64` passages, `128` tokens/passage).
  - Semantic embedder (`A3` and neutral `MiniLM K_eff` evaluator): `sentence-transformers/all-MiniLM-L6-v2` (pinned in `g2rpo_s55.py`).
- **Horizon adaptation:** Original target `16` steps adapted to `12` steps (`run.json` `amendment`) after observing `37.46 s/step` on `A0` so all 4 arms completed at an identical `12`-step horizon inside a single run (`2,863.8 s` total on `one cloud GPU`, peak memory `50.62 GiB`).
- **Step-0 preflight calibration (`out/preflight.json`):** `16` official `train`-split prompts x `12` rollouts (`base_pass1 = 51.56%`, `active_g2_frac = 81.25%`). Both `eps = 0.45` (`zero_emb` `avg_K_good_active = 3.54`) and `minilm_eps = 0.06` (`minilm` `avg_K_good_active = 2.54`) were selected strictly from this train-split preflight before any held-out test scoring occurred (hardcoded `eps = 0.35` on `all-MiniLM-L6-v2` collapsed solutions to `K = 1` on the train preflight).
- **Run fingerprint & reseal note:** `run.json` records the pre-run source signature `803f7796c969de800f52b9be953607d9267aeaec9b193ca8a1c9e46067dfa00b`, which folded the local pre-run preregistration file `PREREG_STUDY55.md` alongside `g2rpo_s55.py`, `study_s55.py`, and `artifacts_s55.py` (`PREREG_STUDY55.md` is omitted from this PR because it contains local workspace/provider notes). Per Team 9's eval-firewall rule, `failure_examples` were removed from the sealed JSON files (keeping `failure_counts` and every quantitative metric untouched), `study_s55.py` was updated not to emit `failure_examples`, and `out/SHA256SUMS.txt` was resealed over all `7` JSON artifacts.
- **Hardware labels:** `one cloud GPU` (main run), `CPU` (unit tests, artifact verification, and advantage-shaping timing).
- **Scope limits:** Single seed (`5555`), `12` RLVR steps, `64` held-out GSM8K math problems, `max_new_tokens=256`, external `64E` MoE surrogate. Does not test code AST-normalized clustering, `100+`-step entropy collapse regimes, or the production architecture at the production scale TSAI sets.

## Main Quantitative Results

| Arm | `pass@1` | `pass@4` | `pass@8` | `zero K_eff` | `MiniLM K_eff` | `token H` | `mean toks` | `trunc / 512` | `Wiki NLL` | `Wiki K3` | `load H` | `load Gini` | `dW_F` | `wall s` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | `49.41%` | `72.28%` | `79.69%` | `1.559` | `1.656` | `0.1621` | `176.0` | `127` | `2.9016` | `0.00000` | `3.9966` | `0.3083` | `0.000` | `191.9` |
| `A0_GRPO_MuonSR` | `73.63%` | `89.13%` | `92.19%` | `1.231` | `1.319` | `0.1438` | `102.7` | `11` | `2.9075` | `0.00667` | `3.9961` | `0.3087` | `3.129` | `624.2` |
| `A1_G2RPO_ZeroEmb` | `71.29%` | `86.88%` | `90.63%` | `1.309` | `1.562` | `0.1558` | `121.6` | `23` | `2.9075` | `0.00702` | `3.9967` | `0.3082` | `3.160` | `626.3` |
| `A2_G2RPO_MatchedRandomCtrl` | `75.39%` | `88.55%` | `92.19%` | `1.321` | `1.331` | `0.1406` | `107.1` | `9` | `2.9058` | `0.00680` | `3.9967` | `0.3082` | `3.163` | `621.5` |
| `A3_G2RPO_MiniLM` | `73.83%` | `90.31%` | `93.75%` | `1.294` | `1.417` | `0.1562` | `109.5` | `13` | `2.9042` | `0.00698` | `3.9963` | `0.3085` | `3.174` | `635.5` |

### Paired Problem-Level Bootstrap Contrasts (`10,000` Resamples, `64` Problems)

| Contrast | `pass@1` (95% CI, `+ / -`) | `pass@4` (95% CI, `+ / -`) | `pass@8` (95% CI, `+ / -`) | `MiniLM K_eff` (95% CI) |
| --- | --- | --- | --- | --- |
| `A1_ZeroEmb` vs `A0_GRPO` | `-2.34 pp [-6.05, +1.37] (+12/-15)` | `-2.25 pp [-7.95, +3.01] (+6/-9)` | `-1.56 pp [-7.81, +4.69] (+2/-3)` | `+0.199 [-0.012, +0.432]` |
| `A1_ZeroEmb` vs `A2_MatchedRandomCtrl` | `-4.10 pp [-8.01, -0.59] (+8/-18)` | `-1.67 pp [-6.34, +3.21] (+5/-12)` | `-1.56 pp [-7.81, +4.69] (+2/-3)` | `+0.188 [-0.054, +0.429]` |
| `A1_ZeroEmb` vs `A3_MiniLM` | `-2.54 pp [-7.42, +1.76] (+13/-16)` | `-3.44 pp [-7.21, -0.33] (+3/-11)` | `-3.12 pp [-7.81, +0.00] (+0/-2)` | `+0.087 [-0.061, +0.238]` |
| `A3_MiniLM` vs `A0_GRPO` | `+0.20 pp [-3.71, +4.10]` | `+1.18 pp [-4.00, +6.67] (+10/-6)` | `+1.56 pp [-4.69, +7.81] (+3/-2)` | `+0.113 [-0.066, +0.304]` |

## Mechanistic Interpretation

1. **Why lexical TF-IDF `G^2RPO` (`A1`) failed:** Rare n-grams in verbose solutions isolate long completions into singleton DBSCAN clusters (`y_j = 1/|C|`), causing `G^2RPO`'s inverse-probability bonus to reward verbosity. `A1` generated `+18.4%` longer responses (`121.6` vs `102.7` tokens in `A0`) and hit `23/512` token-limit truncations (`2.1x` `A0`'s `11/512` and `2.6x` `A2`'s `9/512`), accounting for all `-12` lost correct rollouts relative to `A0`.
2. **Noise vs true mode preservation (`A2`):** `A2_G2RPO_MatchedRandomCtrl` collapsed diversity just as strongly as `A0` (`MiniLM K_eff = 1.331`, `token H = 0.1406`, lowest of all arms), proving random bonus noise does not reproduce `G^2RPO`'s diversity retention.
3. **Why semantic `A3_MiniLM` behaved differently:** Semantic embeddings group paraphrases of the same solution regardless of phrasing length, avoiding verbosity inflation (`109.5` mean tokens, `13` truncations) while preserving entropy (`0.1562`) and leading on `pass@4` (`90.31%`), `pass@8` (`93.75%`), and lowest WikiText NLL (`2.9042`).

## Verification Commands

```bash
python3 teams/10-post-training/results/study55_g2rpo_muon_moe/verify_s55.py
python3 -m pytest teams/10-post-training/results/study55_g2rpo_muon_moe/test_s55.py -v
```
