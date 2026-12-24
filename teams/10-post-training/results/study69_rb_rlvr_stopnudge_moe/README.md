# Study 69: Absorbing-State Rao-Blackwellized Stopping-Hazard RLVR and Verified-Prefix Stop-Logit Nudge on 64-Expert OLMoE

## Summary
Study 69 tests a pre-registered 2x2 causal matrix (`G`, `B`, `N`, `BN`) on `allenai/OLMoE-1B-7B-0125-Instruct` (`b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e`, `64` routed experts, `top-8`) under strictly 100% Muon-only zero-master `#2349` `BF16_SR` across all `3,136` trainable 2D matrices (`lr = 1e-4`, `momentum = 0.95`, `wd = 0`, 5 BF16 NS5 iterations, zero AdamW, zero FP32 masters, zero reference model) on `444` untouched Level 1-2 integer-gold MIT `hendrycks_math` problems (`896` prior Study 61-65 IDs excluded, zero overlap; `96` train for `24` updates, `348` sealed eval x `2` draws x `2` counterbalanced seeds `6911`/`6912` = `n = 1,392` paired draws per arm).

- **Decision:** `promote = False` (**retain `G`**, plain 100% Muon-only zero-master `BF16_SR` GRPO); **`cost_matched = True`** (`BN / G = 1.0219x <= 1.05x`); **`synergy = True`** (Bonf-6 family-95% interaction CI strictly positive).
- **Primary findings (`STUDY69_VERIFY_PASS`, `9/9` committed cells, `20,000` ID-clustered paired bootstrap resamples):**
  1. **Zero-master Muon-only GRPO (`G` vs `U`):** Lifted unseen strict `pass@1` by **`+17.60 pp`** (`28.66% -> 46.26%`, `+245` net draws across `1,392`), cutting 448-token cap truncations from `33.19%` to `16.59%` (`+152` paired wins from cap reduction, `+101` from uncapped formatting, `-8` on both-formatted).
  2. **Headline tie (`BN` vs `G`):** `BN - G = +0.00 pp [-3.66, +3.74]` (`6911: -1.72 pp`, `6912: +1.72 pp`). Paired decomposition reveals a three-way trade-off (`+9 + 13 - 22 = 0`): `BN` beat `G` on both-formatted precision (`+9`, `strict|fmt = 60.75%` vs `58.87%`, `+1.89 pp`) and uncapped formatting (`+13`, `uncap_unfmt = 3.81%` vs `4.81%`), but lost `-22` on 448-token cap rate (`20.04%` vs `16.59%`, mean length `281.8` vs `265.1`).
  3. **Significant super-additive interaction (`(BN - B) - (N - G)`):** **`+6.47 pp [+1.01, +11.93]`** (Bonf-6 family-95% CI strictly above zero; `6911: +7.47 pp`, `6912: +5.46 pp`). Both components hurt when used alone (`B - G = -3.59 pp`, `76%` from uncapped unformatted losses `-38/-50`; `N - G = -2.87 pp`), yet combining them (`BN - B = +3.59 pp`) cut `uncap_unfmt` from `8.48%` down to `3.81%` (`+36` uncapped formatting wins, `+14` both-formatted wins, `0` cap change).
  4. **Pre-registered safety veto caught wrong-box EOS generalization:** Although the stop-logit nudge (`gamma = 1/16`) fired only on verified-correct prefixes, `BN` raised `wrong_box_eos_rate` (`at_W / reached_W`) to `95.78%` (`+3.66 pp` vs `G`, `+5.54 pp` vs `B`), failing the `<= 2 pp` safety gate (`safe = False`), while reducing total wrong boxes reached (`427` vs `470`, `wrong_fmt_eos = 29.89%` vs `32.33%`).

## Arm Table (`n = 1,392` Paired Sealed Draws per Arm, `348` IDs x `2` Draws x `2` Seeds)

| Arm | Strict `pass@1` | Seed `6911` / `6912` | Formatted | `last_int` | `strict \| fmt` | Cap Rate | Mean Len | `wrong_box_eos` | `wrong_fmt_eos` | Train Time (48 steps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `U` (Base) | `28.66%` | `28.74%` / `28.59%` | `47.20%` | `38.36%` | `60.73%` | `33.19%` | `335.1` | `67.22%` | `18.53%` | `0.0s` |
| `G` (GRPO) | `46.26%` | `47.70%` / `44.83%` | `78.59%` | `48.85%` | `58.87%` | `16.59%` | `265.1` | `92.13%` | `32.33%` | `1806.8s` |
| `B` (RB-RLVR) | `42.67%` | `42.53%` / `42.82%` | `71.77%` | `47.84%` | `59.46%` | `19.76%` | `283.4` | `90.25%` | `29.09%` | `1838.5s` |
| `N` (Nudge) | `43.39%` | `43.68%` / `43.10%` | `72.05%` | `47.77%` | `60.22%` | `19.40%` | `271.6` | `89.89%` | `28.66%` | `1804.4s` |
| `BN` (RB+Nudge) | `46.26%` | `45.98%` / `46.55%` | `76.15%` | `49.21%` | `60.75%` | `20.04%` | `281.8` | `95.78%` | `29.89%` | `1846.4s` |

## Paired Bootstrap Contrasts (`PCG64(6999)`, `20,000` Resamples, Bonf-6 Family-95% CI)

| Contrast | Effect (pp) | Bonf-6 Family-95% CI | `both_fmt` | `cap_diff` | `uncap_fmt_diff` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BN - G` | `+0.00` | `[-3.66, +3.74]` | `+9` | `-22` | `+13` |
| `B - G` | `-3.59` | `[-7.54, +0.29]` | `-2` | `-10` | `-38` |
| `N - G` | `-2.87` | `[-6.61, +0.84]` | `-9` | `-12` | `-19` |
| `BN - B` | `+3.59` | `[-0.29, +7.61]` | `+14` | `+0` | `+36` |
| `BN - N` | `+2.87` | `[-0.72, +6.54]` | `+14` | `-5` | `+31` |
| `(BN - B) - (N - G)` | `+6.47` | `[+1.01, +11.93]` | - | - | - |

## Reproduction & Verification (CPU)
```bash
python verify_s69.py --persist-dir out
pytest -q test_s69.py -k "not (test_parser or test_audit or test_synthetic_replay)"
```
The full 13-test suite (`pytest -q test_s69.py`) additionally audits the local MIT `hendrycks_math` split bundle, which is excluded from git by repository data hygiene.
