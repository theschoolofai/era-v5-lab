# Study 53: Interior-Depth vs Final-Layer Zero-Generation `Hidden-CFA` on Native ERA V5 `dryrun2-1234`

## Motivation & Hypotheses

Prior DR2 studies (`#2172`, `#2175`, `#2185`) applied zero-softmax, zero-generation `Hidden-CFA` exclusively to the **final post-norm hidden state (`block_7`, `100%` depth)**. Depth-wise policy-divergence analysis (`arXiv:2612.28238`, Depth-MOPD, Dec 2026) reports that representation divergence during post-training adaptation peaks inside **middle-to-late interior transformer layers (`60%-80%` depth)** rather than at the final output layer.

Study 53 directly tests whether native Muon-pretrained ERA V5 `dryrun2-1234` exhibits an interior representation-drift peak under final-layer `Hidden-CFA`, and whether anchoring interior blocks (`block_5` = `75%` depth, `block_4` = `62.5%` depth) or dual-depth (`block_5 + block_7`) improves the retention-closure trade-off over final-layer-only `Hidden-CFA` across two seeds without extra generation or softmax cost.

### Hypotheses (All Trained Arms: 100% Muon-Only, `muon_lr=0.0055 / shared_lr=0.00055`, `Warmup61 ExpertMuon-Compass`, `lambda=10.0`)
- **H1 (Interior Drift Bulge):** Under `HCFA_FinalL8` (`block_7`), layerwise relative L2 hidden drift peaks strictly inside the interior (`block_3..block_6`) at `> 1.25x` the `block_7` drift across both seeds (`1234` and `4242`).
- **H2 (Single-Interior Depth Sweep):** Compare `HCFA_IntL6` (`block_5`, `75%`) and `HCFA_IntL5` (`block_4`, `62.5%`) against `HCFA_FinalL8` (`block_7`) on `eval_nll`, `45`-cluster closure (`cl45`), `rep45`, `max_slice`, `code`, `te`, and the full 8-block drift profile.
- **H3 (Multi-Depth Synergy `block_5 + block_7`):** Equal-weighted, variance-matched dual-depth `HCFA_MultiL6L8` (`target_blocks=(5, 7)`) suppresses both the interior drift bulge and downstream drift simultaneously, improving loss and retention over `HCFA_FinalL8` on the Phase-1 selection seed (`1234`) and on the independent seed-2 confirmation (`HCFA_BestInt_s4242`) at comparable single-run wall time.

## Setup

- **Backbone:** Real Muon-pretrained ERA V5 `dryrun2-1234` (`8` blocks `lm.blocks[0..7]`, step `1221`, model state SHA-256 `35c4e24455e04c4e...`, pinned step-zero Base SHA-256 identical to Studies 26-48).
- **Optimizer & Scope:** 100% Muon-only (`0` AdamW states, `ns_steps=5`, `wd=0.1`, `muon_lr=0.0055`, `shared_lr=0.00055`) + `Warmup61 ExpertMuon-Compass` (`compass_applied_steps == 183` on all 6 trained arms; `frozen_sha256`, `router_checksum`, `router_bias_checksum` all pass). `0` MBPP overlap, `0` base rollout generations.
- **Variance-Matched Multi-Depth Cache (`depth_cfa_s53.py`):** Offline `@torch.no_grad()` cache of `256 x 256` random non-marker token IDs (`w_tilde` varentropy weights matching `cfa_s36.py`). On real `dryrun2-1234`, raw pre-final-norm mean-square hidden norm is `44.63x` larger at `block_5` (`37.20`) and `31.09x` larger at `block_4` (`25.91`) than post-norm `block_7` (`0.833`); dividing each block's weighted MSE by `scale_denom[idx] = base_layer_ms[idx] / base_layer_ms[7]` matches `cfa_s36.py` exactly on `target_blocks=(7,)` (`scale_denom[7] = 1.0`) while preventing a `45x` interior loss explosion.
- **Hardware:** `one cloud GPU`, `status: "DONE"`, `7/7` arms COMPLETE (`Base` + 6 trained arms), `8/8` SHA-256 verified JSONs in `out/SHA256SUMS.txt`.

## Measured Results (`out/`, Step `243`, All 7 Arms)

| Arm | Seed | Target Blocks | `eval_nll` | `cl32` | `cl45` (`45`) | `rep45` | `delta_bpb_all` | `max_slice` (`math`) | `en` BPB | `code` BPB | `te` BPB | `>0.05` slices | `anc_r` | `peak_b` (`p2f`) | Wall (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Base` | `n/a` | `-` | `5.7321` | `0/32` | `0/45` | `-` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `+0.0000` | `0/15` | `0.000` | `-` | `0.0` |
| `HCFA_FinalL8_lam10_s1234` | `1234` | `(7,)` | `5.1659` | `26/32` | `33/45 (73.3%)` | `40.0%` | `-0.0062` | `+0.0716` | `+0.0512` | `-0.3328` | `+0.0351` | `2/15` | `0.497` | `b4 (1.60x)` | `1378.6` |
| `HCFA_IntL6_lam10_s1234` | `1234` | `(5,)` | **`5.1577`** | **`29/32`** | `37/45 (82.2%)` | **`31.1%`** | `-0.0190` | `+0.0752` | `+0.0581` | `-0.3745` | `+0.0600` | `3/15` | `0.432` | `b7 (1.00x)` | `1363.5` |
| `HCFA_IntL5_lam10_s1234` | `1234` | `(4,)` | `5.1618` | `28/32` | **`38/45 (84.4%)`** | **`31.1%`** | **`-0.0226`** | `+0.0841` | `+0.0628` | **`-0.3754`** | `+0.0672` | `3/15` | `0.332` | `b7 (1.00x)` | `1368.1` |
| **`HCFA_MultiL6L8_lam10_s1234`** | `1234` | **`(5, 7)`** | `5.1600` | `26/32` | `37/45 (82.2%)` | `33.3%` | `-0.0100` | **`+0.0684`** | **`+0.0489`** | `-0.3424` | **`+0.0315`** | **`1/15`** | `0.448` | `b3 (1.47x)` | `1378.2` |
| `HCFA_FinalL8_lam10_s4242` | `4242` | `(7,)` | `5.1956` | **`30/32`** | **`38/45 (84.4%)`** | **`24.4%`** | `-0.0098` | `+0.0690` | `+0.0510` | `-0.3363` | `+0.0343` | `2/15` | `0.514` | `b4 (1.54x)` | `1375.6` |
| **`HCFA_BestInt_s4242` (`MultiL6L8`)** | `4242` | **`(5, 7)`** | **`5.1898`** | `28/32` | `35/45 (77.8%)` | `33.3%` | **`-0.0127`** | **`+0.0658`** | **`+0.0490`** | **`-0.3455`** | **`+0.0294`** | **`1/15`** | `0.454` | `b3 (1.40x)` | **`1364.7`** |

### Full 8-Block Layerwise Hidden Drift (`64 x 256` Disjoint Probe, FP64 Relative L2)

| Arm | `block_0` | `block_1` | `block_2` | `block_3` | `block_4` | `block_5` | `block_6` | `block_7` | `peak / final` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HCFA_FinalL8_s1234` (`(7,)`) | `0.133` | `0.166` | `0.181` | `0.190` | **`0.193`** | `0.186` | `0.164` | `0.121` | `1.597x` |
| `HCFA_IntL6_s1234` (`(5,)`) | `0.111` | `0.134` | `0.142` | `0.144` | `0.142` | `0.130` | `0.183` | **`0.231`** | `1.000x` |
| `HCFA_IntL5_s1234` (`(4,)`) | `0.104` | `0.123` | `0.127` | `0.126` | `0.122` | `0.199` | `0.260` | **`0.306`** | `1.000x` |
| **`HCFA_MultiL6L8_s1234` (`(5,7)`)** | **`0.119`** | **`0.144`** | **`0.154`** | **`0.158`** | **`0.155`** | **`0.143`** | **`0.136`** | **`0.107`** | `1.467x` |
| `HCFA_FinalL8_s4242` (`(7,)`) | `0.133` | `0.166` | `0.181` | `0.192` | **`0.197`** | `0.191` | `0.171` | `0.128` | `1.535x` |
| **`HCFA_BestInt_s4242` (`(5,7)`)** | **`0.119`** | **`0.145`** | **`0.154`** | **`0.159`** | **`0.159`** | **`0.149`** | **`0.143`** | **`0.114`** | `1.401x` |

## Key Findings & Verdicts

1. **H1 confirmed on both seeds:** Under final-layer `HCFA_FinalL8`, drift bulges inside the interior at `block_4` (`62.5%` depth) to `1.597x` (`s1234`) and `1.535x` (`s4242`) of the `block_7` drift.
2. **H2 exposes an interior-bulge vs downstream-slingshot mechanism:** Single-interior anchoring (`block_5` or `block_4`) eliminates the interior bulge (`0.193 -> 0.144 -> 0.127`) and boosts chat/code adaptation (`cl45: 73.3% -> 82.2% -> 84.4%`, `code: -0.3328 -> -0.3754 bpb`, `delta_bpb_all: -0.0062 -> -0.0226`), but lets unanchored downstream blocks swing (`block_7` drift `0.121 -> 0.231 -> 0.306`), hurting `math` (`+0.0716 -> +0.0841`), `en`, and `te` (`+0.0351 -> +0.0672`, `3/15 > 0.05`).
3. **H3 on `s1234` selection vs independent `s4242` replication:** Because `HCFA_MultiL6L8` was selected from the three `s1234` interior/multi arms as the lowest `max_slice` meeting `cl45 >= 75%`, `s1234` is in-sample selection and **`s4242` (`HCFA_BestInt_s4242` vs `HCFA_FinalL8_lam10_s4242`) is the independent out-of-sample check**. On that independent `s4242` seed, `MultiL6L8` replicated every loss, retention, and drift gain over `FinalL8`: `eval_nll` (`5.1898` vs `5.1956`), `max_slice` (`+0.0658` vs `+0.0690`), `>0.05` slices (halved `1/15` vs `2/15`, clearing `en` below `+0.050` at `+0.0490` vs `+0.0510`), `delta_bpb_all` (`-0.0127` vs `-0.0098`), `code` (`-0.3455` vs `-0.3363`), `te` (`+0.0294` vs `+0.0343`), and every block's drift `block_0..block_7` (`-19%` peak drift, `-11%` even at `block_7` despite half the nominal weight). However, on `s4242`, `MultiL6L8` **trailed `FinalL8` on greedy closure and repetition** (`cl45 = 35/45 = 77.8%` vs `38/45 = 84.4%`, `rep45 = 33.3%` vs `24.4%`; `s1234` was `+8.9 pp` higher for `MultiL6L8`, giving 2-seed mean `80.0%` vs `78.9%`). Single-run wall times were within `~1%` (`1378.2s` / `1364.7s` vs `1378.6s` / `1375.6s`).
4. **Scope & transfer limits:** Measured on `8`-block native `dryrun2-1234` (`243` SFT steps); confirm the `75% + 100%` depth pairing on Dry Run 3 and at the production scale TSAI sets.

## Verification Commands & Evidence

All shared pure-Python DR2 runner dependencies (`modal_s12`, `modal_s16`, `study_s18`, `study_s26`, `study_s29`, `cfa_s36`, `study_s36`, `compass_s39`, `study_s39`, and their support modules) are bundled directly in this study folder (same pattern as `#2171`), so `study_s53.py`, `_make_arm53_class()`, `test_s53.py`, and `verify_s53.py` run 100% standalone directly on `origin/main` with zero unmerged branch dependencies:

```bash
python3 -m pytest -q teams/10-post-training/results/study53_dr2_interior_depth_hiddencfa/test_s53.py
python3 teams/10-post-training/results/study53_dr2_interior_depth_hiddencfa/verify_s53.py teams/10-post-training/results/study53_dr2_interior_depth_hiddencfa/out
```
