# Study 36: Content-Free Anchors (CFA), KAS-Native Zero-Softmax Hidden-CFA, Base Self-Replay, and ExpertMuon-Compass Probe on Real `dryrun2-1234`

## Motivation

Studies 29-35 established 20% Base Self-Replay (`#1766`, `#1922`) as the primary anti-forgetting method on real `dryrun2-1234`, while leaving three open questions:
1. Can **Content-Free Anchors (CFA)** (varentropy-weighted embedding MMD^2) or a **KAS-native zero-softmax `Hidden-CFA`** (`w_tilde * ||h_theta - h*||_2^2 / d`, avoiding `O(BTV)` logits and softmax at large vocabulary scale) match or beat Base Self-Replay without keeping a live reference model in GPU memory?
2. How does a controlled `2x2` factorial over `(Loss: Full-Vocab CFA MMD^2 vs Zero-Softmax Hidden-CFA) x (Context: Random Tokens vs Base-Sampled Contexts)` behave on **45-cluster distinct-statement closure** (deduplicating the 147 dev rows to 45 unique prompts) and across `code`, `te`, `math`, and worst-k held-out slices?
3. What does a zero-cost diagnostic probe for routed-expert Muon alignment (`ExpertMuon-Compass`) measure on real `dryrun2-1234`?

## Setup

- **Model:** Real ERA V5 `dryrun2-1234` checkpoint (`step 0` SHA-256 `010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, GQA + 8-expert MoE + KAS v2 head, `V = 131,072`, `d = 512`). Direct pre-head hidden path parity verified (`max_diff = 0.00e+00`).
- **Optimizer:** 100% Muon-only (`adamw_params = 0`, `muon_lr = 4e-3`, `shared_lr = 4e-4`, `muon_wd = 0.1`, `ns_steps = 5`, `skip_zero_grad = True`). Zero live reference model in GPU memory during training; offline 256x256 CFA caches built once in `3.09 s` (vs `149.06 s` for 980 Base Self-Replay sequences).
- **Hardware:** `one cloud GPU` for training and evaluation (`2,074.57 s` total across all 8 arms); `CPU` for unit tests and standalone report verification.

## Results (Step 243, All 8 Arms Complete, 10/10 SHA-256 Verified, All Freeze and Router Gates Passed)

| Arm | Seed | Method / Context | `eval_nll` | `closed /32` | `cl45` (45 unique) | `rep45` | `max_slice` | `worst_3` | `bpb_all` | `>0.05` | `math` | `code` | `te` | `sci` | `anc_r` | `anc_s` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Muon_diff_0pct_s1234` | 1234 | No anchor / no replay | 5.2109 | 25/32 | 31/45 (68.9%) | 37.8% | +0.1188 | +0.0864 | -0.0403 | 4 | +0.1188 | -0.3380 | +0.0591 | +0.0661 | 0.000 | 0.0 s |
| `Muon_diff_SelfReplay20_s1234` | 1234 | 20% Base Self-Replay | 5.1259 | 22/32 | 31/45 (68.9%) | 33.3% | +0.0698 | **+0.0388** | -0.0249 | **1** | **+0.0221** | -0.3016 | +0.0698 | +0.0163 | 0.000 | 0.0 s |
| `Muon_diff_CFA_Rand_VarMMD2_s1234` | 1234 | Full-vocab CFA MMD^2 (`Rand`, `lam=10`) | 5.1992 | 23/32 | 32/45 (71.1%) | 31.1% | +0.0874 | +0.0681 | +0.0028 | 3 | +0.0874 | -0.3160 | +0.0597 | +0.0467 | 0.123 | 26.8 s |
| `Muon_diff_CFA_BaseCtx_VarMMD2_s1234` | 1234 | Full-vocab CFA MMD^2 (`BaseCtx`, `lam=10`) | 5.1117 | 21/32 | 28/45 (62.2%) | 37.8% | +0.0757 | +0.0519 | -0.0198 | **1** | +0.0436 | -0.2898 | +0.0757 | +0.0171 | 0.105 | 26.5 s |
| `Muon_diff_HiddenCFA_Rand_s1234` | 1234 | Zero-softmax `Hidden-CFA` (`Rand`, `lam=1`) | 5.1986 | **25/32** | **33/45 (73.3%)** | **26.7%** | +0.0859 | +0.0666 | -0.0016 | 3 | +0.0859 | **-0.3193** | **+0.0575** | +0.0445 | 0.029 | 26.2 s |
| `Muon_diff_HiddenCFA_BaseCtx_s1234` | 1234 | Zero-softmax `Hidden-CFA` (`BaseCtx`, `lam=1`) | **5.1029** | 23/32 | 28/45 (62.2%) | 42.2% | **+0.0652** | +0.0441 | -0.0353 | **1** | +0.0374 | -0.2950 | +0.0652 | **+0.0142** | 0.033 | 25.8 s |
| `Muon_s36_cfa_winner_s4242` | 4242 | `Hidden-CFA` (`BaseCtx`, `lam=1`, Phase 2) | **5.1192** | **22/32** | 27/45 (60.0%) | 46.7% | +0.0818 | +0.0561 | -0.0180 | 2 | +0.0353 | -0.2909 | +0.0818 | **+0.0140** | 0.034 | 26.0 s |
| `Muon_diff_SelfReplay20_s4242` | 4242 | 20% Base Self-Replay (Phase 2) | 5.1254 | 21/32 | **33/45 (73.3%)** | **28.9%** | **+0.0690** | **+0.0398** | -0.0210 | **1** | **+0.0192** | **-0.2968** | **+0.0690** | +0.0175 | 0.000 | 0.0 s |

## Key Findings & Decisions

1. **Zero-softmax `Hidden-CFA` strictly beats full-vocab `CFA MMD^2` under both context distributions:** Under both `Rand` and `BaseCtx`, `Hidden-CFA` improved `eval_nll`, `max_slice`, `worst_3`, `bpb_all`, `math`, `code`, `te`, and `sci` over full-vocab `CFA MMD^2` without materializing `[B, T, V]` logits or softmax during anchoring (eliminating the `O(BTV)` head memory bottleneck at large vocabulary scale).
2. **2-seed replication keeps `SelfReplay20` as primary SFT default and `Hidden-CFA (Rand)` as zero-softmax anchoring primitive:** `HiddenCFA_BaseCtx` won teacher-forced NLL on both seeds (`5.1029/5.1192` vs `5.1259/5.1254`), but pinning hidden states on non-closing base prose hurt distinct-statement closure (`cl45 = 62.2%/60.0%` vs `68.9%/73.3%`), raised repetition (`rep45 = 42.2%/46.7%` vs `33.3%/28.9%`), and regressed `s4242` `max_slice` (`+0.0818` vs `+0.0690`). By contrast, `HiddenCFA_Rand` avoided prose bias completely (`cl45 = 73.3%`, `rep45 = 26.7%`, `te = +0.0575`, `code = -0.3193`) with zero base generation and zero softmax.
3. **Zero-cost `ExpertMuon-Compass` probe exposes an early-vs-late phase transition:** Across `375-381` active routed matrices on Arm 1, `prod_p2p` ranged `0.453-0.676` (non-trivial), `alpha_e_mean` ranged `0.924-0.945` (`-5.5%` to `-7.6%` systematic LR shrink confound), and `corr(c_e, ||G_e||_F)` was **negative early** (`-0.279` at step 1, `-0.312` at step 10) before flipping positive late (`+0.234` at step 122, `+0.085` at step 243). Enabling Compass during early SFT would suppress the fastest-learning domain experts unless warmup-gated and LR-matched.

## Scope & Unmeasured Items

- `router_alignment_probe` matched no DR2 router module name and logged empty step records; that sub-probe remains unmeasured.
- Results are on real `dryrun2-1234` (GQA + 8-expert MoE + KAS v2 over 243 SFT steps); transfer to ERA V5's 3:1 Gated DeltaNet backbone at the production scale TSAI sets and higher `Rand` `lambda` sweeps remain open.

## Verification Commands (`CPU`)

```bash
python -m pytest -q teams/10-post-training/results/study36_cfa_vs_selfreplay_muon_dr2/test_s36.py
python teams/10-post-training/results/study36_cfa_vs_selfreplay_muon_dr2/verify_study36.py
```
