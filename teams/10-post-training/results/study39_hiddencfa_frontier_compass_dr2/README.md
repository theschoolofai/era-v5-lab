# Study 39: Zero-Softmax Hidden-CFA (Rand) Strength Frontier and Causal ExpertMuon-Compass on Real dryrun2-1234

## Objective

Directly test the two open mechanisms from Study 36 on real Muon-pretrained `dryrun2-1234` (100% Muon-only, 408 `g5_mlp` matrices + 9 marker rows, 243 steps, 0 MBPP):
1. **Zero-softmax, zero-generation `Hidden-CFA (Rand)` strength frontier (`lambda = 4.0, 10.0`):** Can scaling random-token hidden-state anchoring beat Study 36's `SelfReplay20` worst-slice retention without any base-model generation or full-vocab softmax?
2. **Causal per-layer `ExpertMuon-Compass`:** Does zero-extra-state per-layer expert alignment (`Compass_Naive` `step>=1` at `4e-3`, and `Compass_Warmup61` `step>=61` at LR-matched `4.25e-3`) improve generative turn closure and repetition over an exact LR-matched plain Muon control (`4.25e-3`)?

## Measured Results (`out/`, Step 243, All Freeze/Router/Bias Gates Pass)

| Arm | Seed | Eval NLL | `cl32` | `cl45` (`45` clusters) | `rep45` | `max_slice` | `math` BPB | `code` BPB | `te` BPB | `>0.05` | `anc_r` | Compass (`steps`, `alpha`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Study 36 (`#2167`) ref: `Muon_diff_0pct`* | `1234` | `5.2109` | `25/32` | `31/45 (68.9%)` | `37.8%` | `+0.1188` | `+0.1188` | `-0.3380` | `+0.0591` | `4/15` | `0.000` | `off` |
| *Study 36 (`#2167`) ref: `SelfReplay20`* | `1234` | `5.1259` | `22/32` | `31/45 (68.9%)` | `33.3%` | `+0.0698` | `+0.0221` | `-0.3016` | `+0.0698` | `1/15` | `0.000` | `off` |
| *Study 36 (`#2167`) ref: `SelfReplay20`* | `4242` | `5.1254` | `21/32` | `33/45 (73.3%)` | `28.9%` | `+0.0690` | `+0.0192` | `-0.2968` | `+0.0690` | `1/15` | `0.000` | `off` |
| `Muon_HiddenCFA_Rand_lam4_s1234` | `1234` | `5.1865` | `20/32` | `29/45 (64.4%)` | `40.0%` | `+0.0721` | `+0.0721` | `-0.3199` | `+0.0432` | `1/15` | `0.160` | `off` |
| `Muon_HiddenCFA_Rand_lam10_s1234` | `1234` | `5.1751` | `24/32` | `31/45 (68.9%)` | `35.6%` | `+0.0601` | `+0.0601` | `-0.3214` | `+0.0332` | `1/15` | `0.481` | `off` |
| `Muon_s39_winner_s4242` (`lam10`) | `4242` | `5.1943` | `16/32` | `23/45 (51.1%)` | `57.8%` | `+0.0594` | `+0.0594` | `-0.3184` | `+0.0320` | `1/15` | `0.477` | `off` |
| `Muon_Compass_Naive_4e3_s1234` | `1234` | `5.2030` | `25/32` | `33/45 (73.3%)` | `35.6%` | `+0.1090` | `+0.1090` | `-0.3372` | `+0.0572` | `4/15` | `0.000` | `243`, `0.882` |
| `Muon_Compass_Warmup61_4p25e3_s1234` | `1234` | `5.2079` | `24/32` | `33/45 (73.3%)` | `26.7%` | `+0.1190` | `+0.1190` | `-0.3413` | `+0.0637` | `4/15` | `0.000` | `183`, `0.883` |
| `Muon_Plain_4p25e3_ctrl_s1234` | `1234` | `5.2111` | `25/32` | `31/45 (68.9%)` | `37.8%` | `+0.1248` | `+0.1248` | `-0.3392` | `+0.0670` | `4/15` | `0.000` | `off` |

## Key Findings and Decision

1. **Zero-softmax, zero-generation `Hidden-CFA (Rand, lambda=10.0)` observed lower worst-slice forgetting than `#2167` `SelfReplay20` on both seeds (`+0.0601` / `+0.0594` vs `+0.0698` / `+0.0690`, both `1/15` slices `>0.05`).** This `~0.01 bpb` margin is a single-run observation over 15 aggregate slices (no per-document bootstrap). It also lowered Telugu regression (`+0.0332` / `+0.0320` vs `+0.0698` / `+0.0690`) and code BPB (`-0.3214` / `-0.3184` vs `-0.3016` / `-0.2968`) at `+31s` anchor wall with zero base generation and zero softmax.
2. **Honest two-seed closure caveat:** On `s1234`, `Hidden-CFA (Rand, lam=10.0)` matched `SelfReplay20` on 45-cluster closure (`31/45 = 68.9%`), but on `s4242` closure dropped to `23/45 (51.1%)` (`rep45 = 57.8%`) vs `SelfReplay20_s4242`'s `33/45 (73.3%)` (`rep45 = 28.9%`, Fisher `p = 0.050`). Keep `SelfReplay20` as the primary two-seed DR2 SFT default when base generation is available; treat `Hidden-CFA (Rand, lam=10.0)` as a zero-generation retention option subject to this `s4242` closure deficit.
3. **Causal per-layer `ExpertMuon-Compass` (`Warmup61`, `1` seed `1234`, zero extra optimizer state):** Against LR-matched `Plain_4p25e3_ctrl`, `Compass_Warmup61` (`step>=61`, `4.25e-3`) had higher `cl45` (`33/45` vs `31/45`, Fisher `p = 0.82`), lower `rep45` (`12/45 = 26.7%` vs `17/45 = 37.8%`, `-11.1 pp` = 5 clusters, Fisher `p = 0.37`), lower `code` (`-0.3413` vs `-0.3392`), and lower `max_slice` (`+0.1190` vs `+0.1248`), while `cl32` was slightly lower (`24/32` vs `25/32`; `1` seed, no CI). Optimizer telemetry shows nonzero step overhead (`optim_seconds = 10.49 s` vs `5.07 s`, `optim_share = 14.2%` vs `7.4%`, `train_seconds = 73.65 s` vs `68.14 s`) while total arm wall including eval was `352.20 s` vs `352.27 s`. `Compass_Naive` (`4e-3`) is not LR-matched to `Plain_4p25e3_ctrl` (`4.25e-3`), added `+6.8 s` total arm wall (`359.04 s` vs `352.27 s`), and had slightly worse code BPB (`-0.3372` vs `-0.3392`).

## Reproduction and Offline Verification

```bash
python -m pytest -q teams/10-post-training/results/study39_hiddencfa_frontier_compass_dr2/test_s39.py
python teams/10-post-training/results/study39_hiddencfa_frontier_compass_dr2/verify_study39.py
```

Transfer limit: measured on `dryrun2-1234` (243 steps, 2 seeds for `Hidden-CFA lam=10`, 1 seed for Compass); validation at the production scale TSAI sets awaits native checkpoint delivery.
