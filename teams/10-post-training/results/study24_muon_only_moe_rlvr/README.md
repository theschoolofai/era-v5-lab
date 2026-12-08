# Study 24: Muon-Only Operating Regime in MoE RLVR (`muon_lr` Scaling and Shared-Expert Freeze on External Surrogate `Qwen1.5-MoE-A2.7B-Chat`)

## Summary

Following the V5 Muon-only decision across all training stages (including RL at the production scale TSAI sets), `teams/10-post-training/rl-loop/train.py` currently defaults `muon_lr` to `t["lr"]` (`1x` the AdamW learning rate). Study 24 measures the Muon-only RLVR operating regime (`100%` Muon on trainable 2D matrices, `0` AdamW states, `R3-idx` exact route replay + `TIS` + `Dr. GRPO`, `12` RL steps, `seed=7777`, `1` seed, `0` MBPP training rows, `64` held-out `rl-code-v1` problems x `4` rollouts = `256` completions per arm, `one cloud GPU`):

1. **`rl-loop/train.py`'s `1x` `muon_lr` fallback stalls (`1` seed):** At `muon_lr=1e-5` (`Muon_1e5_WithShared`, `168` 2D matrices), `pass@1` stayed at `2.34%` (`6/256`, `+0.39 pp` vs `Base` `1.95%`, 95% CI `[+0.00, +1.17]`, `+1/-0` problems) with `27.34%` extraction and tiny update displacement (`||Delta W||_F=0.008`, `Delta_RMS=3.48e-7`).
2. **Scaling `muon_lr` by `10x-30x` unlocks live MoE RLVR learning (`1` seed):**
   - `Muon_1e4_WithShared` (`10x`): `7.03%` pass@1 (`18/256`), `14.06%` pass@4 (`9/64`), `83.59%` extraction, `0.00%` truncation (`+5.08 pp` vs `Base`, 95% CI `[+1.95, +8.98]`, `+8/-0`; `+4.69 pp` vs `Muon_1e5`, 95% CI `[+1.56, +8.59]`, `+8/-1`).
   - `Muon_3e4_WithShared` (`30x`): `7.81%` pass@1 (`20/256`), `15.62%` pass@4 (`10/64`), `94.14%` extraction, `0.00%` truncation (`+5.86 pp` vs `Base`, 95% CI `[+1.95, +10.55]`, `+9/-0`; `+5.47 pp` vs `Muon_1e5`, 95% CI `[+1.56, +10.16]`, `+9/-1`).
3. **Freezing MoE shared experts transfers constructively to Muon-only RLVR (`1` seed):** `Muon_3e4_FreezeShared` (`96` 2D matrices; all `72` `shared_expert.{gate,up,down}_proj` matrices bit-frozen and SHA-256 verified, `43%` fewer trainable matrices, `45%` smaller `||Delta W||_F` `0.329` vs `0.602`) reached `8.98%` pass@1 (`23/256`), `18.75%` pass@4 (`12/64`), `94.53%` extraction, `0.00%` truncation, and `6` mixed groups / `10` updates (`+7.03 pp` vs `Base`, 95% CI `[+3.12, +11.72]`, `+11/-0`; `+6.64 pp` vs `Muon_1e5`, 95% CI `[+2.73, +11.33]`, `+11/-1`). Against `Muon_3e4_WithShared`, the contrast is `+1.17 pp` (95% CI `[-1.95, +4.30]`, `+5/-3` problems), which is directionally positive on this single seed and overlaps zero.

## External-Surrogate Scope and Transfer Limits

- **External surrogate only:** All runs used `Qwen/Qwen1.5-MoE-A2.7B-Chat` (pinned revision `5077a4551293778152354f30519622854b3864be`, `W8-NoGate-NoShared` rollout quantization, routed experts frozen) on `rl-code-v1` (`0` MBPP rows), single training seed (`7777`), `12` RL steps.
- **What transfers vs what needs native verification:** The `1x` `muon_lr` under-stepping trap (`1e-5` vs `1e-4`/`3e-4`) is a general spectral-norm scaling effect and directly motivates setting an explicit `muon_lr` (`10x-30x` above a typical AdamW RL rate) when running `rl-loop/train.py` with `optimizer: hybrid_muon`. Both the exact optimal `muon_lr` and the `FreezeShared` vs `WithShared` ordering (`+1.17 pp`, CI crossing zero) require multi-seed confirmation on native V5 checkpoints at the production scale TSAI sets.

## Verified Held-Out Results (`1` Seed `7777`, `64` Problems x `4` = `256` Rollouts per Arm)

| Arm (`12` RL steps, `R3-idx` + `TIS` + `Dr. GRPO`) | `muon_lr` | Trainable 2D Matrices | `pass@1` | `pass@4` | Extraction | Trunc | Mixed / Upd | `||Delta W||_F` | `Delta_RMS` | `srank` | Paired vs `Base` (`p@1`, 95% CI, `+g/-l`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Base` (pinned anchor) | `0` | `0` | `1.95%` (`5/256`) | `4.69%` (`3/64`) | `28.52%` | `0.00%` | `0 / 0` | `0.000` | `0.00e+00` | `0.00` | - |
| `Muon_1e5_WithShared` (`1x` default) | `1e-5` | `168` | `2.34%` (`6/256`) | `6.25%` (`4/64`) | `27.34%` | `0.00%` | `2 / 4` | `0.008` | `3.48e-07` | `122.23` | `+0.39 pp` `[+0.00, +1.17]` (`+1/-0`) |
| `Muon_1e4_WithShared` (`10x`) | `1e-4` | `168` | `7.03%` (`18/256`) | `14.06%` (`9/64`) | `83.59%` | `0.00%` | `4 / 8` | `0.212` | `7.62e-06` | `236.21` | `+5.08 pp` `[+1.95, +8.98]` (`+8/-0`) |
| `Muon_3e4_WithShared` (`30x`) | `3e-4` | `168` | `7.81%` (`20/256`) | `15.62%` (`10/64`) | `94.14%` | `0.00%` | `4 / 8` | `0.602` | `2.17e-05` | `213.00` | `+5.86 pp` `[+1.95, +10.55]` (`+9/-0`) |
| `Muon_3e4_FreezeShared` (`30x`, shared frozen) | `3e-4` | `96` | `8.98%` (`23/256`) | `18.75%` (`12/64`) | `94.53%` | `0.00%` | `6 / 10` | `0.329` | `3.04e-05` | `135.55` | `+7.03 pp` `[+3.12, +11.72]` (`+11/-0`) |

## Key Paired Contrasts (`10,000` Problem-Cluster Bootstrap Resamples, `1` Seed `7777`)

- `Muon_1e4_WithShared` vs `Muon_1e5_WithShared`: `+4.69 pp` pass@1 (`[+1.56, +8.59]`, `+8/-1` problems), `+7.81 pp` pass@4 (`[+0.00, +15.62]`).
- `Muon_3e4_WithShared` vs `Muon_1e5_WithShared`: `+5.47 pp` pass@1 (`[+1.56, +10.16]`, `+9/-1` problems), `+9.38 pp` pass@4 (`[+1.56, +18.75]`).
- `Muon_3e4_FreezeShared` vs `Muon_1e5_WithShared`: `+6.64 pp` pass@1 (`[+2.73, +11.33]`, `+11/-1` problems), `+12.50 pp` pass@4 (`[+3.12, +21.88]`).
- `Muon_3e4_FreezeShared` vs `Muon_3e4_WithShared`: `+1.17 pp` pass@1 (`[-1.95, +4.30]`, `+5/-3` problems), `+3.12 pp` pass@4 (`[-3.12, +9.38]`).

## Files and Verification

- `muon_learner_s24.py`: Muon-only RLVR learner (`100%` `hybrid_optim.Muon`, zero AdamW states, SHA-256 frozen routed/shared gates, displacement diagnostics).
- `out/*.json` & `SHA256SUMS.txt`: `8` checksum-verified aggregate JSON reports (no `generations.jsonl`, no weights, `0` MBPP rows).
- `verify_study24.py`: Re-verifies all `8/8` SHA-256 digests, `Base` parity, frozen-weight SHA-256 gates, Muon-only routing, and the exact `10,000`-resample paired bootstrap in `paired.json`.

```bash
python teams/10-post-training/results/study24_muon_only_moe_rlvr/verify_study24.py
```
