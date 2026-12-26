# Study 24: Muon-Only Operating Regime in MoE RLVR (`muon_lr` Scaling and Shared-Expert Freeze on External Surrogate `Qwen1.5-MoE-A2.7B-Chat`)

## Summary

Study 24 measures the Muon-only RLVR operating regime (`100%` Muon on trainable 2D matrices, `0` AdamW states, `R3-idx` exact route replay + `TIS` + `Dr. GRPO`, `12` RL steps, `seed=7777`, `1` seed, `0` MBPP training rows, `64` held-out `rl-code-v1` problems x `4` rollouts = `256` completions per arm, `one cloud GPU`):

1. **The `1e-5` arm differed from Base by one problem (`1` seed).** At `muon_lr=1e-5` (`Muon_1e5_WithShared`, `168` 2D matrices), `pass@1` was `2.34%` (`6/256`, vs `Base` `1.95%`, `5/256`; `+0.39 pp`, unadjusted 95% problem-bootstrap CI `[+0.00, +1.17]` with lower bound `0.00`, `+1/-0` problems) with `27.34%` extraction, `1.56%` truncation (`4/256`), and tiny update displacement (`||Delta W||_F=0.008`, `Delta_RMS=3.48e-7`).
2. **In this single training seed, the `10x` and `30x` arms scored higher on the same `64` held-out problems (unadjusted paired problem-bootstrap 95% CI excludes `0`; training-seed variance not measured), driven primarily by extractability.** Extraction rose from `27.3%-28.5%` (`Base`/`1e-5`) to `83.6%-94.5%` (`1e-4`/`3e-4`), while pass rate among extractable completions stayed nearly flat (`Base 5/73 = 6.8%`, `1e-5 6/70 = 8.6%`, `1e-4 18/214 = 8.4%`, `3e-4 20/241 = 8.3%`, `Freeze 23/242 = 9.5%`, assuming `extractable` denotes extracted code in the historical runtime). Truncation also increased on the higher-rate arms relative to `Base` (`0.78%`, `2/256`):
   - `Muon_1e4_WithShared` (`10x`): `7.03%` pass@1 (`18/256`), `14.06%` pass@4 (`9/64`), `83.59%` extraction, `3.52%` truncation (`9/256`) (`+5.08 pp` vs `Base`, unadjusted 95% CI `[+1.95, +8.98]`, `+8/-0`; `+4.69 pp` vs `Muon_1e5`, unadjusted 95% CI `[+1.56, +8.59]`, `+8/-1`).
   - `Muon_3e4_WithShared` (`30x`): `7.81%` pass@1 (`20/256`), `15.62%` pass@4 (`10/64`), `94.14%` extraction, `1.17%` truncation (`3/256`) (`+5.86 pp` vs `Base`, unadjusted 95% CI `[+1.95, +10.55]`, `+9/-0`; `+5.47 pp` vs `Muon_1e5`, unadjusted 95% CI `[+1.56, +10.16]`, `+9/-1`).
3. **The shared-expert freeze contrast was inconclusive (`1` seed).** `Muon_3e4_FreezeShared` (`96` 2D matrices; all `72` `shared_expert.{gate,up,down}_proj` matrices bit-frozen and SHA-256 verified, `43%` fewer trainable matrices, `45%` smaller `||Delta W||_F` `0.329` vs `0.602`) reached `8.98%` pass@1 (`23/256`), `18.75%` pass@4 (`12/64`), `94.53%` extraction, `2.73%` truncation (`7/256`), and `6` mixed groups / `10` updates (`+7.03 pp` vs `Base`, unadjusted 95% CI `[+3.12, +11.72]`, `+11/-0`; `+6.64 pp` vs `Muon_1e5`, unadjusted 95% CI `[+2.73, +11.33]`, `+11/-1`). Against `Muon_3e4_WithShared`, the contrast is `+1.17 pp` (unadjusted 95% CI `[-1.95, +4.30]`, `+5/-3` problems), which includes zero.

## External-Surrogate Scope and Transfer Limits

- **External surrogate only:** All runs used `Qwen/Qwen1.5-MoE-A2.7B-Chat` (pinned revision `ec052fda178e241c7c443468d2fa1db6618996be`, `W8-NoGate-NoShared` rollout quantization, routed experts frozen) on `rl-code-v1` (`0` MBPP rows), single training seed (`7777`), `12` RL steps.
- The routed expert matrices remained bit-frozen in all arms. `FreezeShared` also froze the three projections in each shared expert. Every trained arm included `mlp.gate.weight`, `mlp.shared_expert_gate.weight`, and attention `q_proj.weight` and `v_proj.weight`. `R3-idx` replay fixes the teacher expert indices at captured positions and uses live gate probabilities for the corresponding weights. The freeze checks cover the routed and shared expert matrices.
- Main's [Muon learning-rate warning](https://github.com/theschoolofai/era-v5-lab/pull/1739) applies when `muon_lr` is omitted or when the explicit value is both at most `2e-5` and at most twice `lr`, for the Muon optimizer options. The study motivates calibrating an explicit rate. The best production rate and shared-expert freeze effect still require native V5 measurements across seeds.

## Verified Held-Out Results (`1` Seed `7777`, `64` Problems x `4` = `256` Rollouts per Arm)

| Arm (`12` RL steps, `R3-idx` + `TIS` + `Dr. GRPO`) | `muon_lr` | 2D Matrices in Training | `pass@1` | `pass@4` | Extraction | Trunc (`out/`) | Mixed / Upd | `||Delta W||_F` | `Delta_RMS` | `srank` | Paired vs `Base` (`p@1`, unadj. 95% CI, treatment view `+g/-l`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Base` (pinned anchor) | `0` | `0` | `1.95%` (`5/256`) | `4.69%` (`3/64`) | `28.52%` | `0.78%` (`2/256`) | `0 / 0` | `0.000` | `0.00e+00` | `0.00` | - |
| `Muon_1e5_WithShared` (`1x`) | `1e-5` | `168` | `2.34%` (`6/256`) | `6.25%` (`4/64`) | `27.34%` | `1.56%` (`4/256`) | `2 / 4` | `0.008` | `3.48e-07` | `122.23` | `+0.39 pp` `[+0.00, +1.17]` (`+1/-0`) |
| `Muon_1e4_WithShared` (`10x`) | `1e-4` | `168` | `7.03%` (`18/256`) | `14.06%` (`9/64`) | `83.59%` | `3.52%` (`9/256`) | `4 / 8` | `0.212` | `7.62e-06` | `236.21` | `+5.08 pp` `[+1.95, +8.98]` (`+8/-0`) |
| `Muon_3e4_WithShared` (`30x`) | `3e-4` | `168` | `7.81%` (`20/256`) | `15.62%` (`10/64`) | `94.14%` | `1.17%` (`3/256`) | `4 / 8` | `0.602` | `2.17e-05` | `213.00` | `+5.86 pp` `[+1.95, +10.55]` (`+9/-0`) |
| `Muon_3e4_FreezeShared` (`30x`, shared frozen) | `3e-4` | `96` | `8.98%` (`23/256`) | `18.75%` (`12/64`) | `94.53%` | `2.73%` (`7/256`) | `6 / 10` | `0.329` | `3.04e-05` | `135.55` | `+7.03 pp` `[+3.12, +11.72]` (`+11/-0`) |

*Sign convention:* `+g/-l` in the table is written from the treatment arm's perspective; in `out/paired.json`, `gained` and `lost` are counted from the first-listed arm (for example, `Base vs Muon_1e4_WithShared` records `gained=0, lost=8`).

## Key Paired Contrasts (`10,000` Problem-Cluster Bootstrap Resamples, Unadjusted, `1` Seed `7777`)

*Multiplicity note:* Ten pairwise contrasts are reported in `out/paired.json` without multiplicity adjustment (training-seed variance is not measured). Exact two-sided problem-discordance sign tests against `Base` give `p = 0.0078` (`1e-4`), `p = 0.0039` (`3e-4`), and `p = 0.00098` (`FreezeShared`), which survive Holm correction across the four vs-Base comparisons; `1e-5` vs `1e-4` (`p = 0.039`) and `1e-5` vs `3e-4` (`p = 0.021`) do not survive Holm across all ten pairs.

- `Muon_1e4_WithShared` vs `Muon_1e5_WithShared`: `+4.69 pp` pass@1 (`[+1.56, +8.59]`, `+8/-1` problems), `+7.81 pp` pass@4 (`[+0.00, +15.62]`).
- `Muon_3e4_WithShared` vs `Muon_1e5_WithShared`: `+5.47 pp` pass@1 (`[+1.56, +10.16]`, `+9/-1` problems), `+9.38 pp` pass@4 (`[+1.56, +18.75]`).
- `Muon_3e4_FreezeShared` vs `Muon_1e5_WithShared`: `+6.64 pp` pass@1 (`[+2.73, +11.33]`, `+11/-1` problems), `+12.50 pp` pass@4 (`[+3.12, +21.88]`).
- `Muon_3e4_FreezeShared` vs `Muon_3e4_WithShared`: `+1.17 pp` pass@1 (`[-1.95, +4.30]`, `+5/-3` problems), `+3.12 pp` pass@4 (`[-3.12, +9.38]`).

## Verify the saved reports and learner on CPU

Run these commands from the repository root with PyTorch and pytest installed.

```bash
study=teams/10-post-training/results/study24_muon_only_moe_rlvr
python "$study/verify_study24.py"
python -m pytest -q "$study/test_study24.py"
```

The CPU learner tests run against the checkout's optimizer. When the
optimizer predates the batched gradient helper, the learner uses the
same per-matrix zero-gradient rule as that optimizer for its telemetry.
For full training replay, `MUON_CAPSTONE` is the
`teams/10-post-training/capstone` directory from
[#1716 at `fb57c7b3`](https://github.com/theschoolofai/era-v5-lab/pull/1716/commits/fb57c7b3133efb2394a21de1d37aa9887cf92781).
The historical learner uses that revision's `hybrid_optim.Muon` and
`_active_muon_params` for zero-gradient skip telemetry. The CPU test exercises
parameter selection, real optimizer updates, gate training with `FreezeShared`,
frozen-weight hashes, and bitwise checkpoint restore. The report verifier
independently checks eight saved file hashes and replays ten paired contrasts
with 10,000 problem-cluster bootstrap samples.

## Replay training with the original runtime

The study author (GitHub handle `f20201351h-maker`) holds the historical
runtime files. Reviewers can request the pinned code bundle in a comment
on [PR #1717](https://github.com/theschoolofai/era-v5-lab/pull/1717).
Access to training inputs, held-out data and verifier assets is separate.
Please keep those files out of public comments.

`train_s24.py` is the original Study 24 procedure with a local launcher and
arm selection. The full replay requires the historical runtime bundle and
authorized data, available separately from the aggregate report:

- `STUDY_RUNTIME` is the original flattened runtime directory. It supplies
  `train_s15.py`, `study_io.py`, `verify_service.py`, `train_s17.py`,
  `rdc.py`, `verify_s19.py` and `recovery.py`. It also supplies the original
  Studies 8, 10 and 11 capture, decode and quantization helpers and the pinned
  `tree_snapshot` of the RL loop.
- `STDIO_DIR` is the original isolated verifier's import directory containing
  `stdio_check.py`, pinned to lab revision
  `724dbd8d862091c0874e9c4d68a8a149b83fe85c`. Use the original Linux
  isolation setup. Keep `STUDY_INPUTS` restricted to the run owner. It
  contains the authorized training pool, held-out pool, and isolated checker
  input. The runtime verifies all three input hashes before loading the model.
- `STUDY_WEIGHTS` is the local safetensors checkpoint and tokenizer for
  `Qwen/Qwen1.5-MoE-A2.7B-Chat` at revision
  `ec052fda178e241c7c443468d2fa1db6618996be`. The historical GPU runtime
  uses PyTorch 2.10.0, Transformers 5.22.1, CUDA BF16 and native grouped
  expert matmuls.

Set `RUN_ROOT` to the output parent and `HOURLY_USD` and `RESERVE_USD` to
the allocation rate and reserved overhead. Each invocation uses a fresh
output directory. This loop runs each arm independently.

```bash
study=teams/10-post-training/results/study24_muon_only_moe_rlvr
for arm in Base Muon_1e5_WithShared Muon_1e4_WithShared Muon_3e4_WithShared Muon_3e4_FreezeShared; do
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$MUON_CAPSTONE:$STDIO_DIR" \
        python "$study/run_study24.py" --runtime-dir "$STUDY_RUNTIME" \
        --inputs "$STUDY_INPUTS" --weights "$STUDY_WEIGHTS" --run-dir "$RUN_ROOT/$arm" \
        --arm "$arm" --hourly-usd "$HOURLY_USD" --reserve-usd "$RESERVE_USD" || exit
done
```

For the original five-arm run and paired output, invoke the same launcher
once with `--run-dir "$RUN_ROOT/all"` and omit `--arm`. The public checks
replay the saved aggregates and test the learner locally. A matched CPU
stand-in exercises sampling, route replay, training and evaluation through
the recovered driver using synthetic rewards. Regenerating the published
held-out completions requires the full GPU run with the pinned inputs.
