# Muon-Only MoE SFT Forgetting Anatomy, Shared-Expert Controls, and Batched Guard Optimization on Real `dryrun2-1234` (Studies 21 to 23)

## Summary

Following the V5 Muon-only decision (no AdamW for any V5 training stage at the production scale TSAI sets; `#1698` established the `3e-3` to `4e-3` `--muon-lr` band on all `408` `g5_mlp` matrices), three follow-up Muon-only studies (15 trained arms across 2 seeds, `1234` and `4242`, on real Muon-pretrained `dryrun2-1234`, `0` MBPP training rows, `32` greedy evaluation prompts per checkpoint) isolated the cause of Muon's worst-slice held-out regression and established a new two-seed Muon-only Pareto frontier with zero extra optimizer state:

1. **Study 21 (Soft Newton-Schulz `ns_steps=1, 2`, 5 arms, 2 seeds on `ns=1 @ 6e-3`):** Scaling `ns_steps=1` from `3e-3` to `6e-3` recovered turn closure (`27/32` on seed `1234` and `28/32` on seed `4242`) at `22x` lower mean update stable rank (`5.16` and `5.18` vs `113.55` for `ns=5 @ 3e-3` in `#1698`) and `2.9x` smaller displacement norm (`25.82` vs `74.52`), yet worst-slice (`math`) BPB regression barely moved (`+0.1308` on seed `1234`, `+0.1337` on seed `4242` vs `+0.1372` / `+0.1348` for `ns=5 @ 3e-3`) while Eval NLL degraded by `+0.09` nats (`5.3190` / `5.3245` vs `5.2279` / `5.2437`). `ns_steps=2 @ 4e-3` (`1` seed) landed monotonically between `ns=1` and `ns=5` (`5.2810` NLL, `5.2655` and `30/32` closed at step `183`, `+0.1370` max slice). **Result:** Keep `ns_steps=5` as the default; within-matrix update rank was not the primary driver of worst-slice forgetting in this regime.
2. **Study 22 (Causal MoE Anatomy, 5 arms, 1 seed on scope controls, 2 seeds on `EnergyCal`):** Separating the `408` `g5_mlp` matrices into `384` routed experts (`blocks.*.moe.experts.*`) and `24` universal shared-expert matrices (`blocks.*.moe.shared.*`, `6%` of MLP parameters) showed a bidirectional causal split on seed `1234`:
   - Freezing the `24` shared-expert matrices (`Muon_routed_only_4e3_wd01_s1234`, `384` routed experts, `6%` less Muon optimizer state) cut worst-slice (`math`) forgetting by **`-0.0488` bpb** (`+0.1652 -> +0.1164`; `+0.1110` at step `183`) vs matched all-408 `Muon_4e3_wd01_s1234` (`#1698`), lowered `te` to `+0.0540`, and lowered Eval NLL to `5.2149` (`5.2138` at step `183`, `22/32` closed).
   - Conversely, training only the `24` shared-expert matrices with all `384` routed experts bit-frozen (`Muon_shared_only_6e3_s1234`, `1` seed) still caused `+0.1575` `math` and `+0.1021` `te` regression at the same `22/32` closure with worse Eval NLL (`5.2882`).
   - A diagnostic post-NS energy attenuation control (`Muon_EnergyCal_3e3`, `2` seeds, `rho_ref=0.25`) matched plain `Muon_3e3` (`5.2263` / `5.2399` NLL, `+0.1369` / `+0.1342` max slice) because Nesterov momentum (`beta=0.95`) lifted steady-state routed `rho_t` to `0.690-0.703`, saturating `q_t` near `0.982-0.985` (not added to production code).
3. **Study 23 (2-Seed Confirmation and Differential Shared-LR Frontier, 5 arms, 2 seeds on both champions):**
   - Replicating `Muon_routed_only_4e3_wd01` on fresh seed `4242` reproduced the improvement (`5.2328` NLL, `+0.1143` max slice, `22/32` closed at step `243` and `23/32` at step `183`), confirming `Routed-Only Muon` beats `#1698`'s `all-408 Muon 3e-3` (`5.2279` / `5.2437` NLL, `+0.1372` / `+0.1348` max slice) on both seeds (`1234` and `4242`).
   - Giving the `24` shared-expert matrices a `0.1x` Muon learning rate (`Muon_diff_r4e3_sh4e4_wd01`, `4e-3` routed / `4e-4` shared, `wd=0.1`, zero extra optimizer state) achieved the lowest Eval NLL on both seeds (`5.2109` at step `243` and `5.2068` at step `183` on seed `1234`; `5.2305` at step `243` on seed `4242`), preserved almost the entire worst-slice reduction (`+0.1188` on seed `1234`, `+0.1169` on seed `4242`), and lifted turn closure to `25/32` (`31.2%` rep, seed `1234`) and `22/32` (`23/32` at step `183`, `31.2%` rep, seed `4242`), strictly dominating scaling `Routed-Only` LR to `5e-3` (`23/32`, `+0.1399`) or `6e-3` (`24/32`, `+0.1662`).
4. **Honest Threshold Note:** Every turn-closing arm in Studies 21 to 23 still exceeds the `0.05` bpb per-slice limit in `teams/10-post-training/sft/tests/forgetting.py` on `4/15` slices (`math`, `en`, `sci`, `te`). None of these arms is claimed to pass the `0.05` per-slice gate; `Routed-Only 4e-3` (`--freeze-shared-experts`) and `Differential Shared-LR 4e-3 / 4e-4` (`--shared-muon-lr 4e-4`) define the improved two-seed Muon-only frontier in this `dryrun2-1234` regime.

## Production Code Changes Included in This PR

- `teams/10-post-training/capstone/hybrid_optim.py`:
  - Replaced per-parameter `int(torch.count_nonzero(p.grad))` host-device syncs in `Muon.step()` with `_active_muon_params(...)`. CUDA batches `torch._foreach_norm(..., 1.0)` by device and dtype. Other accelerators batch `torch.stack([p.grad.any() ...]).tolist()` by device. CPU uses direct `count_nonzero`.
  - With the guard enabled, Muon preserves both the weights and the existing momentum buffer of an idle matrix. It allocates no state for a matrix that has never been active. A `None` gradient always skips the update.
  - Added opt-in, zero-extra-state `muon_wd` (default `0.0`), `muon_ns_steps` (default `5`), and `shared_muon_lr` (default `None`, routed via a second `Muon` param group matching `blocks.*.moe.shared.*.(gate|up|down).weight`).
- `teams/10-post-training/dt/mask.py`: Added anchored Team 5 target sets `g5_routed_mlp` and `g5_shared_mlp`.
- `teams/10-post-training/capstone/sft_g5.py`: Added strictly opt-in CLI flags `--full-targets`, `--freeze-shared-experts`, `--muon-wd`, `--muon-ns-steps`, and `--shared-muon-lr`, while preserving exact legacy `resume_key()` digests when all new flags remain at their defaults.
- `teams/10-post-training/capstone/test_muon_routed_controls.py`: Unit tests covering guard edge-case parity, bitwise step parity, matched before/after guard and end-to-end `Muon.step()` timings, zero-extra-state `muon_wd` / `muon_ns_steps` / `shared_muon_lr` (including exact 10:1 differential step check and state-dict resume parity), `apply_method`, and legacy `resume_key()` compatibility. A one-step Team 5 CPU stand-in reports every trainable matrix with an absent or all-zero gradient and checks idle weight decay and momentum with the guard on and off.

## Pinned Inputs and Scope

- **Model checkpoint archive SHA-256 (`dryrun2-1234`):** `514f931f233ed08c5cf80cc69bdffa0c51d0685a0a343c90ca571df6c965f2f8`
- **Router / router_bias SHA-256 (unchanged across all 15 arms):** `5c4704b2d2f31dc76e1a04b098fc056d14a9743924630489e1409357d027e17d` / `1eca1976c199bbae37dc0fc62470114412317e87790cfe310a6af4e497c8d1b5`
- **Training data:** `a4_train.jsonl` (`3,903` rows, `0` MBPP rows); `dev.jsonl` (`147` eval rows, `32` greedy prompts, `max_new=48`); held-out `15`-slice BPB via Team 5 `week2.evaluation.evaluate`.
- **Hardware:** `one cloud GPU` for Studies 21 to 23; `one local accelerator` and `CPU` for unit tests and batched-guard microbenchmarks.
- **Scope limits:** Rehearsal checkpoint (`dryrun2-1234`), `243` updates, `32` greedy prompts per checkpoint, `2` seeds (`1234`, `4242`) on the two winning recipes (`Routed-Only 4e-3` and `Diff 4e-3 / 4e-4`) and on `ns=1 @ 6e-3` and `EnergyCal 3e-3`, and `1` seed (`1234`) on exploratory LR/scope arms. Results must be re-checked on native V5 checkpoints at the production scale TSAI sets.

## Verified Results Table (Step 243, with Step 183 in Parentheses)

Reference baselines from merged `#1698` (`study20_muon_only_sft_lr_range/out/summary.json`):
- `Muon_3e3` (all-408, `wd=0.0`, `ns=5`): seed `1234` NLL `5.2279` (`5.2200`), `26/32` closed (`37.5%` rep), max slice `+0.1372` (`math`), `te +0.0708`, `||Delta W||_F=74.52`, `srank=113.55`; seed `4242` NLL `5.2437` (`5.2520`), `19/32` closed (`46.9%` rep), max slice `+0.1348` (`math`), `te +0.0932`.
- `Muon_4e3_wd01` (all-408, `wd=0.1`, `ns=5`, `1` seed `1234`): NLL `5.2386` (`5.2217`), `29/32` closed (`15.6%` rep), max slice `+0.1652` (`math`), `te +0.0851`, `||Delta W||_F=99.39`, `srank=122.88`.

| Study | Arm | Seed | Scope / Shared LR | `muon_lr` | `wd` | `ns` | Eval NLL @243 (@183) | Closed /32 | Rep | Overall dBPB | Max Slice (`math`) | `te` dBPB | Slices >0.05 | `margin/spread` | `||Delta W||_F` | `srank` |
|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | `Base` | - | frozen | - | - | - | `5.7321` | `0` | `0.0%` | `0.0000` | `0.0000` | `0.0000` | `0/15` | `-1.2518` | `0.00` | `0.00` |
| S21 | `Muon_ns1_lr6e3_s1234` | 1234 | all-408 | `6e-3` | `0.0` | `1` | `5.3190` (`5.3176`) | `27` | `18.8%` | `-0.0256` | `+0.1308` | `+0.0681` | `4/15` | `-1.2355` | `25.82` | `5.16` |
| S21 | `Muon_s21_winner_s4242` (`ns1 6e3`) | 4242 | all-408 | `6e-3` | `0.0` | `1` | `5.3245` (`5.3358`) | `28` | `15.6%` | `-0.0114` | `+0.1337` | `+0.0825` | `4/15` | `-1.2392` | `25.91` | `5.18` |
| S21 | `Muon_ns1_lr9e3_s1234` | 1234 | all-408 | `9e-3` | `0.0` | `1` | `5.3029` (`5.2912`) | `29` | `15.6%` | `-0.0297` | `+0.1597` | `+0.0751` | `4/15` | `-1.2367` | `39.77` | `5.84` |
| S21 | `Muon_ns1_lr9e3_wd01_s1234` | 1234 | all-408 | `9e-3` | `0.1` | `1` | `5.2966` (`5.2869`) | `27` | `21.9%` | `-0.0327` | `+0.1518` | `+0.0721` | `4/15` | `-1.2345` | `41.15` | `25.14` |
| S21 | `Muon_ns2_lr4e3_s1234` | 1234 | all-408 | `4e-3` | `0.0` | `2` | `5.2810` (`5.2655`) | `30` | `15.6%` | `-0.0397` | `+0.1370` | `+0.0715` | `4/15` | `-1.2279` | `30.89` | `14.96` |
| S22 | `Muon_routed_only_4e3_wd01_s1234` | 1234 | routed-384 (`0x` sh) | `4e-3` | `0.1` | `5` | `5.2149` (`5.2138`) | `22` | `37.5%` | `-0.0412` | `+0.1164` | `+0.0540` | `4/15` | `-1.1882` | `96.59` | `107.42` |
| S23 | `Muon_routed_only_4e3_wd01_s4242` | 4242 | routed-384 (`0x` sh) | `4e-3` | `0.1` | `5` | `5.2328` (`5.2414`) | `22` | `37.5%` | `-0.0215` | `+0.1143` | `+0.0741` | `4/15` | `-1.1921` | `96.74` | `107.88` |
| S22 | `Muon_shared_only_3e3_s1234` | 1234 | shared-24 | `3e-3` | `0.0` | `5` | `5.3270` (`5.3177`) | `9` | `78.1%` | `-0.0040` | `+0.0972` | `+0.0510` | `4/15` | `-1.2273` | `19.01` | `110.22` |
| S22 | `Muon_shared_only_6e3_s1234` | 1234 | shared-24 | `6e-3` | `0.0` | `5` | `5.2882` (`5.2693`) | `22` | `46.9%` | `+0.0085` | `+0.1575` | `+0.1021` | `6/15` | `-1.2361` | `37.65` | `118.23` |
| S22 | `Muon_EnergyCal_3e3_s1234` | 1234 | all-408 (diag) | `3e-3` | `0.0` | `5` | `5.2263` (`5.2193`) | `24` | `34.4%` | `-0.0434` | `+0.1369` | `+0.0706` | `4/15` | `-1.2039` | `73.71` | `113.50` |
| S22 | `Muon_s22_winner_s4242` (`ECal 3e3`) | 4242 | all-408 (diag) | `3e-3` | `0.0` | `5` | `5.2399` (`5.2484`) | `15` | `53.1%` | `-0.0252` | `+0.1342` | `+0.0928` | `4/15` | `-1.2083` | `73.85` | `114.04` |
| S23 | `Muon_routed_only_5e3_wd01_s1234` | 1234 | routed-384 (`0x` sh) | `5e-3` | `0.1` | `5` | `5.2190` (`5.2140`) | `23` | `37.5%` | `-0.0309` | `+0.1399` | `+0.0792` | `4/15` | `-1.1947` | `118.26` | `112.75` |
| S23 | `Muon_routed_only_6e3_wd01_s1234` | 1234 | routed-384 (`0x` sh) | `6e-3` | `0.1` | `5` | `5.2368` (`5.2308`) | `24` | `37.5%` | `-0.0233` | `+0.1662` | `+0.0943` | `4/15` | `-1.2082` | `139.60` | `116.62` |
| S23 | `Muon_diff_r4e3_sh4e4_wd01_s1234` | 1234 | all-408 (`0.1x` sh) | `4e-3` | `0.1` | `5` | `5.2109` (`5.2068`) | `25` | `31.2%` | `-0.0403` | `+0.1188` | `+0.0591` | `4/15` | `-1.1906` | `95.96` | `111.36` |
| S23 | `Muon_s23_winner_s4242` (`diff`) | 4242 | all-408 (`0.1x` sh) | `4e-3` | `0.1` | `5` | `5.2305` (`5.2391`) | `22` | `37.5%` | `-0.0232` | `+0.1169` | `+0.0781` | `4/15` | `-1.1951` | `96.13` | `111.73` |

## Exact CLI Reproduction Commands (`capstone/sft_g5.py`)

Every non-diagnostic arm in Studies 21 to 23 reproduces directly via the committed CLI flags in `teams/10-post-training/capstone/sft_g5.py`:

```bash
# 1. Routed-Only Muon (384 routed experts, 24 shared-expert matrices frozen, 6% less Muon state)
python teams/10-post-training/capstone/sft_g5.py \
  --adapter-config <adapter.yaml> --train a4_train.jsonl --eval dev.jsonl \
  --method full --full-targets g5_routed_mlp --marker-rows --marker-lr 0.01 \
  --optimizer hybrid_muon --muon-lr 4e-3 --muon-wd 0.1 --muon-ns-steps 5 --wd 0.0 \
  --steps 243 --batch 16 --micro-tokens 2048 --warmup 10 --min-lr-ratio 0.1 \
  --heldout <heldout.jsonl> --heldout-sources <sources.jsonl> --eval-batch-tokens 2048 \
  --gen-limit 32 --gen-max-new 48 --seed 1234 --device cuda --out <out_dir>

# 2. Differential Shared-LR Muon (4e-3 routed, 4e-4 shared = 0.1x, zero extra optimizer state)
python teams/10-post-training/capstone/sft_g5.py \
  --adapter-config <adapter.yaml> --train a4_train.jsonl --eval dev.jsonl \
  --method full --full-targets g5_mlp --marker-rows --marker-lr 0.01 \
  --optimizer hybrid_muon --muon-lr 4e-3 --shared-muon-lr 4e-4 --muon-wd 0.1 --muon-ns-steps 5 --wd 0.0 \
  --steps 243 --batch 16 --micro-tokens 2048 --warmup 10 --min-lr-ratio 0.1 \
  --heldout <heldout.jsonl> --heldout-sources <sources.jsonl> --eval-batch-tokens 2048 \
  --gen-limit 32 --gen-max-new 48 --seed 1234 --device cuda --out <out_dir>
```

*(Note: `Muon_EnergyCal_3e3` in Study 22 was a negative diagnostic control whose post-NS energy gate saturated at `0.982-0.985` under Nesterov momentum and is intentionally not exposed in `hybrid_optim.py`.)*

## Verification

```bash
python teams/10-post-training/results/study21_23_muon_moe_forgetting/verify_muon_moe_forgetting.py
python -m pytest -q -s teams/10-post-training/capstone/test_muon_routed_controls.py
```
