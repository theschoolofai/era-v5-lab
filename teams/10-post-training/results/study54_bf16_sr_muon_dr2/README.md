# Study 54 Phase A: Zero-Memory BF16 Stochastic Rounding for Muon-Only Post-Training on Native ERA V5 `dryrun2-1234`

## Motivation & Hypotheses

Removing FP32 master weights saves `4 B/param` of optimizer/weight storage. Team 7's memory budget (`teams/07-infrastructure/docs/memory_budget_lab5.md`, lines 110 and 127) lists *"+ no fp32 master (bf16 weights, stochastic rounding)"* as an open gate requiring *"a small-model test against fp32 master, same seed and data"*. Meanwhile, `teams/10-post-training/capstone/hybrid_optim.py` currently performs plain round-to-nearest (`torch._foreach_add_`) when writing back into BF16 parameters.

Study 54 Phase A compares three storage/writeback modes on the exact same native `dryrun2-1234` checkpoint, data split, seed, and Muon-only recipe:

- **FP32 Master Oracle (`fp32_master`):** FP32 weights, gradients, and Muon momentum buffer.
- **BF16 Round-to-Nearest (`bf16_rtn`):** BF16 weights, gradients, and momentum with plain round-to-nearest writeback.
- **BF16 Stochastic Rounding (`bf16_sr`):** BF16 weights, gradients, and momentum with unbiased FP32-to-BF16 stochastic writeback (`to_bf16_stochastic` in `bf16_sr_muon.py`), adding zero persistent optimizer state bytes.

### Competing Hypotheses
- **H1 (RTN Stagnation vs SR Recovery):** Plain BF16 RTN drops a large fraction of orthogonalized Muon updates (especially at low post-training LR), while unbiased BF16 SR restores update survival near `1.0` and closes the NLL/code/closure gap to FP32 Master at lower allocator peak memory.
- **H2 (Quantization Variance Explosion):** Unbiased BF16 SR could inflate cumulative weight displacement (`||dW||_F` > `2.0x` FP32 Master) or worsen forgetting (`max_slice`).

## Setup & Provenance (Done-Gate 1)

- **Backbone:** Native Muon-pretrained ERA V5 `dryrun2-1234` (step `1221`, model-only checkpoint SHA-256 `010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, router checksum SHA-256 `5c4704b2d2f31dc76e1a04b098fc056d14a9743924630489e1409357d027e17d`).
- **Pinned Base Repo Commit:** `724dbd8d862091c0874e9c4d68a8a149b83fe85c`
- **Run Signature:** `a264a031cf49bbcef03c3232403c524afe0d66c132b2abfd376bb265c1b6696d`
- **Optimizer & Recipe:** 100% Muon-only (`0` AdamW states, `ns_steps=5`, `weight_decay=0.1`, `shared_lr = muon_lr / 10`), `Warmup61 ExpertMuon-Compass` (`compass_applied_steps = 183` on all 8 trained arms), multi-depth zero-generation `Hidden-CFA` on `target_blocks = [5, 7]` (`anchor_lambda = 10.0`, `anchor_steps = 243`). All 9 arms pass `frozen_sha256`, `router_checksum`, and `router_bias_checksum`.
- **Staged Data:** `3903` train rows, `147` eval rows, `45` distinct prompt clusters (`cl45` / `rep45`).
- **Two LR Regimes:** SFT scale (`muon_lr = 4e-3`, seed `1234`) and low post-training / RLVR scale (`muon_lr = 2e-4`, replicated on seeds `1234` and `4242` for BF16 RTN vs SR).
- **Hardware & Artifacts:** `one cloud GPU`, `status = "DONE"`, `9/9` arms complete, `10/10` SHA-256 verified files in `out/SHA256SUMS.txt`. Session wall time for the resumed final pass: `527.66 s`; per-arm wall times ranged `164.79-171.83 s`. Note: `peak_vram_mb` values below are measured allocator peaks in MiB, not GPU card capacities.

### Runner CLI Reproduction Command

```bash
PYTHONDONTWRITEBYTECODE=1 python3 teams/10-post-training/results/study54_bf16_sr_muon_dr2/study_s54.py \
  --mount <PRIVATE_MOUNT_DIR> \
  --repo <CHECKOUT_AT_724dbd8d862091c0874e9c4d68a8a149b83fe85c> \
  --base-source <VERIFIED_STUDY20_BASE_DIR>
```

CPU smoke & unit check (runs directly on `origin/main` with zero external mount):

```bash
python3 teams/10-post-training/results/study54_bf16_sr_muon_dr2/study_s54.py --smoke
```

## Measured Results (`out/`, Step `243`, All 9 Arms)

| Arm | `eval_nll` | `delta_bpb_all` | `max_slice` | `>0.05` | `code` | `te` | `cl45` | `rep45` | `peak_vram_mb` | `delta_survival` | `frac_moved` | `step_cos` | `optim_ms` | `||dW||_F` | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base_DR2` | `5.73208` | `0.00000` | `0.00000` | `0` | `0.00000` | `0.00000` | `0/45` | `95.6%` | `7820.73` | - | - | - | - | `0.000` | `0.00` |
| `SFT_FP32Master_4e3` | `5.17008` | `-0.01892` | `0.05492` | `1` | `-0.32551` | `+0.02854` | `34/45` | `31.1%` | `7839.23` | `1.0000` | `98.8%` | `1.0000` | `33.89` | `87.368` | `167.17` |
| `SFT_BF16_RTN_4e3` | `5.21240` | `-0.01330` | `0.05189` | `1` | `-0.30564` | `+0.03243` | `8/45` | `82.2%` | `6954.98` | `0.5286` | `20.4%` | `0.6180` | `37.23` | `72.988` | `170.17` |
| `SFT_BF16_SR_4e3` | `5.17123` | `-0.01700` | `0.05490` | `1` | `-0.32401` | `+0.02939` | `33/45` | `28.9%` | `6954.98` | `1.0001` | `27.9%` | `0.5316` | `39.14` | `88.619` | `169.94` |
| `LowLR_FP32Master_2e4` | `5.60351` | `-0.01131` | `0.00097` | `0` | `-0.08930` | `-0.00325` | `1/45` | `88.9%` | `7839.23` | `1.0000` | `97.8%` | `1.0000` | `34.69` | `5.745` | `167.28` |
| `LowLR_BF16_RTN_2e4` | `5.71849` | `-0.00127` | `0.00041` | `0` | `-0.00648` | `+0.00041` | `0/45` | `95.6%` | `6954.98` | `0.0344` | `0.96%` | `0.1479` | `37.42` | `1.477` | `171.83` |
| `LowLR_BF16_SR_2e4` | `5.60355` | `-0.01144` | `0.00098` | `0` | `-0.08918` | `-0.00376` | `1/45` | `86.7%` | `6954.98` | `1.0008` | `2.68%` | `0.1163` | `37.63` | `6.922` | `166.93` |
| `LowLR_BF16_RTN_2e4_s4242` | `5.71862` | `-0.00122` | `0.00087` | `0` | `-0.00631` | `+0.00087` | `0/45` | `95.6%` | `6881.70` | `0.0346` | `0.96%` | `0.1479` | `35.46` | `1.480` | `165.79` |
| `LowLR_BF16_SR_2e4_s4242` | `5.60568` | `-0.01109` | `0.00105` | `0` | `-0.08856` | `-0.00268` | `3/45` | `93.3%` | `6881.70` | `0.9993` | `2.70%` | `0.1163` | `37.15` | `6.928` | `164.79` |

## Key Findings & Verdicts

1. **Plain BF16 RTN drops most low-LR updates and collapses SFT closure:**
   - At SFT scale (`4e-3`), `BF16_RTN` retains only `0.5286` of each orthogonalized update (`20.4%` weights moved), raising `eval_nll` by `+0.04232` over FP32 Master (`5.21240` vs `5.17008`) and collapsing `cl45` from `34/45` to `8/45` (`rep45 = 82.2%`).
   - At low LR (`2e-4`), `BF16_RTN` retains only `0.0344 / 0.0346` (`~96.5%` dropped to zero across both seeds, `0.96%` weights moved), erasing `89.4%` of the NLL drop and `92.7%` of the `code` BPB gain vs FP32 Master.
2. **Zero-memory BF16 SR matches FP32 Master at `-884.25 MiB` (`-11.28%`) lower peak allocator memory:**
   - **SFT (`4e-3`):** `eval_nll = 5.17123` vs `5.17008` (`+0.00115` nats; `97.28%` of RTN's NLL error eliminated), `cl45 = 33/45` vs `34/45` (`+25` closed prompts over RTN), `rep45 = 28.9%` vs `31.1%`, `max_slice = 0.05490` vs `0.05492` (`-0.000023`), `delta_survival = 1.0001`.
   - **Low LR (`2e-4`, 2/2 seeds):** `eval_nll = 5.60355` vs `5.60351` (`+0.00004` nats; `99.96%` of RTN's NLL error eliminated), replicated on seed `4242` (`5.60568` vs `5.71862`, `-0.11294` nats vs RTN). `code` BPB recovers `13.77x` (`s1234`) and `14.05x` (`s4242`) more improvement than RTN; `delta_bpb_all` recovers `8.99x` (`s1234`) and `9.10x` (`s4242`).
3. **H2 (variance explosion) refuted in this 243-step regime:**
   - `||dW||_F` ratio vs FP32 Master is `1.014x` at `4e-3` (`88.619` vs `87.368`) and `1.205x` at `2e-4` (`6.922` vs `5.745`), well below the `2.0x` threshold, with negligible forgetting change (`max_slice` delta `-0.000023` at `4e-3`, `+0.000016` at `2e-4`).
   - Optimizer step time overhead vs `BF16_RTN` is `+5.13%` at `4e-3` (`+1.91 ms`: `39.14` vs `37.23 ms`), `+0.55%` at `2e-4` seed `1234` (`+0.20 ms`: `37.63` vs `37.42 ms`), and `+4.76%` at `2e-4` seed `4242` (`+1.69 ms`: `37.15` vs `35.46 ms`).
4. **Honest Scope & Transfer Limits:**
   - Phase A evaluates a `176M`-parameter native `dryrun2-1234` model over `243` supervised steps (with multi-depth `Hidden-CFA` and `Warmup61 Compass`).
   - Long-horizon multi-thousand-step pretraining drift under `BF16_SR` and larger-scale preference/RLVR transfer (including at the production scale TSAI sets) remain to be tested separately.
   - All results here are packaged as a self-contained study directory; enabling stochastic rounding in production `teams/10-post-training/capstone/hybrid_optim.py` is kept opt-in in a separate change.

## Verification Commands

All shared pure-Python DR2 runner dependencies are bundled directly in this directory so `bf16_sr_muon.py`, `study_s54.py`, `test_s54.py`, and `verify_s54.py` run standalone on `origin/main` with zero unmerged branch or sibling-directory dependencies:

```bash
python3 teams/10-post-training/results/study54_bf16_sr_muon_dr2/verify_s54.py
python3 -m pytest teams/10-post-training/results/study54_bf16_sr_muon_dr2/test_s54.py -v
```

Expected outputs: `STUDY54_VERIFY_PASS arms=9/9 sha256=10 hardware='one cloud GPU'` and `10 passed` with `0` skips.
