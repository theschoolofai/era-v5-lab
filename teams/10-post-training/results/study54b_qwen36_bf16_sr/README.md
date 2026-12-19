# Study 54 Phase B: Zero-Memory BF16 Stochastic Rounding vs BF16 RTN vs FP32 Master on `35.95B` `3:1` Gated DeltaNet + `256`E MoE (`SimPO` + `RLVR`)

Companion large-scale transfer study to **Study 54 Phase A** (`#2348`, native `dryrun2-1234`) and **PR `#2349`** (production opt-in `--bf16-stochastic-rounding` in `capstone/hybrid_optim.py` and `capstone/sft_g5.py`).

## Scope & Provenance

- **External surrogate:** `Qwen/Qwen3.6-35B-A3B` at pinned revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7` (`3:1` Gated DeltaNet + Full Attention, `256` routed experts `top_k=8` + gated shared expert; `100%` Muon-only `FreezeShared`, `partition_qkv=True`, `lr=1e-4`, `ns_steps=5`, `R3-idx` exact route replay, `0` AdamW states, `SEED=5454`).
- **Hardware label:** `one cloud GPU`.
- **Run fingerprint:** `41730d3f14f5b833b975f16f09b238f5f4fbaaed37f6052cd9524c757fa40ab5`.
- **Pinned input SHA-256s:** `cd1aa76ef1216f6fc6fdcf63fc0b69c98fa6a5d58a510f28be9050fecbedcce1`, `935857bb0246172aa0439445dd54ef9bbbe282ad2b5ea87ddd100429c9e31ae5`, `91ee99512f0411aea2de4ca5eaf10b87b2d8f785ca73747bf8deb45dd6ea9be0`, `7a4a99cbb8e643f09f7c5618c7dd197c9956cbf6b667d46f9087001eebd0157c`, `c9104e40a0bd69177cfde02b68fe26667b71eb4fa11cd97cdc9236f69d52cfd4`.
- **Completion status:** `6/7` full arms (`Base_36B`, all 3 Stage-2 `SimPO` arms, `S3_FP32Master_1e4`, `S3_BF16_RTN_1e4`) SHA-256 verified in `out/SHA256SUMS.txt` (`STUDY54B_VERIFY_PASS arms=6/7 sha256=8`), plus a partial chunk-0 observation (`32/64` problems = `128` generations) on `S3_BF16_SR_1e4` before the soft budget deadline.

## Results

### Stage 2: `SimPO` (`24` steps, `batch=8`, `192` pairs, `lr=1e-4` - Complete `3/3`)

| Arm | Master Bytes | `delta_surv` | `moved` | `||dW||_F` | `pref_acc_mean` | `pref_acc_dpo` | `held_KL` | `ECHO_cm` | `NIAH` | Peak VRAM | `optim_ms` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base_36B` | `0` | - | - | `0.000` | `64.84%` | - | `0.000000` | `0.000` | `100.0%` | - | - |
| `S2_FP32Master_1e4` | `3.82 GB` | `1.0000` | `99.70%` | `0.714` | `73.44%` | `50.78%` | `0.002953` | `3.993` | `100.0%` | `86,742 MiB` | `174.0` |
| `S2_BF16_RTN_1e4` | `0` | `0.0777` | `2.14%` | `0.200` | `67.19%` | `49.22%` | `0.001915` | `1.213` | `100.0%` | `78,022 MiB` | `175.7` |
| `S2_BF16_SR_1e4` | `0` | `1.0000` | `5.32%` | `1.517` | `73.44%` | `51.56%` | `0.002924` | `3.896` | `100.0%` | `78,022 MiB` | `210.6` |

- Plain `BF16_RTN` erased **`92.23%`** of every `1e-4` Muon update (`delta_surv = 0.0777`), wiping out **`72.7%`** of `SimPO`'s preference accuracy gain (`+2.34 pp` vs `+8.59 pp`).
- Zero-memory `BF16_SR` restored `delta_surv = 1.0000`, achieved **`100.0%` exact parity** with `FP32_Master` (`73.44%`, paired diff `0.00 pp`, `CI [-3.12, +3.12]`, `+2/-2` flips over 128 pairs), beat `BF16_RTN` by `+6.25 pp` (`+17/-9`), and cut peak allocator memory by **`-8,720.0 MiB` (`-8.52 GiB`)** on just `120` active matrices.
- Despite `2.12x` larger Frobenius weight displacement (`1.517` vs `0.714`), isotropic zero-mean SR noise canceled in high-dimensional `Wx` products: `held_KL` (`0.002924` vs `0.002953`), `ECHO_cm` (`3.896` vs `3.993`), and `NIAH` (`100.0%`) did not degrade.

### Stage 3: `RLVR` (`4` steps, `8x4`, `lr=1e-4`, `R3-idx` `0` route flips)

| Arm | Scope | `delta_surv` | `moved` | `||dW||_F` | `pass@1 (64p)` | `pass@4 (64p)` | `syntax` | `pref_acc` | `held_KL` | `ECHO_cm` | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base_36B` | Full 64p | - | - | `0.000` | `49.61%` | `59.38%` | `0` | `64.84%` | `0.000000` | `0.000` | - |
| `S3_FP32Master_1e4` | Full 64p | `1.0000` | `99.66%` | `0.222` | `47.66%` | `59.38%` | `0` | `67.19%` | `0.001942` | `0.332` | `93,596 MiB` |
| `S3_BF16_RTN_1e4` | Full 64p | `0.0768` | `2.29%` | `0.065` | `47.66%` | `57.81%` | `1` | `67.19%` | `0.001895` | `0.285` | `87,207 MiB` |

- `S3_BF16_RTN_1e4` again erased **`92.32%`** of every `1e-4` Muon update (`delta_surv = 0.0768`, `||dW||_F = 0.065` vs `0.222`) while saving `-6,389 MiB`.
- `S3_BF16_SR_1e4` stopped before completing chunk 1 (`held[32:64]`); on the verified first 32 held-out problems (`128` generations, `ordered_cohort_sha256 = 1fa0155e1f49c4085474e374f526af04be14e7bffaccbded275129e612241a61`), `S3_BF16_SR_1e4` scored `46.88%` (`60/128`, `0` syntax errors) vs `46.09%` (`59/128`, `S3_FP32Master_1e4`), `45.31%` (`58/128`, `Base_36B`), and `44.53%` (`57/128`, `S3_BF16_RTN_1e4`). Full 64-problem `S3_BF16_SR_1e4` metrics remain unmeasured.

## Verification Commands

```bash
python3 teams/10-post-training/results/study54b_qwen36_bf16_sr/verify_s54b.py --partial
python3 -m pytest teams/10-post-training/results/study54b_qwen36_bf16_sr/test_s54b.py -v
```
