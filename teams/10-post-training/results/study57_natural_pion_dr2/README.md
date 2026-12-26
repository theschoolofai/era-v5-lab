# Study 57: Natural Operator-Norm-Bounded Pion vs NS5 and Exact-Scale NS5 on Native Dry Run 2

Evaluates natural operator-norm-bounded spectral filtering (`P = v^2(u^3(X))`, `k=3`, `||P||_2 <= 1.00000`) against standard Keller-Jordan 5-step Newton-Schulz Muon (`K`) and exact Frobenius-norm-matched `S = r K` (`r = ||P||_F / ||K||_F`) on the 384 routed MoE expert matrices of the native Dry Run 2 checkpoint (`checkpoint_sha256 = 010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`, `tokenizer_sha256 = e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`) under 100% Muon-only zero-master `BF16_SR` (PR `#2349`, zero AdamW states, all attention/shared/router/norm/embedding/head weights and buffers frozen and SHA-256 verified).

## Executive Verdict: Retain `K` (`promote = False`)

- **All 9/9 arms completed cleanly** (`3` seeds `5711, 5712, 5713` x `3` arms `K, S, P` in cycled order `KSP / SPK / PKS`, `48` updates/arm, `12` identical-state counterfactual forks at `K` steps `8, 16, 32, 48`, `10` scored models on `256` sealed quartets = `4,096` rotated prompts each, `545.32 s` runner wall time on `one cloud GPU`, `0` nonfinites, `0` frozen parameter/buffer hash changes, `<= 5.18 GiB` peak memory).
- **Do NOT promote natural routed Pion (`1/9` conjunctive promotion gates passed). Retain `K` (Keller-Jordan NS5 Muon).**
- **Primary paired bootstrap (`PCG64(5799)`, `20,000` replicates over `256` sealed quartets, linear 95% CI):**
  - `K` pooled exact `J`: **`24.9989%`** (`+0.0016 pp` vs Base `24.9973%`, positive in `3/3` seeds)
  - `S` pooled exact `J`: **`24.9972%`** (`-0.0001 pp` vs Base)
  - `P` pooled exact `J`: **`24.9967%`** (`-0.0007 pp` vs Base)
  - **`P - K`:** **`-0.0022 pp`** (`95% CI [-0.0037, -0.0008]`, negative in `3/3` seeds)
  - **`P - S`:** **`-0.0005 pp`** (`95% CI [-0.0033, +0.0023]`)
  - **`S - K`:** **`-0.0017 pp`** (`95% CI [-0.0045, +0.0010]`)

## Per-Seed, Per-Arm & Retention Results

| Arm / Seed | Final `J` (%) | Delta vs Base (pp) | `GPU-probe J` (%) | Legal Mass (%) | Retention BPB | Mean Pre-SR `F(D)` | Mean Post-SR `F` | Peak Mem (GiB) | Step Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` | `24.9973` | `0.0000` | `25.0123` | `2.463` | `4.4807` | - | - | `1.01` | - |
| `5711_K` | `24.9986` | `+0.0013` | `25.0029` | `2.265` | `4.4852` | `166.84` | `1520.89` | `4.98` | `1.796` |
| `5711_S` | `24.9967` | `-0.0006` | `25.0110` | `2.430` | `4.4810` | `30.68` | `658.09` | `5.09` | `0.989` |
| `5711_P` | `24.9965` | `-0.0008` | `24.9999` | `2.246` | `4.4832` | `30.92` | `574.61` | `4.36` | `0.721` |
| `5712_K` | `25.0001` | `+0.0028` | `25.0025` | `2.268` | `4.4786` | `166.65` | `1518.55` | `4.99` | `1.687` |
| `5712_S` | `24.9977` | `+0.0004` | `25.0056` | `2.430` | `4.4808` | `30.81` | `658.33` | `4.65` | `0.990` |
| `5712_P` | `24.9978` | `+0.0005` | `25.0019` | `2.257` | `4.4802` | `30.94` | `573.14` | `4.36` | `0.724` |
| `5713_K` | `24.9979` | `+0.0006` | `25.0047` | `2.196` | `4.4836` | `164.16` | `1508.07` | `4.99` | `1.690` |
| `5713_S` | `24.9971` | `-0.0002` | `25.0014` | `2.411` | `4.4812` | `30.65` | `657.23` | `5.18` | `0.989` |
| `5713_P` | `24.9957` | `-0.0016` | `25.0074` | `2.180` | `4.4820` | `30.79` | `572.22` | `4.93` | `0.721` |

## Mechanistic Finding: `BF16_SR` `L1`-Variance Rank-Concentration Law

Across all `12/12` identical-state counterfactual forks (`seeds 5711..5713` x `steps 8, 16, 32, 48`):
- Pre-rounding Frobenius norms matched identically (`F(P) == F(S)` to `1e-6`), and `max_op(P)` stayed pinned at `1.00000` (vs `K`'s `1.2024`).
- Yet realized post-SR Frobenius ratio `F(P) / F(S)` fell to **`0.8529-0.8782` (mean `0.866`)** on `12/12` forks, failing the `[0.95, 1.05]` attribution gate.
- **Mechanism:** For sub-ULP updates (`|lr * D_ij| < h_ij`, where `h_ij` is local BF16 ULP), unbiased `BF16_SR` has exact mean `E[(W - W') / lr] = D_ij` but second moment `E[((W - W') / lr)^2] = (h_ij / lr) * |D_ij|`. Summing across entries gives `E[F_realized^2] ~= (1 / lr) * sum(h_ij * |D_ij|)`, proportional to the **`L1` norm** rather than the `L2` Frobenius norm. Because low-rank `P` concentrates mass onto fewer modes/entries than whitened `S = r K` of identical `L2` norm, `||P||_1 < ||S||_1` (`~0.75x`), producing `sqrt(0.75) ~= 0.866` realized post-SR Frobenius ratio automatically.

## Scope Limits

- Tests only the 384 routed MoE expert matrices of the Dry Run 2 checkpoint at `lr = 1e-4` over `48` updates on a synthetic 4-choice prompt task where all arms stayed within `0.003 pp` of chance (`greedy = 0.0%`). Does not establish behavior at higher LRs, on competent-base RLVR, or at the production scale TSAI sets.

## Reproduction & Verification

```bash
python -m pytest -q teams/10-post-training/results/study57_natural_pion_dr2/test_s57.py
python teams/10-post-training/results/study57_natural_pion_dr2/verify_s57.py \
  teams/10-post-training/results/study57_natural_pion_dr2/out
```

Expected output: `4 passed` and `STUDY57_VERIFY_PASS files=11 arms=9/9 promote=False`.
