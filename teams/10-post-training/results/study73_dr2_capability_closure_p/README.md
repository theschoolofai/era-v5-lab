# Study 73: Full-Epoch Native DR2 (243-Step) 15-Slice BPB, Closure, and Zero-Idle-Write Validation of Attention-Damped Load-Scaled Muon (P)

## Decision

**Reject `P` and `PR` as full-epoch SFT defaults (`promote=false`). Retain `B0` and `BR` (opt-in `#2349` zero-master `BF16_SR` Muon with `skip_zero_grad=True`).**

Study 73 exposes a clean, reproducible **horizon reversal** across both seeds (`7311`, `7312`) on native `dryrun2-1234`:
- At **matched early development proficiency** (`eval_nll = 5.550`, step `35-43`), `P` and `PR` beat `B0` and `BR` across every retention metric (`1.93x-3.73x` lower `max_slice`, lower `delta_bpb_all`, lower `K`, and `general_nll_free_13` below `Base`).
- By **step `243`** (full epoch), `P` and `PR` still lower `eval_nll`, `L`, `en`/`sci` BPB, and `> +0.05` slice violations (`2` vs `4`), **yet reverse on worst-slice (`te`) BPB (`+0.01785` / `+0.01491` bpb worse) and pooled `K` (`+0.00406` / `+0.02355` worse)** on both seeds, failing the promotion gate.
- All `8/8` fits scored **`0/45` (`0/32`) greedy turn closure** under frozen KAS marker rows (`lr=0.001`).

## Setup and Scope

- **Backbone:** Native `dryrun2-1234` (`176,398,881` params, `8` blocks, `16` routed experts top-2 + shared; `checkpoint.pt` SHA-256 `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac`).
- **Optimizer (100% Muon-only):** Opt-in zero-master `#2349` `BF16_SR` Muon (`lr=0.001`, `wd=0.1`, BF16 momentum `0.95`, Nesterov, native BF16 NS5, `skip_zero_grad=True`; `416` trainable 2D matrices = `32` Q/K/V/O + `384` routed gate/up/down; `0` AdamW states, `0` `--marker-rows`). Shared experts, routers/bias, norms, embedding, and KAS head are bit-frozen (digest `855773c7bd92ed87cb2bda6fc30c0e25f65e2f26b60dd76f16577d7ede45e189`).
- **Arms (`2` counterbalanced seeds `7311, 7312` x `243` updates = `8` fits + `Base` + `W0`):**
  - `B0`: unit multipliers (`m=1` everywhere), no replay.
  - `P`: uniform attention damping (`0.69` on all `32` Q/K/V/O) + chat-only active-set normalized `a68` on `384` routed matrices, no replay.
  - `BR`: `B0` + `Cool183` Base self-replay (`48,079` targets across steps `1..182`, pure chat `183..243`).
  - `PR`: `P` + `Cool183` Base self-replay (chat-only `H` EMA; replay-only active experts use `m=1`).
- **Data (zero leakage):** `3,609` clean A4 training rows (`294` rows overlapping Study 68's code test removed; `258,157` chat labels; `0` MBPP / `0` MATH-500 hits), evaluated on `1,059` `heldout_v1.jsonl` docs (`15` slices, `549,042` targets, `3,775,551` UTF-8 bytes), `147`-row dev `eval_nll`, `cl32`/`cl45` greedy closure panels, `256`-passage Indic `D/K` (`W0` reference), and sealed code/math `L`.
- **Hardware:** Study executed on **one cloud GPU**; verification and tests run on **CPU**.

## Main Results (`10/10` Sealed Cells)

All `10/10` `COMMITTED_*.json` seals (`tag=01e6b16e1b426653...`) and `42/42` metric suites passed verification. `Base` / `W0`: `eval_nll=5.7321/5.7322`, `bpb=2.056081`, `general_nll_free_13=10.5125`, `K=0.0000`, `cl32=0`, `cl45=0`.

| Seed | Arm | Matched Step (`5.550`) | Matched `dBPB` | Matched `max_slice` | Matched `G13` | Matched `K` | Step 243 `dev` | Step 243 `L` | Step 243 `dBPB` | Step 243 `max_slice` (`te`) | Step 243 `G13` | Step 243 `K` | `v>0.05` | `cl45` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7311 | B0 | 43 | -0.00179 | +0.04895 | 10.5818 | 0.1522 | 5.2287 | 6.5894 | -0.01940 | +0.09160 | 10.4892 | 0.4104 | 4 | 0/45 |
| 7311 | P  | 35 | -0.01421 | +0.01963 | 10.5007 | 0.0991 | 5.2028 | 6.5569 | -0.01918 | +0.10899 | 10.4934 | 0.4142 | 2 | 0/45 |
| 7311 | BR | 39 | -0.00828 | +0.03160 | 10.5355 | 0.1143 | 5.1967 | 6.6248 | -0.00879 | +0.08794 | 10.5525 | 0.3230 | 2 | 0/45 |
| 7311 | PR | 35 | -0.01516 | +0.01638 | 10.4922 | 0.0890 | 5.1748 | 6.5780 | -0.01094 | +0.10745 | 10.5439 | 0.3451 | 2 | 0/45 |
| 7312 | B0 | 43 | -0.00246 | +0.04673 | 10.5767 | 0.1461 | 5.2271 | 6.6323 | -0.02437 | +0.09753 | 10.4561 | 0.4333 | 4 | 0/45 |
| 7312 | P  | 36 | -0.01553 | +0.01474 | 10.4930 | 0.0999 | 5.2087 | 6.5968 | -0.02377 | +0.11583 | 10.4616 | 0.4376 | 2 | 0/45 |
| 7312 | BR | 40 | -0.00926 | +0.02982 | 10.5288 | 0.1131 | 5.1950 | 6.6538 | -0.00493 | +0.10477 | 10.5760 | 0.3205 | 3 | 0/45 |
| 7312 | PR | 35 | -0.01758 | +0.00800 | 10.4766 | 0.0857 | 5.1837 | 6.6193 | -0.01161 | +0.11507 | 10.5371 | 0.3455 | 2 | 0/45 |

### Paired Bootstrap Intervals (`10,000` within-slice/user draws, `PCG64(7300)`, conditional on `2` fits/arm)
- **Matched `5.550` `max_slice` (`P - B0` / `PR - BR`):** `[-0.032825, -0.029378]` / `[-0.019505, -0.017168]`.
- **Step `243` `dev` (`P - B0` / `PR - BR`):** `[-0.027233, -0.016884]` / `[-0.021520, -0.011591]`.
- **Step `243` `delta_bpb_all` (`P - B0` / `PR - BR`):** `[-0.001268, +0.002114]` / `[-0.006368, -0.002429]`.
- **Step `243` `max_slice` (`P - B0` / `PR - BR`):** `[+0.001387, +0.019308]` / `[+0.010876, +0.016456]`.
- **Median paired fit runtime slowdown:** `P` `+1.516%`, `PR` `+2.115%`.

## Mechanistic Notes and Caveats

1. **Zero idle optimizer writes verified:** Across `7,800` idle matrix-steps (`4,359` with warmed momentum across `24` distinct matrices), `muon_s73.py` recorded `0` idle writes to weights or momentum (`1,920` before/after sampled checks, `1,570` repeated hashes matched bitwise).
2. **Horizon reversal is not explained by faster adaptation alone:** In `3/4` pairs, `P`/`PR` at step `183` already had worse `te` BPB than `B0`/`BR` at step `243` despite higher `dev` and `L` (e.g., `7312 P` step 183 `te +0.102982` at `dev 5.2670` vs `7312 B0` step 243 `te +0.097528` at `dev 5.2271`). Base routing on `te` maps to busy chat experts with effective `a68` multiplier `1.313` (vs `en/sci 1.028`, `math 1.118`), while `P` improves `en`/`sci` (`-0.0126/-0.0128` bpb) and reduces `> +0.05` slice violations from `4` to `2`.
3. **Why greedy turns scored `0/45`:** All `8` fits hit the `1,536`-token cap with `0/45` closures because `<|im_end|>` (`130816`) has median Base rank `88,734` (median logit gap `13.592`) at gold turn endings and all KAS marker rows were frozen (`0` `--marker-rows`).
4. **Transparent disclosure on `startup.json`:** On the remote cloud GPU worker, `verify_s73.py --persist-dir out` executed with `startup.json` present and returned `STUDY73_VERIFY_PASS {"synthetic": false, "promote": false, ...}` (`28` rejection reasons). Local artifact harvest omitted `startup.json`, so full `verify_s73.py --out out` requires `startup.json` while all `10/10` sealed cell payloads (`COMMITTED_*.json`, `<key>.json`), frozen digests, `1,944` step traces, and metrics are committed verbatim below (no synthetic `startup.json` was substituted).

## Offline Verification (CPU)

```bash
cd teams/10-post-training/results/study73_dr2_capability_closure_p
shasum -a 256 -c out/SHA256SUMS.txt
python -c '
import json, time
from pathlib import Path
t0 = time.perf_counter()
import data_s73 as d, study_s73 as s
out = Path("out")
tag = s.signature()
for k in ["Base", "W0"] + [f"{sd}_{a}" for sd in d.SEEDS for a in ("B0", "P", "BR", "PR")]:
    f = out / f"{k}.json"
    m = json.loads((out / f"COMMITTED_{k}.json").read_bytes())
    assert m == {"key": k, "sha": d.file_sha(f), "tag": tag}, k
    c = json.loads(f.read_bytes())
    if k not in ("Base", "W0"):
        assert c["frozen"] == "855773c7bd92ed87cb2bda6fc30c0e25f65e2f26b60dd76f16577d7ede45e189"
        assert len(c["trace"]) == 243
        assert sum(1 for r in c["trace"] if r.get("idle_writes", 0) != 0) == 0
print(f"S73_SCOPED_OFFLINE_VERIFY_PASS cells=10 tag={tag[:16]} elapsed_s={time.perf_counter()-t0:.3f}")
'
```
