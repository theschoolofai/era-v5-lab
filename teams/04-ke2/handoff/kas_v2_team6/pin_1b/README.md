# Cross-check of Team 6's 1(b) pin (#856)

Team 6 pinned design task 1(b) at commit `4c65fc06`: V4's Model1B body with the KAS v2 head, config
`teams/06-performance/configs/v4_baseline_1b.yaml`. Four runs are in `teams/06-performance/results/v4_1b/`
(`pin_{kas_v2,dense}_s{1234,4321}.json`), and Team 6 posted the hashes with the pin. Raj asked Team 4 for a cross-check
note on #856. This folder holds what Team 4 can verify without running V4. V4 needs fla and Triton, so Team 4 does not
rerun the timings.

**Result: PASS.** All 32 checks pass, and Team 4's head check passes on the pin's files on CPU and CUDA.

| Check | Compares | Result |
|---|---|---|
| C1 code | the config's sha256 with the posted value; `kas_v2.py`, `v4_kas.py` and the runner with their sha256 at `4c65fc06`; Team 4's fixture and table with dry run 2's manifest (#869) | equal |
| C2 outputs | each JSON's sha256 with the posted value; `git_sha` and `git_dirty` in each | equal; `4c65fc06`, false |
| C3 parameters | `params_head` with `W_out` + `beta` + `unigram` + `tok_u` + `tok_c` at d = 1024 (KAS) and V × d (dense); the difference of the totals | 10,682,401; 134,217,728; 123,535,327 |
| C4 bytes | `scored_bytes` with the runner's synthetic draw on Team 4's p1536 table | 32,003 and 32,437, exact |
| C5 gradients | gradient coverage passed, nothing unexplained, and none of the 41 parameters without a gradient is in the head | all four runs |
| C6 loss | `loss_first` with `loss_ntp` + 0.3 · `loss_mtp` + `aux` (0.3 is `MTP_WEIGHT` in `v4_kas.py`) | within 1e-4, all four runs |
| Head check | `../check_team6_kas_head.py --table` on the pin's files | `OVERALL PASS`, CPU and CUDA |

A negative control fails as it should: one JSON with `params_head` raised by 1 fails C2 and C3 and exits with code 1.

Information (not pass or fail):

- **I1, starting loss.** The KAS prior alone gives 14.70 on uniform ids. The KAS runs start at an NTP loss of 14.95 and
  15.01. The dense runs start at 11.99 and 11.98, against ln V = 11.78. Both heads start 0.2 to 0.3 above their
  no-signal value, which is consistent with the prior being on. On these synthetic ids the prior costs about 2.9 nats at
  the start, so loss is not comparable between the heads in these runs; time and memory are.
- **I2, Newton-Schulz share.** The KAS head's 2-D matrices cost 3.3% / 2.3% / 1.0% of a dense head's Newton-Schulz FLOPs
  at d = 512 / 1024 / 4096, by Team 6's `optim.py` `flops()` formula. These are computed, not measured.

Not checked by Team 4: the timings and memory. In Team 6's runs, KAS takes 627.8 ms per step vs 345.6 ms for dense
(1.82×), with peak memory 6.75 vs 8.25 GiB. The runs are bring-up runs on synthetic ids at d = 1024, not the official
1(b) number.

## Run

From the repository root, on main (the four JSONs come from main):

```bash
git worktree add --detach ../pin 4c65fc06fd6f5206b7e6ce243c61f3d1cac4df67
python -I teams/04-ke2/handoff/kas_v2_team6/pin_1b/crosscheck_pin_1b.py --pin-lab ../pin --out teams/04-ke2/handoff/kas_v2_team6/pin_1b/results/crosscheck_pin_1b.json
python -I teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py --lab ../pin --device cpu --table --out teams/04-ke2/handoff/kas_v2_team6/pin_1b/results/check_at_pin_cpu.json
python -I teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py --lab ../pin --device cuda --table --out teams/04-ke2/handoff/kas_v2_team6/pin_1b/results/check_at_pin_cuda.json
git worktree remove ../pin
```

The cross-check takes under a second, and each head check about 12 s. `--results` points the cross-check at another
folder of JSONs.

## Provenance

| Item | Value |
|---|---|
| Pin | `4c65fc06` (#995's head; #995 merged as `c7f241e3`; the four JSONs were added in `33bacff5`, which changes no code) |
| Posted values | commit, config path and sha256, command, and output sha256, posted by Team 6 with the pin on 30 Nov 2026 |
| Environment | Python 3.13.5, torch 2.14.1+cu130, numpy 2.5.4; one CUDA GPU for the CUDA head check |

C4 draws the ids with torch's CPU generator, as the runner does. The pin runs used torch 2.14.1, the same version.

## Files

| File | What it is |
|---|---|
| `crosscheck_pin_1b.py` | the cross-check (C1 to C6, I1, I2); writes a JSON report |
| `results/crosscheck_pin_1b.json`, `.log` | its run on a worktree of `4c65fc06` |
| `results/check_at_pin_cpu.json`, `.log` | Team 4's head check on the pin's files, CPU, with `--table` |
| `results/check_at_pin_cuda.json`, `.log` | the same, CUDA |
