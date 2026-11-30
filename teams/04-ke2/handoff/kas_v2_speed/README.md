# KAS v2 head speed: Team 4's exactness side (TSAI task, 30 Nov and 1 Dec 2026)

TSAI's joint task for Team 4 and Team 6: a KAS v2 head below TSAI's fused Triton kernel's 79 ms at d 768 and 100 ms
at d 4096 (N 8,192 tokens, V 131,072, forward + backward, bf16, 1.43 GiB), at loss 1e-4 and gradients 3e-2 relative
to the fp32 head. Team 6 owns the kernel and the timing. Team 4 owns exactness. **Nothing in this folder is timed and
no speed claim is made here**: whether one fold per step or any variant saves time is Team 6's measurement. TSAI's open
targets, and what this folder gives for each:

| TSAI's target | Here |
|---|---|
| Fold once per forward, reuse W_fold for every MTP depth | `kas_fold.shared_fold()` (in `../kas_v2_fold/`): one fold and one dropout mask for the main head and the MTP heads of a step. Exact: checks M1 to M6 of `check_fold.py`, PASS |
| A deterministic backward, no atomics: production needs bit-exact resume | `check_determinism.py`, the referee: runs any candidate head twice and compares the loss bits and every gradient with `torch.equal`, under torch's default and deterministic algorithms, and checks loss and gradients against Team 6's `KASHead` in float64. Timing rows count only for candidates that pass it |
| W_fold in bf16 with fp32 accumulation, or a fold chunked over V | `fold_variants.py`: both in plain torch, checked by the referee. The chunked fold is exact. The bf16 W_fold meets TSAI's loss tolerance at d 768 with init-scale parameters and misses it at d 256 or with stress-scale parameters (below) |
| TSAI's kernel arithmetic | `fold_variants.kernel_numerics_logits`: the kernel's design (bf16 cell table, fp32 sums) in plain torch, so a Triton version has a reference to match to summation-order noise, and the bit-equal test to pass |

The plain words: the old head writes every score on paper and reads it back; TSAI's kernel never writes the big table,
but adds the gradient up in a race (fp32 atomics), so the bits can differ between two identical runs. Production
resumes from checkpoints and must reproduce the same bits, so a backward that adds in a fixed order is required. The
referee is the scale that tells whether a candidate does.

## The shared fold

`folded_class(KASHead)` now has `shared_fold(keep=None)`:

```python
head = folded_class(KASHead)(rows, lengths, d, codec)
with head.shared_fold() as (W, b):                       # one fold, one mask, for the whole step
    loss = linear_cross_entropy_fused(h_ntp, W, y_ntp, bias=b, chunks=c)
    loss = loss + 0.3 * linear_cross_entropy_fused(h_mtp, W, y_mtp, bias=b, chunks=c)
    # or head(h_ntp), head(h_mtp): both reuse W and b
```

Inside the block every `forward()` and `fold()` reuses the one `(W, b)`; autograd sums the uses, so the gradients
equal those of separate folds with the same mask. A different `keep` inside, a train/eval change inside, or a nested
block raises. Nothing stays on the module after the block, so `state_dict`, the strict round trip (B3) and the
optimizer-step rule (S1) are unchanged. Team 6's model calls the head twice per step (next token and MTP, `v4_kas.py`);
with the shared fold that is one fold build per step instead of two (a count, not a timing; the time it saves, if any,
is Team 6's measurement).

New checks in `../kas_v2_fold/check_fold.py` (CPU, torch 2.6.0, `results/fold_exactness_cpu_shared_fold.json`):

| Check | Tolerance | Largest difference |
|---|---|---|
| M1: main-head and MTP-head logits through the shared fold vs two separate folds, eval and train, float64 / float32 | 1e-10 / 1e-5 | 0 / 0 |
| M2: gradients of CE(main) + 0.3 CE(MTP) through the shared fold vs two separate folds, and vs `KASHead` called twice, float64 / float32 | 1e-10 / 1e-5 | 5.5e-16, 2.2e-15 / 3.8e-7, 2.2e-6 |
| M3: mask draws for the two forwards, inside vs outside the block | train 1 vs 2, eval 0 vs 0 | as required |
| M4: fold builds for the two forwards, inside vs outside the block | 1 vs 2 | as required |
| M5: a different keep, a mode change and nesting raise; `state_dict` the same before, inside and after | all | all |
| M6: Team 6's fused CE for main and MTP on one shared (W, b) vs `KASHead`'s two losses, float32: loss / gradients; draws and builds | 1e-5 / 1e-4; 1 and 1 | 0, 1.8e-6; 1 and 1 |

The committed all-ids record `results/fold_exactness_cpu.json` is `yasirreshi`'s torch 2.14.1 run and is unchanged.
The all-ids float32 gradient row (T2) is environment dependent (2.9e-6 on torch 2.14.1, 1.3e-5 on torch 2.6.0, over 1e-5
on 2.9.1; TSAI, #1130), so it now uses Team 6's fused-CE gradient tolerance, 1e-4; with that the full `--table` run
passes on torch 2.6.0 too. The fixture rows keep 1e-5.

## The referee

```bash
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --threads 6                       # 48-token fixture
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --table --d 768 --n 64 --threads 6  # all p1536 ids, stress-scale parameters
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --table --d 768 --n 64 --init-scale --threads 6  # KASHead init scales
python -I teams/04-ke2/handoff/kas_v2_speed/check_determinism.py --device cuda --table --d 768 --n 8192 --init-scale \
       --candidate triton=teams/06-performance/<path>.py:factory --out report.json                  # Team 6's kernel
```

A candidate is `factory(spec) -> (module, loss_fn, "fp32" | "bf16")`; `loss_fn(h, y, keep)` returns the mean
cross-entropy and the module exposes `W_out`, `beta`, `unigram`, `tok_u`, `tok_c`. Tolerance classes: fp32 is Team 6's
fused-CE pair (loss 1e-5, gradients 1e-4); bf16 is TSAI's (loss 1e-4, gradients 3e-2). The loss tolerance is applied to
the absolute difference, as TSAI quoted it ("within 4.2e-5"); the relative value is reported beside it. With `--table`
the parameters are `check_fold.py`'s stress values (unit-scale unigram, beta 1 +- 0.25, tok_u about 50 times its init),
chosen there so a wrong term shows; `--init-scale` uses `KASHead`'s init scales, the scale a fresh head trains from.

Results on CPU, 6 threads, torch 2.6.0, every id divisible by 5 dropped, training mode, N 64 (`results/referee_*.json`):

| impl | class | bit-equal twice, default | bit-equal twice, deterministic | loss abs, d 768, init scale | loss abs, d 768, stress scale | grad rel (worst of both) | result |
|---|---|---|---|---|---|---|---|
| `kashead_fp32` (the gather head) | fp32 | **no** (yes on the 48-token fixture) | yes | 3.1e-7 | 1.1e-6 | 7.5e-6 | PASS |
| `fold_fp32` | fp32 | yes | yes | 3.1e-7 | 1.1e-6 | 2.5e-5 | PASS |
| `fold_fused_ce_fp32` (fold + Team 6 cached-gradient CE) | fp32 | yes | yes | 6.5e-7 | 1.4e-7 | 2.5e-5 | PASS |
| `fold_chunked_over_V` (fold 4,096 rows at a time, recompute in backward) | fp32 | yes | yes | 3.1e-7 | 8.2e-7 | 4.2e-6 | PASS |
| `fold_bf16_inputs_fp32_acc` (W_fold and h in bf16, fp32 accumulation) | bf16 | yes | yes | **5.0e-5** | 4.6e-4 | 5.3e-3 | PASS at init scale, FAIL at stress scale and at d 256 (2.5e-4 init, 1.5e-4 stress) |
| `kernel_numerics_bf16_fp32_acc` (TSAI's kernel arithmetic in torch) | bf16 | yes | yes | **2.4e-5** | 4.3e-4 | 4.2e-3 | PASS at init scale, FAIL at stress scale and at d 256 (2.1e-4 init, 2.1e-4 stress) |

Three things this says:
1. On a multi-threaded CPU the gather head is not bit-repeatable with torch's default algorithms (its `embedding_bag`
   backward sums in thread order); it is under `torch.use_deterministic_algorithms(True)`, which Team 5's trainer
   sets. Every fold path is bit-repeatable either way: its backward is GEMMs plus one `embedding_bag` over the fold.
2. The bf16 rows pass the gradient tolerance everywhere and pass the absolute loss tolerance at d 768 with init-scale
   parameters (5.0e-5 and 2.4e-5; TSAI's kernel is quoted at 4.2e-5), but miss it at d 256 or with the stress-scale
   parameters, by 2 to 5 times. The bf16 loss error is a bias of the rounded weights (it did not shrink from N 64 to
   N 256), so it depends on the width and the parameter scale, not on the token count. The rows that count are Team 6's
   GPU rows at N 8,192 with the parameter scale of the real head; the referee's `--init-scale` is the setting to use.
3. The fold is 2.5e-5 off `KASHead` in float32 gradients at d 768 on this CPU, over the 1e-5 bar `check_fold.py` uses
   and under Team 6's 1e-4 fused-CE bar; `check_fold.py`'s committed CUDA run has 1.3e-6 for the same row.

What the referee does not do: time anything (Team 6's runner), apply a softcap (the reference `KASHead` has none; add
it to the reference and the candidate together when Team 6's kernel has it), or run TSAI's shapes on CPU (N 8,192 is a
GPU run; `--n 64` here).

## Team 6's harness, and how this fits beside it

Team 6's `teams/06-performance/jobs/bench_kas_head.py` (branches `vaibh27:g6/w5-kas-head-speed` and
`jssunil:g6/w5-kas-k1-rows`, first A100 and RTX 5070 Ti rows under `results/kas_head/`) is the timing table in TSAI's
form, and it already carries a `det` column (two identical fwd + bwd bit-equal) and TSAI's gates. The referee adds what a
timing harness should not have to: the deterministic-algorithms mode, the init-scale vs stress-scale parameters, a CPU
run for exactness without a GPU, and the `--candidate` hook, so a kernel can be checked before it earns a timing row.
Team 6's harness imports Team 4's fold folder directly, so `shared_fold()` is available to it once #1130 is on main;
the byte-identical copy `models/kas_fold.py` in Team 6's #1123 is pinned at `9a3cfbab` and needs a resync, or an
import of this folder, to pick it up. From Team 6's first A100 rows, two exactness notes for the table: `fold_liger`
fails the gradient gate at d 768 (3.5e-2 against 3e-2, a Liger bf16 effect that `dense_liger` shares), and `fold_cce`
is not bit-repeatable (`det` N), so as it stands it fails the bit-exact-resume ask.

## Files

| File | What it is |
|---|---|
| `check_determinism.py` | the referee; writes a JSON report; `--candidate` adds an implementation |
| `fold_variants.py` | bf16 W_fold, chunked-over-V fold with recompute, TSAI's kernel arithmetic in torch |
| `results/referee_fixture_cpu.json` | the 48-token fixture, d 32, N 8 |
| `results/referee_p1536_d256_n64_cpu.json`, `referee_p1536_d768_n64_cpu.json` | all 131,072 ids, stress-scale parameters |
| `results/referee_p1536_d256_n64_init_cpu.json`, `referee_p1536_d768_n64_init_cpu.json` | all 131,072 ids, `--init-scale` |
| `../kas_v2_fold/kas_fold.py` | `shared_fold()` lives with the fold |
| `../kas_v2_fold/results/fold_exactness_cpu_shared_fold.json` | `check_fold.py` with the M checks, CPU, no `--table` |
| `../../tests/test_kas_v2_speed.py` | shared fold, chunked fold, kernel numerics, the referee and its negative control |
