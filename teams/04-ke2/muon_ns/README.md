# Experimental symmetric Newton-Schulz for Team 5 Muon

At width 4096, the two-layer TST proxy spends much of its step in Muon.
For a batch of matrices X, each of the five iterations forms R = X X^T
and R squared. Both products are symmetric in exact arithmetic. Compute the
diagonal blocks in full, evaluate each off-diagonal pair once, and copy its
transpose. Finite precision and GEMM selection can change rounding.

## Scope and use

From this directory with the Team 5 harness on PYTHONPATH, create a local
callback for an isolated experiment.

```python
from week2 import optim
from symmetric_ns import make_zeropower

update = make_zeropower(optim, enabled=True)
direction = update(stacked_gradients, steps=5, eps=1e-7)
```

Omitting enabled returns the stock function. The callback takes no optimizer
state. It only selects the three shapes below for contiguous FP32 CUDA inputs
with autocast and TF32 disabled, on devices where Team 5 uses FP32 for Muon.
Other inputs use stock. The batch dimension counts active matrices of the
same shape. The trainer has no new switch. Team 5 and TSAI own adoption.

## Measurements

One GPU, PyTorch 2.15.0, FP32 Newton-Schulz. Times are medians in ms.
The screen rotated implementations, using two warmups and eight samples.
It required repeatable, bit-equal outputs on two probes and over 5% lower
median time. One probe included a zero row and duplicate rows.

| Batch x rows x columns | Stock | Selected | Blocks per axis |
|---|---:|---:|---:|
| 4 x 4096 x 4096 | 2890.78 | 1978.78 | 4 |
| 4 x 2048 x 4096 | 572.15 | 457.57 | 4 |
| 2 x 4096 x 2048 | 293.23 | 257.80 | 2 |

The benchmark retained stock for other width-4096 step shapes. The fused
baddbmm and restarted Gram variants missed bitwise parity. The separate
width-1536 matrix screen did not include a training step at that width.

| Stock TST step | Median ms | Peak allocated MiB |
|---|---:|---:|
| Stock Muon | 4500.87 | 5014.10 |
| Selected symmetric blocks | 3423.35 | 5014.10 |

Stock, candidate, candidate, stock ran in separate processes. Each process
measured seven steps after a first update, a replay check and two warmups.
Pooling 14 samples per arm gives 1.315x throughput and 23.94% lower median
time. Peak is the maximum allocated during timing. The first optimizer state,
first gradients, first updated parameters, recorded loss sequence and checked
replay hashes agreed. The report checks replay after one more step. It does
not hash every later optimizer state.

This is a two-layer synthetic training proxy with the stock TST loss, width
4096, FFN width 192, batch four, 511 or 512 positions, bag size 16, seed 1234
and the 1,287,967 real indic3 byte rows. Inputs and weights are synthetic.
Native-BF16 full-step speed, production throughput and convergence remain
unmeasured. A separate local CPU BF16 trial at width 128 differed from stock
despite successful replay. The CPU run in the attached report passed. The
normal callback keeps CPU and native BF16 on stock.

### Native-BF16 shape-level probe

The standalone probe directly calls the symmetric-block implementation for
three shapes on one CUDA GPU with native BF16 (compute capability 8.9), using
PyTorch 2.14.1 and CUDA 13.0. It does not change the callback or trainer
dispatch. Directions and first Muon parameter updates were bit-equal to stock
BF16 for all three shapes, and the candidate repeated bit-equal. The 15 paired
timing samples were faster for the block path on every shape, with non-
overlapping sample ranges.

| Batch × rows × columns | Stock median | Block median | Speedup | Direction/update |
|---|---:|---:|---:|---|
| 4 × 4096 × 4096 | 151.344 ms | 128.845 ms | 1.17× | bit-equal |
| 4 × 2048 × 4096 | 33.259 ms | 29.792 ms | 1.12× | bit-equal |
| 2 × 4096 × 2048 | 17.695 ms | 15.955 ms | 1.11× | bit-equal |

These are isolated Newton-Schulz timings and a first-update parity check on one
GPU, not a full Muon step or a main-run GPU result. The normal native-BF16
callback still returns stock, so this probe does not demonstrate training-step
speed or quality. The JSON with raw samples and the standalone runner are
`native-bf16-muon-ns.json` and `native_bf16_probe.py`. The probe needs no
indic3 table, checkpoint, trainer, or Triton installation.

```sh
python teams/04-ke2/muon_ns/native_bf16_probe.py \
  --seed 1234 --warmup 15 --repeats 15 --muon-lr 0.006 \
  --output native-bf16-muon-ns.json
```

## Reproduction

From the repository root with PyTorch 2.15.0, NumPy and pytest installed:

```sh
OMP_NUM_THREADS=1 python -m pytest -q teams/04-ke2/muon_ns/test_symmetric_ns.py
```

For the GPU run, open `muon_ns_comparison.ipynb` in a private Kaggle session,
attach the approved indic3 byte table privately and run all cells with Internet
and one GPU. Supply byte_table_bytes.bin, byte_table_lengths.u8 and
byte_table_offsets.u32 together, extracted or at the root of
`indic3-tst-private.zip`. The notebook checks each SHA256 and installs
PyTorch 2.15.0 in an isolated environment. Keep the dictionary private.
The result is `muon-ns-comparison.json`. Selection can differ on another GPU.
See jobs.cuda0baseline through jobs.cuda3baseline for raw step samples,
and jobs.cuda followed by the matrix dimensions for screen samples.

The notebook embeds the run snapshot, including public lab sources from
b725816f53e87966928e850fee14d3dfdae5f6c5 and the lab's small test fixture.
`ns_compare.py` is the exact worker inside that bundle. Run it through the
notebook, which supplies its imports. The measured worker temporarily replaces
the callback inside isolated processes. The separately extracted
`symmetric_ns.py` adds conservative dispatch guards and needs its own CUDA
verification before integration. The raw measurements apply to the worker.

## Basis

- Team 5's `teams/05-architecture/harness/week2/optim.py` provides the coefficients, normalization and orientation.
- Team 6's `teams/06-performance/models/optim.py` uses baddbmm for Polar Express. This screen keeps Team 5's polynomial.
- [Gram Newton-Schulz](https://theses-dissertations.princeton.edu/entities/publication/82aefe49-ac84-4e3b-8118-cf98ba272f49) motivated the rectangular comparison and use of symmetry.
