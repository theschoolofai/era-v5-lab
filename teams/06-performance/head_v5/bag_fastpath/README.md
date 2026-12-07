# TST bag identity lookup

For identity codec matrices, `forward_bags` can form its byte-position lookup by rearranging the projection weights. Other codecs and compiled execution use the existing contractions. The identity decision is cached and recomputed if either codec buffer changes or is replaced.

Run the CPU checks from the repository root:

```sh
python -m pytest -q teams/06-performance/head_v5/bag_fastpath/test_bags.py
```

The Colab notebook contains the exact reference, proposal and benchmark used for `bag-finished-results.json`. The checked-in implementation subsequently received a comment about non-finite weights; its executable code is unchanged. Select a CUDA runtime and run all cells. It compares synthetic bags with an identity or changed codec, checks exact output and projection-gradient parity, alternates execution order and records ten samples after three warm-ups. The stored JSON substitutes generic hardware and CUDA-version descriptions. The codec check was already cached before timing; these are component forward-and-backward times, not full model steps. BF16 denotes parameter storage; the lookup calculation is FP32.

On a GPU, with torch 2.14.1, the identity cases were:

| dtype | width | bags of up to 16 | reference ms | proposal ms | peak allocated MiB, reference / proposal |
|---|---:|---:|---:|---:|---:|
| fp32 | 128 | 64 | 2.553 | 1.631 | 37.67 / 34.52 |
| fp32 | 512 | 512 | 7.528 | 5.341 | 99.03 / 98.77 |
| bf16 | 128 | 64 | 4.059 | 2.408 | 37.65 / 30.38 |
| bf16 | 512 | 512 | 6.850 | 5.181 | 98.35 / 83.13 |

The nonidentity fallback and identity cases passed exact output and projection-gradient parity in all eight runs. GPU peak allocation includes the process baseline. Initial identity detection, post-mutation CUDA behavior, residual-path parity and end-to-end training performance are not measured by this run.

The direct lookup can differ from the einsum path if projection weights contain NaN or Inf: multiplying non-finite values by zero in an einsum can propagate NaNs.
