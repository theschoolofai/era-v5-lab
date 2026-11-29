# Deletion Tuning on a quantized base (Team 12 with Team 10, Lab 5)

**Scope and limits:** Qwen/Qwen3-0.6B-Base (revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`), `gate` targets, wikitext-2 (raw) with next-token loss on every token, 400 steps, batch 8 x 512 tokens, lr 0.0005, seed 1, one seed. A small-scale mechanics check on a small base model: not an SFT slice, not a main-run claim, and not G10's chat-format question. Held-out NLL is on 200 wikitext-2 test windows; intervals are paired bootstrap over windows, not over seeds. The loop is simpler than `sft/bench/train.py` (constant lr, no warmup, no cosine, no clipping), the same for every arm. Q8_0 and Q4_0 are llama.cpp's block formats (checked against gguf-py), kept packed on the targeted layers.

**Exact reproduction:**
```bash
python teams/12-quantization/dt_quant/dt_on_quantized.py --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --out results.json --arms base,base_q8_0,base_q4_0,dt,dt_q8_0,dt_q4_0,dt_then_q8_0,dt_then_q4_0 --steps 400 --batch 8 --micro 2 --length 512 --train-windows 2000 --test-windows 200 --lr 0.0005 --seed 1 --device cuda --grad-check
```
On Kaggle: G12 notebook `dt_on_quantized.ipynb` version `38dd373945f2`. G12 PR: https://github.com/theschoolofai/era-v5-lab/pull/889. Raw output: `results.json`.

| Arm | Held-out NLL | Paired change vs same-format base (95% interval) | Deleted (% of targeted) | Prior-deleted at init | Weights stored (GB) | DT state (GB) | Peak CUDA (GB) | Train (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `base` (no DT, unquantized) | 2.8337 | - | - | - | 1.76 | 0.00 | 2.385 | 0.0 |
| `base_q8_0` (no DT, Q8_0) | 2.8379 | - | - | - | 0.47 | 0.00 | 2.444 | 0.2 |
| `base_q4_0` (no DT, Q4_0) | 2.9842 | - | - | - | 0.25 | 0.00 | 2.434 | 0.2 |
| `dt` (DT, unquantized base) | 2.5989 | -0.2347 [-0.2472, -0.2227] | 1.729 | 42,920 | 1.76 | 1.41 | 10.667 | 1940.8 |
| `dt_q8_0` (DT on Q8_0 base) | 2.5998 | -0.2382 [-0.2508, -0.2262] | 1.720 | 42,929 | 0.47 | 1.41 | 10.764 | 1986.7 |
| `dt_q4_0` (DT on Q4_0 base) | 2.6755 | -0.3087 [-0.3215, -0.2961] | 1.602 | 42,940 | 0.25 | 1.41 | 10.72 | 1974.8 |
| `dt_then_q8_0` (DT then quantize to Q8_0) | 2.6033 | - | 1.729 | - | 0.47 | 0.00 | - | - |
| `dt_then_q4_0` (DT then quantize to Q4_0) | 2.7630 | - | 1.729 | - | 0.25 | 0.00 | - | - |

Direct comparison with DT on the unquantized base (paired, 95% interval): `dt_q8_0-dt` +0.0008 [+0.0000, +0.0016]; `dt_q4_0-dt` +0.0766 [+0.0727, +0.0805].

DT first and quantize the baked weights after, against DT learned on the quantized base (paired; a positive change means the baked model is worse): `dt_then_q8_0-dt_q8_0` +0.0035 [+0.0026, +0.0045]; `dt_then_q4_0-dt_q4_0` +0.0875 [+0.0836, +0.0913].

The change against the same-format base mixes two things: the mask is trained on wikitext-2 training windows and scored on held-out wikitext-2 windows, so it includes adaptation to that text as well as the effect of deleting weights. It is not a claim that deletion improves the model; the comparisons that isolate the quantized base are the two above.

## Optimizer and mask overhead

DT keeps one FP32 logit per targeted weight, its gradient, and two Adam moments: 4 + 4 + 8 = **16 bytes per masked weight**, whatever the base format. Here 88,080,384 weights are targeted, so the DT state is **1.41 GB** (the `DT state` column). All decoder linear weights are stored as: DT, unquantized base: 1.76 GB, DT on Q8_0 base: 0.47 GB, DT on Q4_0 base: 0.25 GB. A quantized base can therefore save at most the weight part of the memory. The `Weights stored` column is storage, not training memory: the `Peak CUDA` column is what the run measured, and it need not fall with the format, because the packed layer dequantizes on every read and `W * mask` keeps that float32 copy for backward. Read the `Peak CUDA` column before claiming any training-memory saving.

Weights that Q8_0 or Q4_0 rounded to exactly zero are kept out of the Wanda prior's threshold (otherwise the share of a layer at zero sets the threshold to 0 and no weight is marked); `Prior-deleted at init` should be of the same order on every DT arm.

## Gradient coverage (instructor's rule, 28 Nov)

After one forward and backward, every trainable parameter whose gradient is None or all zero, with the packed fast path on and off (off = the same quantized values stored dense). The only trainable parameters are the mask logits (`gate`), one per targeted layer.

| Base | Trainable parameters | None (on / off) | All zero (on / off) | Zero gradient elements (on) | Same lists | Max gradient difference |
|---|---:|---|---|---:|---|---:|
| q8_0 | 28 | 0 / 0 | 0 / 0 | 0.775% | True | 0.00e+00 |
| q4_0 | 28 | 0 / 0 | 0 / 0 | 12.097% | True | 0.00e+00 |

Where a list is not empty, the parameters are named in `results.json` (`grad_coverage`); each needs a reason before this counts as passed.
