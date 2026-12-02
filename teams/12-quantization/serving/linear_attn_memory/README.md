# Linear-attention memory at 8k, 32k and 128k: V4's DeltaNet state against the KV cache

Lead item 8's linear-attention part, which G6 lead item 7 shares: memory against context at 8k, 32k and 128k, compared with full attention.
[`#934`](../speculative/README.md) and [`#910`](../kv_cache/llamacpp/README.md) measured the dry run 2 shape, which has only full-attention layers. This page covers the **V4 body** (`The-School-of-AI/LLM` @ `2c18402e`, `Model1B`, the class G6's Lab 5 1(b) baseline runs, #995). V4 has 6 Gated DeltaNet layers and 2 GSA (gated sparse attention) layers, in the order DDDGDDDG. The DeltaNet rows are measured on V4's own kernels; the GSA and full-attention rows are computed (see "Measured and computed" below).

**In one minute**

- **A DeltaNet layer keeps 2 MiB at any context length.** V4's own kernel, `chunk_gated_delta_rule` from flash-linear-attention, returns a `[1, 32, 128, 128]` fp32 state after a prefill of 8k, 32k or 128k tokens: one 128 × 128 matrix per head. One decode step from that state gives a state of the same size.
- **A GSA layer grows like full attention: 16.25 KiB per token (computed).** GSA's indexer picks the top-k keys for each query, but it picks from every key stored, so a decoder must keep all of them. With the assumed GSA layout (16 KV heads × 256, no grouped-query attention, below), that is 16 KiB of K/V per token, plus a 256-byte indexer key (1.6% more).
- **V4 needs 3.8–3.9× less than the same model with all 8 layers full attention:** 4.07 GiB against 16 GiB at 128k, because only 2 of the 8 layers grow.
- **The measured DeltaNet state equals the closed-form bytes** (`closed_form()` in `v4_state_memory.py`), checked by `test_v4_state_memory.py`.

> [!NOTE]
> V4 has no decode cache. DeltaNet runs with `output_final_state=False`, and GSA keeps no K/V between calls. These numbers are what a decoder would have to keep at B = 1: the DeltaNet state measured on V4's kernels, the GSA and full-attention cache computed. They are not a run of a V4 decoder, and weights and activations are not included.

## Measured and computed

- **Measured on V4's kernels:** the DeltaNet rows. `chunk_gated_delta_rule` (prefill) and `fused_recurrent_gated_delta_rule` (one decode step) from flash-linear-attention return the state; its size and the prefill peak come from `torch.cuda.memory_allocated` / `max_memory_allocated`.
- **Computed:** the GSA and full-attention rows. The script allocates K, V and the indexer keys as plain tensors at the closed-form size, so `memory_allocated` gives back the closed form by construction; no GSA kernel runs. The "one decode step" column is one `F.scaled_dot_product_attention` call against those tensors (torch SDPA, not V4's GSA kernel).
- **GSA layout assumed from the config:** 16 heads × 256 with no grouped-query attention comes from `Model1B`'s `ModelConfig` defaults at `2c18402e` (as copied in `teams/06-performance/models/v4_kas.py`, `V4_2B_SHAPE`: `gsa_num_heads=16, gsa_head_dim=256`), not from a built GSA layer. The indexer key (one shared head, d_idx 128, bf16) is an assumption: `V4_2B_SHAPE` does not name it. A different d_idx changes only the indexer part (256 bytes per token per layer at 128).

## Results

One NVIDIA A100 80GB PCIe on Modal (an earlier run of the same code on an A100-SXM4-80GB gave the same numbers), at V4's pins (`requirements/stable-cu128.txt`): torch 2.7.1+cu128, triton 3.3.1, flash-linear-attention 0.4.2 @ `d792da6`. V4 2B shape: hidden 4096, DeltaNet 32 heads × 128; GSA 16 heads × 256 and indexer d_idx 128 as assumed above. The raw output is in [`results/v4_state_memory_a100.json`](results/v4_state_memory_a100.json).

**Per layer, B = 1:**

| context | DeltaNet state (measured) | GSA: K/V + indexer keys (computed) | full attention: K/V (computed) | one decode step on that cache (SDPA, measured) |
|---|---:|---:|---:|---:|
| 8k | 2.0 MiB | 130 MiB | 128 MiB | +0.2 MiB |
| 32k | 2.0 MiB | 520 MiB | 512 MiB | +0.2 MiB |
| 128k | 2.0 MiB | 2,080 MiB | 2,048 MiB | +0.2 MiB |

**Whole model, B = 1 (6 DeltaNet + 2 GSA, against 8 full-attention layers):**

| context | V4 | all 8 layers full attention | ratio |
|---|---:|---:|---:|
| 8k | 272 MiB | 1,024 MiB | 3.76× |
| 32k | 1,052 MiB | 4,096 MiB | 3.89× |
| 128k | 4,172 MiB | 16,384 MiB | 3.93× |

The V4 column mixes the two kinds: 6 measured DeltaNet states plus 2 computed GSA caches. The all-full-attention column is computed.

The V4 totals include the DeltaNet short-convolution tails (q, k, v: 3 × 4096 × 3 bf16, 72 KiB per layer). These come from the closed form only: V4 has no decode path that holds them, so they were not measured.

**Per 1k tokens, next to [`#910`](../kv_cache/llamacpp/README.md).** At f16/bf16, V4 adds 32.5 MiB per 1k tokens (two GSA layers) on top of a fixed 12.4 MiB of DeltaNet state. The same V4 shape with all 8 layers full attention would add 128 MiB per 1k. The dry run 2 shape, which #910 measured in llama.cpp, adds 4 MiB per 1k (8 layers, 2 KV heads × 64). V4's GSA layers cost more per layer than dry run 2's layers, because V4 has 16 KV heads against dry run 2's 2.

**Prefill is not 2 MiB.** While a DeltaNet layer processes the whole prompt, the chunked kernel's working memory peaks at 675 MiB at 8k, 1,670 MiB at 32k and 6,674 MiB at 128k, above the inputs. That memory is freed once the state is out. A long-prompt server still needs room for it, or a prompt split into pieces that each start from the previous state.

## Why it comes out this way

- **DeltaNet:** the gated delta rule updates one d_k × d_v matrix per head, S_t = S_{t−1} (α_t (I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ (Gated DeltaNet, arXiv 2412.06464, "Formulation: Gated Delta Rule" [`2412.06464#0020`]). Each new token is written into the same matrix, so its size does not depend on T (Session 8, "fixed-size state" [`sessions/raw/session_08_lesson.md`]).
- **GSA:** with a lightning indexer, each query scores the stored tokens and "retrieves only the key-value entries corresponding to the top-k index scores" (DeepSeek-V3.2, arXiv 2512.02556 [`2512.02556#0006`]). The top-k changes with every query, so every K/V entry has to stay. Sparse selection saves attention compute, not cache memory.
- **The cache formula:** 2 × layers × KV heads × head dim × bytes per element, per token (Session 8 §10, "The cache bill" [`sessions/raw/session_08_lesson.md#0029`]). Kimi Linear (arXiv 2510.26692 [`2510.26692#0004`]) uses the same 3:1 mix of linear and full-attention layers as V4 (6:2) and reports that it "reduces memory and KV-cache usage by up to 75%". V4's saving here (measured DeltaNet state, computed GSA cache) is 73–75% (3.76–3.93×).

## Run it

```bash
modal run v4_state_memory.py --out results/v4_state_memory_a100.json     # about 10 min the first time (image build)
python -m pytest test_v4_state_memory.py -q                               # CPU, no modal
```
