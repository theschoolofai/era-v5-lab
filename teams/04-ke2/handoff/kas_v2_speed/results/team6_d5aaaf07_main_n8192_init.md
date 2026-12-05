Team 4's referee on Team 6's arms. V 131,072, N 8192, parameters: KASHead init scales (the referee's --init-scale); mask: none: tok_dropout 0, as Team 6's timed loop runs. Reference: KASHead in float64. Gate: TSAI's (loss 1e-4, gradients 3e-2 relative; MTP arms: each head's loss within 1e-4, the sum as information only). torch 2.14.1+cu130, triton 3.8.0; nothing timed here. A row counts only if it passes the gate, is bit-equal twice under both settings and ran on the pinned kas_v2.py. Not covered: parameters at KASHead's init scales only (--init-scale), not trained values; no token mask: vocabulary dropout off, as Team 6's timed loop; check_fold.py covers the mask paths; one shape: N 8,192 tokens, V 131,072 (p1536), d 768 and 4096; one GPU class per report: the CUDA device it ran on; nothing timed: ms and peak memory are Team 6's measurements.

| arm | cap | d | dtype (maths) | loss abs vs fp64 | grad rel max (params and dh) | dh rel | bit-equal twice, default | bit-equal twice, deterministic | TSAI gate | counts |
|---|---|---|---|---|---|---|---|---|---|---|
| gather | - | 768 | fp32 throughout | 4.9e-07 | 1.8e-06 | 1.7e-06 | Y | Y | PASS (fp32 class PASS) | yes |
| fold_cached | - | 768 | bf16 matmuls (autocast), fp32 accumulation | 3.3e-06 | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| fold_chunked | - | 768 | fp32 throughout | 4.9e-07 | 2.6e-06 | 2.6e-06 | Y | Y | PASS (fp32 class PASS) | yes |
| fold_liger | - | 768 | bf16 inputs cast by the arm, fp32 accumulation | 3.3e-06 | 4.0e-02 | 6.5e-03 | Y | Y | **FAIL** | no |
| fold_cce | - | 768 | bf16 inputs cast by the arm, fp32 accumulation | 3.3e-06 | 1.7e-02 | 5.0e-03 | **N** | **N** | PASS | no |
| dense_cached | - | 768 | bf16 matmuls (autocast), fp32 accumulation | 3.3e-06 | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| dense_liger | - | 768 | bf16 inputs cast by the arm, fp32 accumulation | 3.3e-06 | 6.5e-03 | 6.5e-03 | Y | Y | PASS | yes |
| dense_cce | - | 768 | bf16 inputs cast by the arm, fp32 accumulation | 3.3e-06 | 5.0e-03 | 5.0e-03 | **N** | **N** | PASS | no |
| gather_cap | 15.0 | 768 | fp32 throughout | 2.4e-07 | 2.3e-06 | 2.3e-06 | Y | Y | PASS (fp32 class PASS) | yes |
| kas_stream | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | 3.6e-06 | 2.3e-02 | 5.4e-03 | Y | Y | PASS | yes |
| kas_v10 | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | 2.1e-05 | 9.0e-03 | 9.0e-03 | Y | Y | PASS | yes |
| fold_mtp3_shared | - | 768 | bf16 matmuls (autocast), fp32 accumulation | per head <= 8.5e-06; sum 1.4e-06 (info) | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| fold_mtp3_perhead | - | 768 | bf16 matmuls (autocast), fp32 accumulation | per head <= 8.5e-06; sum 1.4e-06 (info) | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| dense_mtp3 | - | 768 | bf16 matmuls (autocast), fp32 accumulation | per head <= 8.5e-06; sum 1.4e-06 (info) | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| kas_v10_mtp3_shared | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 2.2e-05; sum 3.0e-06 (info) | 7.1e-03 | 6.7e-03 | Y | Y | PASS | yes |
| kas_v10_mtp3_perhead | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 2.1e-05; sum 3.0e-06 (info) | 9.0e-03 | 9.0e-03 | Y | Y | PASS | yes |
| gather | - | 4096 | fp32 throughout | 2.3e-08 | 2.3e-06 | 2.3e-06 | Y | Y | PASS (fp32 class PASS) | yes |
| fold_cached | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | 2.7e-05 | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| fold_chunked | - | 4096 | fp32 throughout | 2.3e-08 | 6.4e-06 | 6.4e-06 | Y | Y | PASS (fp32 class PASS) | yes |
| fold_liger | - | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 2.7e-05 | 3.2e-02 | 8.6e-03 | Y | Y | **FAIL** | no |
| fold_cce | - | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 2.7e-05 | 1.0e-02 | 4.6e-03 | **N** | **N** | PASS | no |
| dense_cached | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | 2.7e-05 | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| dense_liger | - | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 2.7e-05 | 8.6e-03 | 8.6e-03 | Y | Y | PASS | yes |
| dense_cce | - | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 2.7e-05 | 4.6e-03 | 4.6e-03 | **N** | **N** | PASS | no |
| gather_cap | 15.0 | 4096 | fp32 throughout | 1.0e-07 | 2.4e-06 | 2.4e-06 | Y | Y | PASS (fp32 class PASS) | yes |
| kas_stream | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 2.7e-05 | 5.2e-03 | 5.2e-03 | Y | Y | PASS | yes |
| kas_v10 | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 4.9e-05 | 7.0e-03 | 7.0e-03 | Y | Y | PASS | yes |
| fold_mtp3_shared | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | per head <= 4.0e-05; sum 5.9e-05 (info) | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| fold_mtp3_perhead | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | per head <= 4.0e-05; sum 5.9e-05 (info) | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| dense_mtp3 | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | per head <= 4.0e-05; sum 5.9e-05 (info) | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| kas_v10_mtp3_shared | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 5.9e-05; sum 1.3e-04 (info) | 9.2e-03 | 8.7e-03 | Y | Y | PASS | yes |
| kas_v10_mtp3_perhead | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 5.9e-05; sum 1.3e-04 (info) | 7.1e-03 | 7.0e-03 | Y | Y | PASS | yes |
