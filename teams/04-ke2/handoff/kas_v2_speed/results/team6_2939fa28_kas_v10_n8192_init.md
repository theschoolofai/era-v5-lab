Team 4's referee on Team 6's arms. V 131,072, N 8192, parameters: KASHead init scales (the referee's --init-scale); mask: none: tok_dropout 0, as Team 6's timed loop runs. Reference: KASHead in float64. Gate: TSAI's (loss 1e-4, gradients 3e-2 relative; MTP arms: each head's loss within 1e-4, the sum as information only). torch 2.14.1+cu130, triton 3.8.0; nothing timed here. A row counts only if it passes the gate and is bit-equal twice under both settings.

| arm | cap | d | dtype (maths) | loss abs vs fp64 | grad rel max (params and dh) | dh rel | bit-equal twice, default | bit-equal twice, deterministic | TSAI gate | counts |
|---|---|---|---|---|---|---|---|---|---|---|
| kas_v10 | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | 2.1e-05 | 9.0e-03 | 9.0e-03 | Y | Y | PASS | yes |
| kas_v10_mtp3_shared | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 2.2e-05; sum 3.0e-06 (info) | 7.1e-03 | 6.7e-03 | Y | Y | PASS | yes |
| kas_v10_mtp3_perhead | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 2.1e-05; sum 3.0e-06 (info) | 9.0e-03 | 9.0e-03 | Y | Y | PASS | yes |
| fold_mtp3_shared | - | 768 | bf16 matmuls (autocast), fp32 accumulation | per head <= 8.5e-06; sum 1.4e-06 (info) | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| fold_mtp3_perhead | - | 768 | bf16 matmuls (autocast), fp32 accumulation | per head <= 8.5e-06; sum 1.4e-06 (info) | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| dense_mtp3 | - | 768 | bf16 matmuls (autocast), fp32 accumulation | per head <= 8.5e-06; sum 1.4e-06 (info) | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| fold_cached | - | 768 | bf16 matmuls (autocast), fp32 accumulation | 3.3e-06 | 1.2e-02 | 1.2e-02 | Y | Y | PASS | yes |
| kas_v10 | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 4.9e-05 | 7.0e-03 | 7.0e-03 | Y | Y | PASS | yes |
| kas_v10_mtp3_shared | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 5.9e-05; sum 1.3e-04 (info) | 9.2e-03 | 8.7e-03 | Y | Y | PASS | yes |
| kas_v10_mtp3_perhead | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | per head <= 5.9e-05; sum 1.3e-04 (info) | 7.1e-03 | 7.0e-03 | Y | Y | PASS | yes |
| fold_mtp3_shared | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | per head <= 4.0e-05; sum 5.9e-05 (info) | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| fold_mtp3_perhead | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | per head <= 4.0e-05; sum 5.9e-05 (info) | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| dense_mtp3 | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | per head <= 4.0e-05; sum 5.9e-05 (info) | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
| fold_cached | - | 4096 | bf16 matmuls (autocast), fp32 accumulation | 2.7e-05 | 1.5e-02 | 1.5e-02 | Y | Y | PASS | yes |
