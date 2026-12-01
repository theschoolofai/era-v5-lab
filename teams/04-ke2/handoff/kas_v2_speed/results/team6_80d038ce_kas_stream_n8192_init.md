Team 4's referee on Team 6's arms. V 131,072, N 8192, parameters: KASHead init scales (the referee's --init-scale); mask: none: tok_dropout 0, as Team 6's timed loop runs. Reference: KASHead in float64. Gate: TSAI's (loss 1e-4, gradients 3e-2 relative; MTP arms: each head's loss within 1e-4, the sum as information only). torch 2.14.1+cu130, triton 3.8.0; nothing timed here. A row counts only if it passes the gate and is bit-equal twice under both settings.

| arm | cap | d | dtype (maths) | loss abs vs fp64 | grad rel max (params and dh) | dh rel | bit-equal twice, default | bit-equal twice, deterministic | TSAI gate | counts |
|---|---|---|---|---|---|---|---|---|---|---|
| kas_stream | 15.0 | 768 | bf16 inputs cast by the arm, fp32 accumulation | 3.6e-06 | 2.3e-02 | 5.4e-03 | Y | Y | PASS | yes |
| kas_stream | 15.0 | 4096 | bf16 inputs cast by the arm, fp32 accumulation | 2.7e-05 | 5.2e-03 | 5.2e-03 | Y | Y | PASS | yes |
