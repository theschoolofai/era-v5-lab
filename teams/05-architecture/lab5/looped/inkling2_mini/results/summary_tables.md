## A1 loss per pass count (NLL nats/token ; bits per byte), exact

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp (6 digits), ctx 2048, ubatch 512, 180 held-out documents (15 slices, 532,013 scored bytes), released Inkling-2-Mini-IQ4_NL.gguf; one run per pass count. Pass counts other than 3 are out of distribution for this file (it declares loop.count 3, loop.varying false). bpb = total NLL / (scored UTF-8 bytes x ln 2); the first token of each 2,048-token window has no prediction and is not scored.

| slice | docs | scored tok | scored bytes | 1p nll/tok | 1p bpb | 2p nll/tok | 2p bpb | 3p nll/tok | 3p bpb | 4p nll/tok | 4p bpb | 5p nll/tok | 5p bpb | 6p nll/tok | 6p bpb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 23 | 8503 | 35848 | 3.0333 | 1.0380 | 2.8068 | 0.9605 | 2.4098 | 0.8247 | 2.6825 | 0.9180 | 2.6037 | 0.8910 | 2.4465 | 0.8372 |
| hi | 7 | 4544 | 35291 | 2.8643 | 0.5321 | 2.6799 | 0.4978 | 1.9180 | 0.3563 | 2.2772 | 0.4230 | 2.1771 | 0.4044 | 1.9654 | 0.3651 |
| bn | 7 | 4707 | 34692 | 2.8195 | 0.5519 | 2.6277 | 0.5144 | 1.8560 | 0.3633 | 2.2142 | 0.4334 | 2.1449 | 0.4199 | 1.9230 | 0.3764 |
| ta | 5 | 4823 | 35027 | 3.0446 | 0.6048 | 2.8495 | 0.5661 | 2.0560 | 0.4084 | 2.4279 | 0.4823 | 2.3278 | 0.4624 | 2.1135 | 0.4198 |
| te | 7 | 6174 | 35939 | 2.7608 | 0.6843 | 2.5602 | 0.6345 | 1.7695 | 0.4386 | 2.0751 | 0.5143 | 2.0544 | 0.5092 | 1.8262 | 0.4526 |
| kn | 9 | 7423 | 34541 | 2.6179 | 0.8117 | 2.5209 | 0.7816 | 1.7461 | 0.5414 | 2.0242 | 0.6276 | 1.9743 | 0.6121 | 1.7892 | 0.5547 |
| ml | 9 | 6655 | 34874 | 2.4654 | 0.6787 | 2.3259 | 0.6403 | 1.4656 | 0.4035 | 1.8101 | 0.4983 | 1.6533 | 0.4552 | 1.5102 | 0.4158 |
| mr | 6 | 5256 | 35604 | 3.5163 | 0.7489 | 3.3205 | 0.7072 | 2.1581 | 0.4596 | 2.6499 | 0.5644 | 2.4934 | 0.5310 | 2.2256 | 0.4740 |
| gu | 7 | 7745 | 35951 | 2.5863 | 0.8038 | 2.4090 | 0.7487 | 1.6048 | 0.4988 | 2.0122 | 0.6254 | 1.8659 | 0.5799 | 1.6683 | 0.5185 |
| pa | 5 | 7876 | 35965 | 2.4244 | 0.7660 | 2.2702 | 0.7172 | 1.4546 | 0.4596 | 1.8965 | 0.5992 | 1.6813 | 0.5312 | 1.5173 | 0.4794 |
| or | 7 | 7674 | 35648 | 2.6083 | 0.8101 | 2.6087 | 0.8102 | 1.6546 | 0.5139 | 2.0132 | 0.6252 | 1.9445 | 0.6039 | 1.7071 | 0.5302 |
| as | 4 | 6250 | 35056 | 3.0512 | 0.7848 | 2.8968 | 0.7451 | 1.8290 | 0.4705 | 2.2819 | 0.5869 | 2.2411 | 0.5765 | 1.8813 | 0.4839 |
| math | 18 | 10445 | 35936 | 2.0904 | 0.8766 | 1.9164 | 0.8036 | 1.4364 | 0.6023 | 1.7124 | 0.7181 | 1.6001 | 0.6710 | 1.5198 | 0.6373 |
| sci | 26 | 7363 | 35825 | 2.7134 | 0.8046 | 2.4764 | 0.7343 | 2.0815 | 0.6172 | 2.3612 | 0.7001 | 2.2847 | 0.6775 | 2.1191 | 0.6283 |
| code | 40 | 12284 | 35816 | 1.4579 | 0.7214 | 1.3922 | 0.6888 | 0.8845 | 0.4377 | 1.1103 | 0.5494 | 1.0953 | 0.5420 | 0.8967 | 0.4437 |
| ALL(pooled) | 180 | 107722 | 532013 | 2.5628 | 0.7486 | 2.4101 | 0.7040 | 1.6900 | 0.4937 | 2.0260 | 0.5918 | 1.9348 | 0.5652 | 1.7406 | 0.5085 |
| ALL(mean of slices) | 180 | 107722 | 532013 | 2.6703 | 0.7478 | 2.5107 | 0.7034 | 1.7550 | 0.4930 | 2.1032 | 0.5910 | 2.0095 | 0.5645 | 1.8073 | 0.5078 |

## Bootstrap (stratified by slice, resampling documents, 2000 resamples, seed 0): point estimate and 95% percentile interval of bpb

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp (6 digits), ctx 2048, ubatch 512, 180 held-out documents (15 slices, 532,013 scored bytes), released Inkling-2-Mini-IQ4_NL.gguf. Pass counts other than 3 are out of distribution for this file.

| passes | pooled bpb [95% CI] | mean-of-slices bpb [95% CI] | pooled bpb minus 3-pass pooled bpb [95% CI, paired] |
|---|---|---|---|
| 1 | 0.7486 [0.7247, 0.7708] | 0.7478 [0.7305, 0.7630] | +0.2549 [+0.2465, +0.2630] |
| 2 | 0.7040 [0.6794, 0.7258] | 0.7034 [0.6843, 0.7188] | +0.2103 [+0.2004, +0.2198] |
| 3 | 0.4937 [0.4744, 0.5125] | 0.4930 [0.4765, 0.5073] | +0.0000 [+0.0000, +0.0000] |
| 4 | 0.5918 [0.5706, 0.6122] | 0.5910 [0.5743, 0.6054] | +0.0981 [+0.0938, +0.1025] |
| 5 | 0.5652 [0.5436, 0.5856] | 0.5645 [0.5456, 0.5791] | +0.0715 [+0.0668, +0.0761] |
| 6 | 0.5085 [0.4890, 0.5277] | 0.5078 [0.4909, 0.5230] | +0.0148 [+0.0134, +0.0162] |

## A2 speed and memory (pp512 / tg128, batch 1, mean of 3 reps; same build and flags)

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal, -ngl 99, flash attention auto, f16 KV, 8 threads), tools/bench.cpp, one model load per pass count, n_ctx 648 (pp 512 + tg 128 + 8), one warm-up then 3 timed reps, prompt = first 512 tokens of 6 held-out C4 documents, released Inkling-2-Mini-IQ4_NL.gguf. These tools use llama_context_default_params, so the sliding-window layers hold a full-size cache (swa_full true); the KV column is at 768 cells only. Max RSS is dominated by the memory-mapped weights and the peak footprint excludes mapped file pages, so neither says how much GPU memory a pass count needs.

| passes | layer visits | pp512 tok/s (reps) | tg128 tok/s (reps) | weights MiB (Metal+CPU) | KV MiB @ n_ctx=648 (768 cells) | recurrent MiB | compute MiB (Metal+CPU) | max RSS GiB | peak footprint GiB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 663.2 (670, 684, 635) | 41.93 (43.4, 41.2, 41.1) | 16800 | 72 | 1.8 | 788+15 | 16.66 | 0.29 |
| 2 | 36 | 432.1 (433, 432, 431) | 29.65 (29.6, 29.7, 29.7) | 16800 | 108 | 2.7 | 788+15 | 16.71 | 0.34 |
| 3 | 48 | 302.4 (310, 286, 311) | 21.94 (21.9, 21.5, 22.4) | 16800 | 144 | 3.7 | 788+15 | 16.75 | 0.39 |
| 4 | 60 | 230.5 (246, 210, 236) | 17.63 (18.0, 17.2, 17.7) | 16800 | 180 | 4.6 | 788+15 | 16.81 | 0.44 |
| 5 | 72 | 201.2 (202, 200, 202) | 14.87 (14.9, 14.9, 14.9) | 16800 | 216 | 5.5 | 788+15 | 16.87 | 0.49 |
| 6 | 84 | 169.3 (171, 169, 168) | 12.68 (12.7, 12.7, 12.7) | 16800 | 252 | 6.4 | 788+15 | 16.90 | 0.53 |
