## Per-slice intervals, released model (A1)

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), ctx 2048, ubatch 512, 180 held-out documents (15 slices, 532,013 scored bytes), one run per pass count. Released model = Inkling-2-Mini-IQ4_NL.gguf (A1 files, 6-digit per-document output); variable-loop research model = TML-d24-varloop-research-IQ4_NL.gguf (V1 files, 17 digits). Document bootstrap stratified by slice, 10000 resamples, seed 12345; printed value = point estimate, bracket = 95% percentile interval. Every pass count other than 3 is out of distribution for the released model. Entries: bpb at 3 passes; (bpb at 1 pass / bpb at 3 passes - 1) in percent; bpb(6p) - bpb(3p); share of resamples in which 3 passes is the lowest of the six; documents (of the slice) whose lowest loss is at 3 passes. Slices with 4 to 6 documents have intervals that are too narrow (4 documents give only 35 distinct resamples).

| slice | docs | 3p bpb | 1p over 3p, percent | 6p minus 3p, bpb | 3p lowest of 6 (resamples) | docs best at 3p |
|---|---|---|---|---|---|---|
| en | 23 | 0.8247 [0.7526, 0.9053] | +25.9 [+22.3, +29.6] % | +0.0125 [+0.0071, +0.0167] | 100.0 % | 19/23 |
| hi | 7 | 0.3563 [0.3207, 0.4133] | +49.3 [+44.4, +52.2] % | +0.0088 [+0.0058, +0.0143] | 100.0 % | 7/7 |
| bn | 7 | 0.3633 [0.3247, 0.4295] | +51.9 [+38.3, +63.6] % | +0.0131 [+0.0099, +0.0222] | 100.0 % | 7/7 |
| ta | 5 | 0.4084 [0.3509, 0.4358] | +48.1 [+45.5, +55.8] % | +0.0114 [+0.0074, +0.0134] | 100.0 % | 5/5 |
| te | 7 | 0.4386 [0.3796, 0.5073] | +56.0 [+49.5, +62.2] % | +0.0140 [+0.0099, +0.0190] | 100.0 % | 7/7 |
| kn | 9 | 0.5414 [0.4406, 0.6558] | +49.9 [+37.3, +65.4] % | +0.0134 [+0.0082, +0.0194] | 100.0 % | 8/9 |
| ml | 9 | 0.4035 [0.3806, 0.4404] | +68.2 [+60.6, +74.7] % | +0.0123 [+0.0093, +0.0166] | 100.0 % | 9/9 |
| mr | 6 | 0.4596 [0.3494, 0.5049] | +62.9 [+57.8, +81.0] % | +0.0144 [+0.0124, +0.0184] | 100.0 % | 6/6 |
| gu | 7 | 0.4988 [0.4406, 0.5668] | +61.2 [+54.6, +70.7] % | +0.0197 [+0.0172, +0.0220] | 100.0 % | 7/7 |
| pa | 5 | 0.4596 [0.4305, 0.4831] | +66.7 [+62.5, +75.7] % | +0.0198 [+0.0158, +0.0232] | 100.0 % | 5/5 |
| or | 7 | 0.5139 [0.4412, 0.5554] | +57.6 [+51.6, +70.1] % | +0.0163 [+0.0128, +0.0276] | 100.0 % | 7/7 |
| as | 4 | 0.4705 [0.4445, 0.5103] | +66.8 [+64.4, +68.5] % | +0.0134 [+0.0081, +0.0206] | 100.0 % | 4/4 |
| math | 18 | 0.6023 [0.5444, 0.6677] | +45.5 [+39.3, +53.1] % | +0.0350 [+0.0237, +0.0519] | 100.0 % | 18/18 |
| sci | 26 | 0.6172 [0.5874, 0.6488] | +30.4 [+26.6, +34.4] % | +0.0112 [+0.0087, +0.0136] | 100.0 % | 25/26 |
| code | 40 | 0.4377 [0.3937, 0.4877] | +64.8 [+58.4, +71.2] % | +0.0060 [+0.0032, +0.0092] | 100.0 % | 28/40 |

Per document, the lowest loss is at 3 passes for 162 of 180 documents; the others are best at 6 passes (18).

## The 3-to-1 pass increase in three units: Indic, code and Hindi against English

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), ctx 2048, ubatch 512, 180 held-out documents (15 slices, 532,013 scored bytes), one run per pass count. Released model = Inkling-2-Mini-IQ4_NL.gguf (A1 files, 6-digit per-document output); variable-loop research model = TML-d24-varloop-research-IQ4_NL.gguf (V1 files, 17 digits). Document bootstrap stratified by slice, 10000 resamples, seed 12345; printed value = point estimate, bracket = 95% percentile interval. Every pass count other than 3 is out of distribution for the released model. Entry = loss(1 pass) minus loss(3 passes) for the group minus the same for English, in the unit named; 'relative' is (loss(1p)/loss(3p) - 1) of the group minus English's, in percentage points. A relative increase is the same in every unit. Bits per character uses the characters of the scored part of each document (document characters per byte times scored bytes). Indic = hi, bn, ta, te, kn, ml, mr, gu, pa, or, as pooled (82 documents).

| model | group minus English | relative, points | nats per token | bits per byte | bits per character |
|---|---|---|---|---|---|
| released model | Indic (11 slices) | +32.4 [+27.8, +37.0] | +0.392 [+0.333, +0.453] | +0.0472 [+0.0249, +0.0714] | +0.4752 [+0.4428, +0.5081] |
| released model | code | +39.0 [+31.3, +46.3] | -0.050 [-0.113, +0.018] | +0.0704 [+0.0363, +0.1072] | +0.0698 [+0.0357, +0.1067] |
| released model | hi | +23.5 [+17.2, +28.2] | +0.323 [+0.245, +0.405] | -0.0376 [-0.0620, -0.0100] | +0.2363 [+0.1944, +0.2810] |
| released model | English itself | +25.9 [+22.3, +29.6] % | +0.623 [+0.572, +0.671] | +0.2133 [+0.1908, +0.2336] | +0.2139 [+0.1914, +0.2340] |
| variable-loop model | Indic (11 slices) | +2.1 [+1.6, +2.8] | +0.024 [+0.010, +0.039] | +0.0023 [-0.0024, +0.0073] | +0.0308 [+0.0248, +0.0375] |
| variable-loop model | code | +2.2 [+1.4, +3.0] | -0.009 [-0.023, +0.006] | +0.0022 [-0.0032, +0.0078] | +0.0022 [-0.0032, +0.0078] |
| variable-loop model | hi | +1.7 [+0.3, +3.4] | +0.025 [-0.004, +0.060] | -0.0023 [-0.0090, +0.0057] | +0.0175 [+0.0040, +0.0349] |
| variable-loop model | English itself | +1.8 [+1.3, +2.3] % | +0.044 [+0.031, +0.056] | +0.0151 [+0.0103, +0.0195] | +0.0151 [+0.0103, +0.0196] |

## A2: time per token against layer visits

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/bench.cpp, released IQ4_NL, batch 1, pp 512 / tg 128, mean of 3 repetitions per pass count (A2 table). Estimated, not a new measurement: a least-squares line through the six points, ms per token = intercept + slope x layer visits (visits = 6 + 12 x passes + 6).

| phase | intercept, ms | slope, ms per layer visit | largest residual, ms | speed at 1 pass over speed at 3 passes | exactly proportional would be |
|---|---|---|---|---|---|
| generation (tg128) | 1.29 | 0.921 | 0.70 | 1.91 | 2.00 |
| prompt processing (pp512) | -0.26 | 0.074 | 0.17 | 2.19 | 2.00 |
