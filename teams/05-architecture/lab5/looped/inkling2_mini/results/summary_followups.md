# Part A follow-ups: varloop, NVFP4, DSpark divergence

Run 30 Nov 2026 (IST) on the Apple M6 Mac. Models: varloop = `TML-d24-varloop-research-IQ4_NL.gguf` (loop.varying=true in the file; trained for 1 to 5 passes per the blog); released = `Inkling-2-Mini-IQ4_NL.gguf` (A1 results, 6-digit per-document output); NVFP4 = `Inkling-2-Mini-NVFP4.gguf` (native NVFP4 experts). Pass count is set with the `loop.count` override (3 = the file's own setting); 1 pass also needs `loop.varying=true` on the released and NVFP4 files.

## V1a. Varloop: bpb per slice at 1 to 6 passes

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. 6 passes is OUTSIDE the training range (1 to 5).

| slice | 1p | 2p | 3p | 4p | 5p | 6p (outside training range) |
|---|---|---|---|---|---|---|
| en | 0.8504 [0.7790, 0.9305] | 0.8413 [0.7719, 0.9199] | 0.8353 [0.7660, 0.9131] | 0.8344 [0.7662, 0.9125] | 0.8347 [0.7667, 0.9134] | 0.8350 [0.7676, 0.9133] |
| hi | 0.3724 [0.3351, 0.4310] | 0.3647 [0.3293, 0.4222] | 0.3596 [0.3255, 0.4170] | 0.3589 [0.3243, 0.4154] | 0.3587 [0.3236, 0.4160] | 0.3593 [0.3240, 0.4170] |
| bn | 0.3758 [0.3355, 0.4443] | 0.3682 [0.3292, 0.4359] | 0.3614 [0.3224, 0.4289] | 0.3610 [0.3226, 0.4280] | 0.3608 [0.3224, 0.4277] | 0.3616 [0.3234, 0.4281] |
| ta | 0.4152 [0.3515, 0.4422] | 0.4068 [0.3477, 0.4329] | 0.4006 [0.3430, 0.4260] | 0.3999 [0.3415, 0.4253] | 0.3999 [0.3413, 0.4255] | 0.4005 [0.3413, 0.4264] |
| te | 0.4545 [0.3887, 0.5282] | 0.4458 [0.3840, 0.5146] | 0.4380 [0.3792, 0.5039] | 0.4370 [0.3785, 0.5018] | 0.4372 [0.3784, 0.5024] | 0.4380 [0.3789, 0.5038] |
| kn | 0.5574 [0.4553, 0.6632] | 0.5483 [0.4462, 0.6547] | 0.5417 [0.4425, 0.6428] | 0.5408 [0.4423, 0.6412] | 0.5404 [0.4422, 0.6406] | 0.5410 [0.4415, 0.6413] |
| ml | 0.4131 [0.3912, 0.4482] | 0.4046 [0.3818, 0.4407] | 0.3946 [0.3720, 0.4313] | 0.3936 [0.3711, 0.4307] | 0.3932 [0.3707, 0.4311] | 0.3934 [0.3711, 0.4313] |
| mr | 0.4654 [0.3572, 0.5095] | 0.4559 [0.3448, 0.5002] | 0.4474 [0.3390, 0.4915] | 0.4464 [0.3374, 0.4900] | 0.4467 [0.3373, 0.4903] | 0.4471 [0.3371, 0.4905] |
| gu | 0.5154 [0.4557, 0.5873] | 0.5015 [0.4420, 0.5707] | 0.4929 [0.4312, 0.5620] | 0.4924 [0.4307, 0.5612] | 0.4920 [0.4310, 0.5595] | 0.4923 [0.4315, 0.5605] |
| pa | 0.4646 [0.4442, 0.4827] | 0.4546 [0.4343, 0.4735] | 0.4465 [0.4270, 0.4648] | 0.4453 [0.4260, 0.4634] | 0.4453 [0.4261, 0.4631] | 0.4454 [0.4264, 0.4632] |
| or | 0.5265 [0.4582, 0.5688] | 0.5147 [0.4463, 0.5564] | 0.5058 [0.4382, 0.5465] | 0.5044 [0.4368, 0.5443] | 0.5039 [0.4365, 0.5437] | 0.5042 [0.4365, 0.5441] |
| as | 0.4826 [0.4518, 0.5324] | 0.4713 [0.4440, 0.5136] | 0.4634 [0.4394, 0.5018] | 0.4633 [0.4390, 0.5014] | 0.4627 [0.4381, 0.5009] | 0.4632 [0.4383, 0.5016] |
| math | 0.6301 [0.5715, 0.6952] | 0.6169 [0.5583, 0.6830] | 0.6062 [0.5485, 0.6705] | 0.6068 [0.5496, 0.6710] | 0.6070 [0.5503, 0.6711] | 0.6080 [0.5514, 0.6717] |
| sci | 0.6352 [0.6049, 0.6666] | 0.6287 [0.5980, 0.6616] | 0.6246 [0.5937, 0.6574] | 0.6241 [0.5933, 0.6570] | 0.6244 [0.5937, 0.6570] | 0.6249 [0.5940, 0.6573] |
| code | 0.4516 [0.4078, 0.5012] | 0.4416 [0.3980, 0.4907] | 0.4342 [0.3914, 0.4820] | 0.4342 [0.3913, 0.4817] | 0.4345 [0.3915, 0.4820] | 0.4349 [0.3918, 0.4825] |
| ALL pooled | 0.5080 [0.4886, 0.5275] | 0.4983 [0.4793, 0.5177] | 0.4908 [0.4719, 0.5100] | 0.4901 [0.4714, 0.5091] | 0.4901 [0.4713, 0.5090] | 0.4906 [0.4719, 0.5095] |
| ALL mean of slices | 0.5073 [0.4908, 0.5219] | 0.4977 [0.4812, 0.5120] | 0.4901 [0.4739, 0.5040] | 0.4895 [0.4733, 0.5033] | 0.4894 [0.4732, 0.5033] | 0.4899 [0.4735, 0.5037] |

## V1b. Varloop: change in bpb vs 3 passes (paired), per slice

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. Entry = bpb(N passes) - bpb(3 passes), point [95% CI]; positive = worse than 3 passes. 6p is outside the training range.

| slice | 1p - 3p | 2p - 3p | 4p - 3p | 5p - 3p | 6p - 3p |
|---|---|---|---|---|---|
| en | +0.0151 [+0.0104, +0.0195] | +0.0059 [+0.0038, +0.0085] | -0.0009 [-0.0020, +0.0003] | -0.0007 [-0.0022, +0.0011] | -0.0003 [-0.0021, +0.0016] |
| hi | +0.0128 [+0.0077, +0.0196] | +0.0051 [+0.0031, +0.0084] | -0.0007 [-0.0021, +0.0007] | -0.0009 [-0.0026, +0.0009] | -0.0003 [-0.0020, +0.0016] |
| bn | +0.0144 [+0.0098, +0.0169] | +0.0068 [+0.0042, +0.0077] | -0.0004 [-0.0013, +0.0003] | -0.0006 [-0.0018, +0.0007] | +0.0002 [-0.0014, +0.0017] |
| ta | +0.0146 [+0.0070, +0.0185] | +0.0063 [+0.0015, +0.0090] | -0.0007 [-0.0017, -0.0002] | -0.0007 [-0.0021, -0.0001] | -0.0001 [-0.0019, +0.0006] |
| te | +0.0165 [+0.0091, +0.0248] | +0.0077 [+0.0047, +0.0113] | -0.0010 [-0.0023, +0.0001] | -0.0009 [-0.0020, +0.0001] | -0.0001 [-0.0016, +0.0013] |
| kn | +0.0157 [+0.0117, +0.0212] | +0.0066 [+0.0030, +0.0117] | -0.0009 [-0.0018, +0.0001] | -0.0013 [-0.0026, +0.0003] | -0.0007 [-0.0019, +0.0007] |
| ml | +0.0185 [+0.0143, +0.0218] | +0.0100 [+0.0074, +0.0117] | -0.0010 [-0.0019, +0.0000] | -0.0015 [-0.0023, -0.0001] | -0.0013 [-0.0024, +0.0004] |
| mr | +0.0180 [+0.0162, +0.0195] | +0.0086 [+0.0054, +0.0103] | -0.0010 [-0.0024, +0.0010] | -0.0006 [-0.0025, +0.0019] | -0.0003 [-0.0033, +0.0032] |
| gu | +0.0225 [+0.0189, +0.0289] | +0.0086 [+0.0071, +0.0110] | -0.0005 [-0.0014, +0.0004] | -0.0009 [-0.0034, +0.0003] | -0.0006 [-0.0022, +0.0004] |
| pa | +0.0181 [+0.0162, +0.0229] | +0.0081 [+0.0074, +0.0096] | -0.0012 [-0.0025, -0.0004] | -0.0012 [-0.0032, +0.0001] | -0.0011 [-0.0030, +0.0005] |
| or | +0.0207 [+0.0158, +0.0314] | +0.0090 [+0.0065, +0.0132] | -0.0014 [-0.0036, -0.0005] | -0.0018 [-0.0046, -0.0006] | -0.0015 [-0.0064, +0.0004] |
| as | +0.0192 [+0.0117, +0.0306] | +0.0079 [+0.0044, +0.0119] | -0.0001 [-0.0006, +0.0004] | -0.0007 [-0.0015, +0.0003] | -0.0002 [-0.0011, +0.0010] |
| math | +0.0239 [+0.0181, +0.0294] | +0.0107 [+0.0083, +0.0133] | +0.0006 [-0.0006, +0.0023] | +0.0008 [-0.0010, +0.0028] | +0.0018 [-0.0004, +0.0041] |
| sci | +0.0106 [+0.0075, +0.0136] | +0.0042 [+0.0026, +0.0056] | -0.0005 [-0.0013, +0.0003] | -0.0002 [-0.0012, +0.0010] | +0.0003 [-0.0010, +0.0017] |
| code | +0.0173 [+0.0145, +0.0206] | +0.0074 [+0.0052, +0.0098] | -0.0000 [-0.0010, +0.0010] | +0.0003 [-0.0013, +0.0018] | +0.0007 [-0.0012, +0.0027] |
| ALL pooled | +0.0172 [+0.0159, +0.0186] | +0.0075 [+0.0068, +0.0082] | -0.0007 [-0.0009, -0.0004] | -0.0007 [-0.0011, -0.0004] | -0.0002 [-0.0007, +0.0002] |
| ALL mean of slices | +0.0172 [+0.0159, +0.0187] | +0.0075 [+0.0068, +0.0083] | -0.0007 [-0.0010, -0.0004] | -0.0007 [-0.0011, -0.0003] | -0.0002 [-0.0008, +0.0002] |

## V1c. Varloop: pooled curve, 1 to 6 passes

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. 6p is outside the training range (1 to 5).

| passes | pooled bpb [CI] | pooled - 3p [CI] | pooled rel. to 3p [CI] | mean-of-slices bpb [CI] | mean-of-slices - 3p [CI] |
|---|---|---|---|---|---|
| 1p | 0.5080 [0.4886, 0.5275] | +0.0172 [+0.0159, +0.0186] | +3.5 [+3.3, +3.8] % | 0.5073 [0.4908, 0.5219] | +0.0172 [+0.0159, +0.0187] |
| 2p | 0.4983 [0.4793, 0.5177] | +0.0075 [+0.0068, +0.0082] | +1.5 [+1.4, +1.7] % | 0.4977 [0.4812, 0.5120] | +0.0075 [+0.0068, +0.0083] |
| 3p | 0.4908 [0.4719, 0.5100] | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] % | 0.4901 [0.4739, 0.5040] | +0.0000 [+0.0000, +0.0000] |
| 4p | 0.4901 [0.4714, 0.5091] | -0.0007 [-0.0009, -0.0004] | -0.1 [-0.2, -0.1] % | 0.4895 [0.4733, 0.5033] | -0.0007 [-0.0010, -0.0004] |
| 5p | 0.4901 [0.4713, 0.5090] | -0.0007 [-0.0011, -0.0004] | -0.1 [-0.2, -0.1] % | 0.4894 [0.4732, 0.5033] | -0.0007 [-0.0011, -0.0003] |
| 6p (outside training range) | 0.4906 [0.4719, 0.5095] | -0.0002 [-0.0007, +0.0002] | -0.0 [-0.1, +0.0] % | 0.4899 [0.4735, 0.5037] | -0.0002 [-0.0008, +0.0002] |

Check (varloop): no override vs `loop.count=3` override: 180/180 per-document lines byte-identical at 17 digits; max |delta NLL| per document = 0 nats.

## V1g. Varloop at 8 passes: failed to build the graph

Setup: same command as the other passes (`nll_hp ... --override-kv inkling2_loop.loop.count=int:8`), llama.cpp aa631e0 Metal. The process aborted after 3.3 s (rc -6 = SIGABRT) while reserving the compute graph, before any document was scored (meta: `v1_pass8_failed.meta.json`).

Cause (from the log): `ggml_new_object: not enough space in the context's memory pool (needed 9445904, available 9445536)` followed by `GGML_ASSERT(obj_new) failed` at `ggml.c:1841`, raised from `llama_model_inkling2_loop::graph::build_layer` during `sched_reserve` / `graph_reserve`. The graph-building context is sized once from the model's tensor count (`graph_max_nodes()` = max(1024, nodes-per-tensor x n_tensors); `max_nodes = 22528` in the log) and does not grow with the pass count. With 8 passes the unrolled graph (6 + 12 x 8 + 6 = 108 layer visits, `108 layers` in the recurrent-state line of the log) needs 368 bytes more object memory than the pool has (the failure is on the 1-token reserve graph, the first one built). So this is a llama.cpp sizing limit for the unrolled loop graph, not a model, weights or memory-exhaustion failure; 6 passes (84 layer visits) built fine. Not worked around here: it would need a change to llama.cpp (e.g. a larger node budget for looped models), which was not made here (the build tree is unmodified at aa631e0).

## V1d. Relative increase in bpb from 3 passes to 1 pass: varloop vs released model

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. Entry = bpb(1p)/bpb(3p) - 1 (percent). Last column = varloop minus released (IQ4_NL), paired over documents, in percentage points.

| slice | varloop [CI] | released IQ4_NL [CI] | varloop - released (pct points) [CI] |
|---|---|---|---|
| en | +1.8 [+1.3, +2.2] | +25.9 [+22.3, +29.6] | -24.1 [-27.7, -20.7] |
| hi | +3.5 [+2.2, +5.1] | +49.3 [+44.5, +52.2] | -45.8 [-48.6, -41.0] |
| bn | +4.0 [+2.7, +4.7] | +51.9 [+38.2, +63.4] | -47.9 [-59.7, -34.6] |
| ta | +3.6 [+1.9, +4.6] | +48.1 [+45.3, +55.8] | -44.4 [-52.3, -41.3] |
| te | +3.8 [+2.4, +5.0] | +56.0 [+49.8, +62.2] | -52.3 [-59.5, -45.2] |
| kn | +2.9 [+2.3, +3.5] | +49.9 [+38.2, +64.9] | -47.0 [-62.0, -35.0] |
| ml | +4.7 [+3.4, +5.6] | +68.2 [+60.9, +74.6] | -63.5 [-69.3, -57.1] |
| mr | +4.0 [+3.6, +5.6] | +62.9 [+57.8, +81.0] | -58.9 [-75.4, -54.2] |
| gu | +4.6 [+3.7, +6.1] | +61.2 [+54.6, +70.6] | -56.6 [-65.0, -50.3] |
| pa | +4.1 [+3.7, +5.2] | +66.7 [+62.5, +75.7] | -62.6 [-70.5, -58.8] |
| or | +4.1 [+3.3, +6.5] | +57.6 [+51.7, +69.4] | -53.5 [-64.9, -47.3] |
| as | +4.2 [+2.7, +6.1] | +66.8 [+64.4, +68.5] | -62.7 [-63.5, -61.3] |
| math | +3.9 [+3.0, +4.8] | +45.5 [+39.2, +52.7] | -41.6 [-48.6, -35.6] |
| sci | +1.7 [+1.2, +2.2] | +30.4 [+26.4, +34.2] | -28.7 [-32.2, -25.1] |
| code | +4.0 [+3.3, +4.7] | +64.8 [+58.6, +71.3] | -60.8 [-67.1, -54.8] |
| ALL pooled | +3.5 [+3.3, +3.8] | +51.6 [+49.3, +53.9] | -48.1 [-50.3, -45.9] |
| ALL mean of slices | +3.5 [+3.3, +3.8] | +51.7 [+49.9, +53.9] | -48.2 [-50.3, -46.4] |

## V1e. Is the 3-to-1 relative increase different from English's, per slice?

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. Entry = (bpb(1p)/bpb(3p) - 1) of the slice minus the same quantity for English, in percentage points, point [95% CI]; 'resolved' = the interval excludes 0. 14 comparisons per model, no multiple-comparison correction.

| slice | varloop: slice - en [CI] | varloop resolved? | released IQ4_NL: slice - en [CI] | released resolved? |
|---|---|---|---|---|
| hi | +1.7 [+0.3, +3.4] | yes | +23.5 [+17.2, +28.3] | yes |
| bn | +2.2 [+0.8, +3.1] | yes | +26.0 [+11.2, +38.6] | yes |
| ta | +1.8 [-0.0, +3.0] | no | +22.2 [+17.3, +30.6] | yes |
| te | +2.0 [+0.5, +3.3] | yes | +30.2 [+22.8, +37.2] | yes |
| kn | +1.1 [+0.4, +1.8] | yes | +24.1 [+11.2, +39.7] | yes |
| ml | +2.9 [+1.6, +3.9] | yes | +42.3 [+34.2, +49.7] | yes |
| mr | +2.2 [+1.5, +4.0] | yes | +37.1 [+30.6, +55.4] | yes |
| gu | +2.8 [+1.8, +4.4] | yes | +35.3 [+27.4, +45.6] | yes |
| pa | +2.2 [+1.7, +3.5] | yes | +40.8 [+35.2, +50.7] | yes |
| or | +2.3 [+1.3, +4.7] | yes | +31.8 [+24.8, +44.0] | yes |
| as | +2.3 [+0.7, +4.3] | yes | +41.0 [+36.5, +44.8] | yes |
| math | +2.1 [+1.1, +3.2] | yes | +19.7 [+12.2, +28.0] | yes |
| sci | -0.1 [-0.8, +0.6] | no | +4.5 [-0.7, +9.7] | no |
| code | +2.2 [+1.4, +3.0] | yes | +39.0 [+31.8, +46.2] | yes |

Reading: English's own increase is +1.8 [+1.3, +2.2] % for varloop and +25.9 [+22.3, +29.6] % for the released model. Slices resolved as different from English (interval excludes 0): varloop 12/14 (hi, bn, te, kn, ml, mr, gu, pa, or, as, math, code); released 13/14 (hi, bn, ta, te, kn, ml, mr, gu, pa, or, as, math, code). Not resolved: varloop ta, sci; released sci. In size, the varloop slices differ from English by about 1 to 3 percentage points on a base of +1.8 [+1.3, +2.2] %, whereas the released model's slices differ by about 20 to 42 points on a base of +25.9 [+22.3, +29.6] %. Slices with few documents (as 4, ta 5, pa 5, mr 6) have intervals that are probably too narrow, because a bootstrap over 4 to 6 documents cannot show the spread of a real new sample.

## V1f. 6 passes vs 3: bpb(6p)/bpb(3p) - 1 (percent), varloop vs released

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. 6 passes is outside the training range for both (varloop 1 to 5; released 3 only).

| slice | varloop [CI] | released IQ4_NL [CI] | varloop - released (pct points) [CI] |
|---|---|---|---|
| en | -0.0 [-0.3, +0.2] | +1.5 [+0.9, +2.0] | -1.6 [-2.2, -0.8] |
| hi | -0.1 [-0.6, +0.4] | +2.5 [+1.7, +3.7] | -2.6 [-3.9, -1.7] |
| bn | +0.1 [-0.3, +0.5] | +3.6 [+2.7, +6.3] | -3.6 [-6.1, -2.7] |
| ta | -0.0 [-0.5, +0.1] | +2.8 [+2.1, +3.1] | -2.8 [-3.1, -2.4] |
| te | -0.0 [-0.4, +0.3] | +3.2 [+2.4, +4.0] | -3.2 [-4.1, -2.5] |
| kn | -0.1 [-0.3, +0.1] | +2.5 [+1.7, +3.1] | -2.6 [-3.3, -1.7] |
| ml | -0.3 [-0.6, +0.1] | +3.0 [+2.3, +4.1] | -3.4 [-4.2, -2.7] |
| mr | -0.1 [-0.8, +0.8] | +3.1 [+2.5, +5.2] | -3.2 [-5.7, -2.6] |
| gu | -0.1 [-0.4, +0.1] | +4.0 [+3.3, +4.5] | -4.1 [-4.7, -3.4] |
| pa | -0.2 [-0.7, +0.1] | +4.3 [+3.5, +5.0] | -4.6 [-5.0, -3.9] |
| or | -0.3 [-1.3, +0.1] | +3.2 [+2.5, +5.5] | -3.5 [-6.1, -2.6] |
| as | -0.0 [-0.3, +0.2] | +2.9 [+1.7, +4.4] | -2.9 [-4.2, -2.0] |
| math | +0.3 [-0.1, +0.7] | +5.8 [+3.8, +8.5] | -5.5 [-7.9, -3.7] |
| sci | +0.0 [-0.2, +0.3] | +1.8 [+1.4, +2.2] | -1.8 [-2.2, -1.4] |
| code | +0.2 [-0.3, +0.6] | +1.4 [+0.8, +2.1] | -1.2 [-2.0, -0.5] |
| ALL pooled | -0.0 [-0.1, +0.0] | +3.0 [+2.7, +3.3] | -3.0 [-3.3, -2.8] |
| ALL mean of slices | -0.0 [-0.2, +0.0] | +3.0 [+2.8, +3.4] | -3.0 [-3.4, -2.8] |

## N1a. NVFP4 vs IQ4_NL (released model), 1 pass: bpb per slice

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. IQ4_NL numbers come from the A1 per-document files (same documents and tool settings; 6-digit per-document output, i.e. rounding of order 1e-6 relative); NVFP4 numbers are 17-digit. Delta = NVFP4 - IQ4_NL, paired.

| slice | IQ4_NL [CI] | NVFP4 [CI] | NVFP4 - IQ4_NL [CI] |
|---|---|---|---|
| en | 1.0380 [0.9642, 1.1182] | 1.0372 [0.9636, 1.1177] | -0.0008 [-0.0018, +0.0002] |
| hi | 0.5321 [0.4832, 0.6013] | 0.5317 [0.4830, 0.6014] | -0.0004 [-0.0022, +0.0005] |
| bn | 0.5519 [0.5231, 0.5960] | 0.5518 [0.5230, 0.5963] | -0.0001 [-0.0023, +0.0013] |
| ta | 0.6048 [0.5427, 0.6332] | 0.6041 [0.5419, 0.6321] | -0.0007 [-0.0025, +0.0008] |
| te | 0.6843 [0.6133, 0.7659] | 0.6819 [0.6114, 0.7616] | -0.0023 [-0.0040, -0.0008] |
| kn | 0.8117 [0.7286, 0.8977] | 0.8104 [0.7266, 0.8968] | -0.0013 [-0.0027, -0.0002] |
| ml | 0.6787 [0.6546, 0.7154] | 0.6777 [0.6535, 0.7147] | -0.0011 [-0.0020, +0.0004] |
| mr | 0.7489 [0.6325, 0.7969] | 0.7490 [0.6333, 0.7954] | +0.0001 [-0.0015, +0.0049] |
| gu | 0.8038 [0.7480, 0.8782] | 0.8039 [0.7470, 0.8785] | +0.0001 [-0.0021, +0.0013] |
| pa | 0.7660 [0.7192, 0.8168] | 0.7662 [0.7188, 0.8174] | +0.0002 [-0.0007, +0.0010] |
| or | 0.8101 [0.7509, 0.8452] | 0.8099 [0.7525, 0.8438] | -0.0001 [-0.0025, +0.0023] |
| as | 0.7848 [0.7389, 0.8600] | 0.7861 [0.7403, 0.8614] | +0.0013 [+0.0009, +0.0017] |
| math | 0.8766 [0.8228, 0.9410] | 0.8764 [0.8234, 0.9410] | -0.0001 [-0.0011, +0.0009] |
| sci | 0.8046 [0.7721, 0.8372] | 0.8041 [0.7719, 0.8364] | -0.0004 [-0.0011, +0.0003] |
| code | 0.7214 [0.6576, 0.7904] | 0.7210 [0.6573, 0.7900] | -0.0003 [-0.0017, +0.0010] |
| ALL pooled | 0.7486 [0.7247, 0.7708] | 0.7482 [0.7243, 0.7702] | -0.0004 [-0.0008, -0.0000] |
| ALL mean of slices | 0.7478 [0.7305, 0.7630] | 0.7474 [0.7302, 0.7626] | -0.0004 [-0.0008, +0.0000] |

Largest per-slice |difference|: te -0.0023 bpb; pooled -0.0004 [-0.0008, -0.0000]. Slices whose interval excludes 0: te (-0.0023), kn (-0.0013), as (+0.0013) (4 to 9 documents per Indic slice, so these intervals are rough).

## N1b. NVFP4 vs IQ4_NL (released model), 3 passes: bpb per slice

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. IQ4_NL numbers come from the A1 per-document files (same documents and tool settings; 6-digit per-document output, i.e. rounding of order 1e-6 relative); NVFP4 numbers are 17-digit. Delta = NVFP4 - IQ4_NL, paired.

| slice | IQ4_NL [CI] | NVFP4 [CI] | NVFP4 - IQ4_NL [CI] |
|---|---|---|---|
| en | 0.8247 [0.7567, 0.9040] | 0.8233 [0.7551, 0.9029] | -0.0013 [-0.0022, -0.0005] |
| hi | 0.3563 [0.3205, 0.4144] | 0.3563 [0.3207, 0.4147] | +0.0000 [-0.0006, +0.0005] |
| bn | 0.3633 [0.3247, 0.4305] | 0.3624 [0.3244, 0.4286] | -0.0009 [-0.0023, -0.0002] |
| ta | 0.4084 [0.3469, 0.4342] | 0.4077 [0.3460, 0.4336] | -0.0008 [-0.0012, -0.0004] |
| te | 0.4386 [0.3788, 0.5058] | 0.4378 [0.3780, 0.5060] | -0.0008 [-0.0021, +0.0009] |
| kn | 0.5414 [0.4417, 0.6476] | 0.5406 [0.4411, 0.6470] | -0.0007 [-0.0018, +0.0006] |
| ml | 0.4035 [0.3810, 0.4403] | 0.4032 [0.3810, 0.4391] | -0.0003 [-0.0017, +0.0008] |
| mr | 0.4596 [0.3501, 0.5048] | 0.4594 [0.3489, 0.5042] | -0.0003 [-0.0013, +0.0011] |
| gu | 0.4988 [0.4399, 0.5665] | 0.4983 [0.4390, 0.5651] | -0.0005 [-0.0023, +0.0006] |
| pa | 0.4596 [0.4330, 0.4822] | 0.4583 [0.4322, 0.4814] | -0.0013 [-0.0021, -0.0002] |
| or | 0.5139 [0.4440, 0.5554] | 0.5136 [0.4428, 0.5552] | -0.0003 [-0.0022, +0.0003] |
| as | 0.4705 [0.4445, 0.5103] | 0.4694 [0.4439, 0.5082] | -0.0011 [-0.0023, -0.0001] |
| math | 0.6023 [0.5458, 0.6683] | 0.6017 [0.5458, 0.6668] | -0.0007 [-0.0017, +0.0002] |
| sci | 0.6172 [0.5867, 0.6495] | 0.6168 [0.5860, 0.6492] | -0.0004 [-0.0012, +0.0004] |
| code | 0.4377 [0.3935, 0.4865] | 0.4375 [0.3940, 0.4850] | -0.0002 [-0.0017, +0.0012] |
| ALL pooled | 0.4937 [0.4744, 0.5125] | 0.4930 [0.4740, 0.5117] | -0.0006 [-0.0009, -0.0004] |
| ALL mean of slices | 0.4930 [0.4765, 0.5073] | 0.4924 [0.4758, 0.5067] | -0.0006 [-0.0009, -0.0004] |

Largest per-slice |difference|: en -0.0013 bpb; pooled -0.0006 [-0.0009, -0.0004]. Slices whose interval excludes 0: en (-0.0013), bn (-0.0009), ta (-0.0008), pa (-0.0013), as (-0.0011) (4 to 9 documents per Indic slice, so these intervals are rough).

## N1c. NVFP4 vs IQ4_NL (released model), 6 passes: bpb per slice

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. IQ4_NL numbers come from the A1 per-document files (same documents and tool settings; 6-digit per-document output, i.e. rounding of order 1e-6 relative); NVFP4 numbers are 17-digit. Delta = NVFP4 - IQ4_NL, paired. 6 passes is outside the released model's trained count (3).

| slice | IQ4_NL [CI] | NVFP4 [CI] | NVFP4 - IQ4_NL [CI] |
|---|---|---|---|
| en | 0.8372 [0.7662, 0.9176] | 0.8359 [0.7650, 0.9163] | -0.0013 [-0.0025, +0.0003] |
| hi | 0.3651 [0.3270, 0.4271] | 0.3645 [0.3264, 0.4267] | -0.0006 [-0.0011, +0.0001] |
| bn | 0.3764 [0.3363, 0.4429] | 0.3761 [0.3357, 0.4427] | -0.0003 [-0.0015, +0.0013] |
| ta | 0.4198 [0.3542, 0.4474] | 0.4189 [0.3542, 0.4458] | -0.0010 [-0.0018, +0.0004] |
| te | 0.4526 [0.3900, 0.5236] | 0.4528 [0.3903, 0.5239] | +0.0002 [-0.0006, +0.0009] |
| kn | 0.5547 [0.4522, 0.6658] | 0.5540 [0.4513, 0.6644] | -0.0008 [-0.0014, -0.0002] |
| ml | 0.4158 [0.3934, 0.4538] | 0.4161 [0.3945, 0.4525] | +0.0003 [-0.0010, +0.0014] |
| mr | 0.4740 [0.3680, 0.5176] | 0.4724 [0.3660, 0.5162] | -0.0016 [-0.0033, -0.0005] |
| gu | 0.5185 [0.4592, 0.5863] | 0.5165 [0.4554, 0.5820] | -0.0020 [-0.0059, +0.0003] |
| pa | 0.4794 [0.4528, 0.5048] | 0.4766 [0.4503, 0.5025] | -0.0028 [-0.0041, -0.0009] |
| or | 0.5302 [0.4604, 0.5752] | 0.5300 [0.4617, 0.5724] | -0.0002 [-0.0040, +0.0014] |
| as | 0.4839 [0.4528, 0.5255] | 0.4843 [0.4544, 0.5250] | +0.0004 [-0.0009, +0.0016] |
| math | 0.6373 [0.5785, 0.7098] | 0.6384 [0.5798, 0.7104] | +0.0011 [-0.0009, +0.0032] |
| sci | 0.6283 [0.5978, 0.6606] | 0.6276 [0.5974, 0.6595] | -0.0007 [-0.0017, +0.0003] |
| code | 0.4437 [0.3989, 0.4936] | 0.4435 [0.3993, 0.4924] | -0.0002 [-0.0020, +0.0015] |
| ALL pooled | 0.5085 [0.4890, 0.5277] | 0.5078 [0.4884, 0.5269] | -0.0006 [-0.0010, -0.0002] |
| ALL mean of slices | 0.5078 [0.4909, 0.5230] | 0.5072 [0.4902, 0.5222] | -0.0006 [-0.0011, -0.0003] |

Largest per-slice |difference|: pa -0.0028 bpb; pooled -0.0006 [-0.0010, -0.0002]. Slices whose interval excludes 0: kn (-0.0008), mr (-0.0016), pa (-0.0028) (4 to 9 documents per Indic slice, so these intervals are rough).

## N1d. Released model, relative increase in bpb from 3 passes to 1 pass: IQ4_NL vs NVFP4

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval. IQ4_NL numbers come from the A1 per-document files (same documents and tool settings; 6-digit per-document output, i.e. rounding of order 1e-6 relative); NVFP4 numbers are 17-digit. Delta = NVFP4 - IQ4_NL, paired. Entry = bpb(1p)/bpb(3p) - 1 (percent); last column in percentage points.

| slice | IQ4_NL [CI] | NVFP4 [CI] | NVFP4 - IQ4_NL (pct points) [CI] |
|---|---|---|---|
| en | +25.9 [+22.3, +29.6] | +26.0 [+22.4, +29.7] | +0.1 [-0.0, +0.3] |
| hi | +49.3 [+44.5, +52.2] | +49.2 [+44.2, +52.2] | -0.1 [-0.4, +0.1] |
| bn | +51.9 [+38.2, +63.4] | +52.3 [+38.5, +63.4] | +0.3 [-0.4, +1.1] |
| ta | +48.1 [+45.3, +55.8] | +48.2 [+45.4, +56.2] | +0.1 [-0.3, +0.5] |
| te | +56.0 [+49.8, +62.2] | +55.8 [+49.3, +62.1] | -0.2 [-0.8, +0.3] |
| kn | +49.9 [+38.2, +64.9] | +49.9 [+38.0, +65.1] | -0.0 [-0.7, +0.5] |
| ml | +68.2 [+60.9, +74.6] | +68.1 [+60.9, +74.6] | -0.2 [-0.6, +0.6] |
| mr | +62.9 [+57.8, +81.0] | +63.0 [+57.7, +81.2] | +0.1 [-0.2, +1.1] |
| gu | +61.2 [+54.6, +70.6] | +61.3 [+54.9, +70.8] | +0.2 [-0.3, +0.8] |
| pa | +66.7 [+62.5, +75.7] | +67.2 [+63.0, +76.1] | +0.5 [+0.1, +0.7] |
| or | +57.6 [+51.7, +69.4] | +57.7 [+51.8, +70.0] | +0.1 [-0.2, +0.8] |
| as | +66.8 [+64.4, +68.5] | +67.5 [+65.0, +69.5] | +0.7 [+0.2, +1.1] |
| math | +45.5 [+39.2, +52.7] | +45.7 [+39.4, +52.8] | +0.1 [-0.1, +0.4] |
| sci | +30.4 [+26.4, +34.2] | +30.4 [+26.3, +34.2] | +0.0 [-0.1, +0.2] |
| code | +64.8 [+58.6, +71.3] | +64.8 [+59.0, +71.0] | +0.0 [-0.7, +0.7] |
| ALL pooled | +51.6 [+49.3, +53.9] | +51.8 [+49.5, +54.0] | +0.1 [+0.0, +0.2] |
| ALL mean of slices | +51.7 [+49.9, +53.9] | +51.8 [+50.0, +54.0] | +0.1 [+0.0, +0.2] |
