Sourav Dhar · GitHub @sourav-dhar · Team 12 rotation, for Team 5

# Part A files: Inkling 2 Mini, loss and speed per loop pass count

Proxy results on a public model, not a production claim. The summary is in `../README.md`; this file has the tables (last section), the code, the numbers and the commands. The DSpark draft work (A3, D1) is in a separate pull request: `teams/12-quantization/serving/speculative/inkling_dspark/`.

## Inputs, pinned

| input | where it comes from | sha256 |
|---|---|---|
| `Inkling-2-Mini-IQ4_NL.gguf`, 17,627,940,768 B | `ggml-org/Inkling-2-Mini-GGUF` @ `0bdc580634ceac4c4d921f452777bf44228de9af` | `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4` |
| `Inkling-2-Mini-NVFP4.gguf`, 17,627,963,488 B | same repo and revision | `d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37` |
| `TML-d24-varloop-research-IQ4_NL.gguf`, 17,627,940,800 B | `ggml-org/TML-d24-varloop-research-GGUF` @ `7af7f5e17b57395455bd8a37d8cfefa98824ca6e` | `e9f70a167e54794bebce2d456b2118730b74fa7c35e23cb1abd4378f66b17bb2` |
| `teams/05-architecture/heldout_v1/data/heldout_v1.jsonl` | this repository (1,059 documents) | `21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb` |
| `teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl` | this repository | `95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6` |
| `a1_subset.tsv` (written by `prep_data.py`, 180 documents) | derived, not committed (held-out text) | `05cff6902a1874862deef26e28db1cc01be03f05f52c5076c7a139eb585b7e61` |
| `a2_prompt.txt` (written by `make_a2_prompt.py`) | derived, not committed (held-out text) | `7586c92badaa624a96a8d7e05044a3288e53165e1552d6af550b20657806fa19` |
| llama.cpp | https://github.com/ggml-org/llama.cpp at commit `aa631e031e8043809cc9e79ad0a1488dcd80c4db`, clean tree, Metal build | |

The model files are the first three rows of `results/files.json`. The base models, `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/TML-d24-varloop-research`, are Apache-2.0; the two ggml-org GGUF pages declare no licence of their own (only `base_model`), so the base model's licence is the one cited. The held-out text is ODC-By 1.0 (C4, FineWeb-2, OpenWebMath, peS2o) and MIT (The Vault), per `heldout_manifest.json`.

## Environment of the runs

Apple M6 Mac, 32 GB, macOS 27.2, AC power, `caffeinate -i -s` around the long runs, Apple clang 21, cmake 4.4.5, `GGML_METAL=ON`, Release build (`results/environment.json`). Python 3.8 or later with numpy for the scripts; `huggingface_hub` for `download.py`; `gguf` from the llama.cpp checkout for `dump_gguf_meta.py`.

## Reproduce, from the repository root

```
LLAMA=<llama.cpp checkout at aa631e0>  MODELS=<model dir>  WORK=<scratch dir outside the repository>
A=teams/05-architecture/lab5/looped/inkling2_mini
mkdir -p $WORK/bin $WORK/results $WORK/logs

# build llama.cpp, then the two tools
git -C $LLAMA checkout aa631e031e8043809cc9e79ad0a1488dcd80c4db
cmake -S $LLAMA -B $LLAMA/build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release && cmake --build $LLAMA/build -j 10 --target llama
for t in nll bench; do clang++ -O2 -std=c++17 $A/tools/$t.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
  -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o $WORK/bin/$t; done

# models and data
python $A/download.py --out $MODELS
python $A/prep_data.py --bytes-per-slice 36000 --out $WORK/a1_subset.tsv --manifest $WORK/a1_subset_manifest.json
python $A/make_a2_prompt.py --out $WORK/a2_prompt.txt

# A1: loss per pass count, released model (about 57 min of Metal; 'base' = the file's own setting; 1 pass sets loop.varying)
python $A/run_a1.py --nll $WORK/bin/nll --model $MODELS/Inkling-2-Mini-IQ4_NL.gguf --data $WORK/a1_subset.tsv \
  --arch inkling2_loop --passes 3,base,1,2,4,5,6 --outdir $WORK/results --logdir $WORK/logs
# A2: speed and memory per pass count (about 4 min)
python $A/run_a2.py --bench $WORK/bin/bench --model $MODELS/Inkling-2-Mini-IQ4_NL.gguf --text $WORK/a2_prompt.txt \
  --arch inkling2_loop --passes 3,1,2,4,5,6 --out $WORK/results/a2_speed_memory.json --logdir $WORK/logs
# V1: variable-loop research model, 1 to 6 passes (17 digits); N1: NVFP4 file at 1, 3, 6 passes
python $A/run_followup_nll.py --nll $WORK/bin/nll --model $MODELS/TML-d24-varloop-research-IQ4_NL.gguf --prefix v1 \
  --passes base,3,1,2,4,5,6 --data $WORK/a1_subset.tsv --outdir $WORK/results --logdir $WORK/logs
python $A/run_followup_nll.py --nll $WORK/bin/nll --model $MODELS/Inkling-2-Mini-NVFP4.gguf --prefix n1 --force-varying \
  --passes 3,1,6 --data $WORK/a1_subset.tsv --outdir $WORK/results --logdir $WORK/logs

# tables and intervals (CPU, seconds); they read the per-document files in --results
cp -R $A/results/. $WORK/results/      # the committed per-document files; skip this line to use your own runs from above
python $A/make_report.py --results $WORK/results
python $A/make_followup_report.py --results $WORK/results
python $A/a1_extra_stats.py --results $WORK/results --data $WORK/a1_subset.tsv
```

The tables in `results/` were made by exactly these scripts from the committed per-document files, so the last three commands reproduce `summary_tables.md`, `summary_followups.md`, `followups_numbers.json` and `a1_extra_stats.*` without a GPU (check with `diff`).

## What is in `results/` (numbers only)

| file | content |
|---|---|
| `a1_perdoc_passes{1..6,base}.jsonl` | per document: slice, id, bytes, tokens, scored tokens and bytes, NLL in nats (6 significant digits); the last line is the run summary. `base` is no override |
| `a1_loss_per_pass.json` | per slice and pass count totals, the commands used, wall time |
| `a1_sanity_hp_{3,base}.jsonl` | the first 40 documents at 17 digits, with and without the 3-pass override: 40/40 lines identical |
| `a1_subset_manifest.json` | the 180 document ids, bytes per slice, and the sha256 of the TSV and of the two held-out files |
| `a2_speed_memory.json` | per pass count: 3 repetitions of pp512 and tg128, buffer sizes from the llama.cpp log, `/usr/bin/time -l` memory |
| `v1_perdoc_passes*.jsonl` (+ `.meta.json`) | variable-loop research model, 1 to 6 passes and no override, 17 digits; `v1_pass8_failed.meta.json` is the 8-pass attempt that aborted while building the graph (a llama.cpp node-budget limit, see `summary_followups.md`) |
| `n1_perdoc_passes{1,3,6}.jsonl` (+ `.meta.json`) | NVFP4 file at 1, 3, 6 passes, 17 digits |
| `summary_tables.md` / `.json` | A1 and A2 tables (point estimate with 95% intervals) |
| `summary_followups.md`, `followups_numbers.json` | V1 and N1 tables |
| `a1_extra_stats.md` / `.json` | per-slice intervals, the Indic and code comparison in three units, the A2 straight-line fit |
| `meta_loop_*.json` | the loop keys of the three GGUF files (`loop.count`, `loop.varying`, loop core, gate rank) from `dump_gguf_meta.py` |
| `environment.json`, `files.json` | machine, build, pinned files |

Paths in the committed JSON were replaced by `<model dir>`, `<work dir>` and `<llama.cpp checkout>`. The `cmd` fields of the V1 and N1 meta files say `bin/nll_hp`: that was the same program with `out.precision(17)` compiled in. It is now the `--precision` option of `tools/nll.cpp` (default 6, which is what the A1 files hold; `run_followup_nll.py` passes 17).

## The tools

`tools/nll.cpp` scores every document in windows of 2,048 tokens, each from an empty cache with all logits (llama-perplexity gives only chunked perplexity and cannot be told the loop count without an override). A window's first token has no prediction and is not scored; Inkling 2 adds no BOS and documents are not concatenated, so the numbers are not comparable with llama-perplexity (which scores the second half of each chunk) or with the Team 5 harness. bpb = total NLL in nats / (UTF-8 bytes of the scored tokens x ln 2), exact: the bytes come from `llama_token_to_piece`, and the round trip is checked byte for byte (180 of 180 documents, `roundtrip_bad_docs: 0`). Each batch is padded at the end to a multiple of 128 tokens to keep the number of Metal kernel shapes small; causal attention, the causal short convolution and per-token routing make earlier positions independent of later ones.

Changes made to the tool after the shipped numbers were produced (none changes a scored value): the padded batch is clamped to the context, the round trip is compared byte for byte instead of by length, the unused thread vector is gone, and `--precision` replaces the second 17-digit copy. Checked on a CPU build of the same llama.cpp commit with a tiny random `inkling2_loop` model (real tokenizer, the real 24-layer layout, loop core [6, 18), 3 passes): the new tool at `--precision 17` writes per-document lines byte-identical to the 17-digit binary that made the V1 and N1 files, for 40 documents, and the same at `-c 1000`. That is a CPU check on a tiny model, not a rerun of the Metal runs, and the check script is not in this pull request.

`tools/bench.cpp` times a 512-token prompt in one batch and then 128 greedy tokens at batch 1, after one warm-up, three repetitions (llama-bench has no `--override-kv`).

## Claims that rest on a source reading, not on a saved run

`loop.varying=true` only lifts the minimum-pass check (it is read at `src/models/inkling2-loop.cpp:14` and used at line 19; `grep -rn varying src include common tools` shows no other use), and `loop.count=1` without it fails at load. No log of that failing load was kept. A check on CPU on a tiny random model with the real graph code found every prelude and core output of passes 1..k bit-identical between a k-pass and an N-pass run, so "k passes" is an early exit after pass k; that script is not in this pull request.

## Detailed tables and readings

Moved here from `../README.md`, which keeps the summary. Every table has its setup line above it. All numbers are one run per cell on one Mac.

### What the file is, and why most pass counts are out of distribution

The GGUF says `loop.count = 3` and `loop.varying = false` (`results/meta_loop_released_iq4nl.json`). So 3 passes is the only count the released model is declared for: 1 and 2 passes are an untrained early exit, and 4, 5 and 6 run past the trained count. In every table below, **every pass count other than 3 on the released model is out of distribution (OOD)**. The release post describes a separate research variant, `TML-d24-varloop-research`, trained with one to five passes (mostly 3, with less exposure to 1, 2, 4 and 5); it is the model that belongs to the question "what do passes buy", and it is in the next section.

The file is also a re-quantisation: the original checkpoint stores the experts of layers 0 to 19 in NVFP4, and the IQ4_NL file requantises those experts (importance matrix from the BF16 model at 3 passes on chat-template calibration text). An NVFP4 file of the same size exists, so I ran it too (below).

### A1: held-out loss per pass count, released model (OOD except 3)

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), `tools/nll.cpp`, ctx 2048, ubatch 512, released `Inkling-2-Mini-IQ4_NL.gguf`, 180 held-out documents (15 slices, 532,013 scored bytes, 107,722 scored tokens), one run per pass count. Measured. bpb = total NLL in nats / (scored UTF-8 bytes x ln 2). Printed value = point estimate on the full subset, bracket = 95% percentile interval of a slice-stratified document bootstrap (2,000 resamples, seed 0).

| passes | pooled NLL, nats per token | pooled bpb [95% CI] | pooled bpb minus 3-pass pooled bpb [95% CI, paired] | mean-of-slices bpb [95% CI] |
|---|---|---|---|---|
| 1 (OOD) | 2.5628 | 0.7486 [0.7247, 0.7708] | +0.2549 [+0.2465, +0.2630] | 0.7478 [0.7305, 0.7630] |
| 2 (OOD) | 2.4101 | 0.7040 [0.6794, 0.7258] | +0.2103 [+0.2004, +0.2198] | 0.7034 [0.6843, 0.7188] |
| 3 | 1.6900 | 0.4937 [0.4744, 0.5125] | +0.0000 [+0.0000, +0.0000] | 0.4930 [0.4765, 0.5073] |
| 4 (OOD) | 2.0260 | 0.5918 [0.5706, 0.6122] | +0.0981 [+0.0938, +0.1025] | 0.5910 [0.5743, 0.6054] |
| 5 (OOD) | 1.9348 | 0.5652 [0.5436, 0.5856] | +0.0715 [+0.0668, +0.0761] | 0.5645 [0.5456, 0.5791] |
| 6 (OOD) | 1.7406 | 0.5085 [0.4890, 0.5277] | +0.0148 [+0.0134, +0.0162] | 0.5078 [0.4909, 0.5230] |

Reading: loss is lowest at the declared 3 passes and not monotone around it (1 > 2 > 3 < 6 < 5 < 4). That shape is what a model run off its trained count looks like; it is not a measurement of what loops buy. Per slice, 3 passes is the lowest of the six in every slice and in 100% of resamples; per document it is the lowest for 162 of 180 documents (the other 18 are best at 6 passes: 12 of 40 code, 4 of 23 English, 1 Kannada, 1 science). Slices with 4 to 6 documents have intervals that are too narrow (4 documents give 35 distinct resamples), so the per-slice intervals are indicative only.

Per slice, released model. Setup: as above; document bootstrap stratified by slice, 10,000 resamples, seed 12345; point estimate [95% interval]; `a1_extra_stats.py`.

| slice | docs | 3 passes bpb | 1 pass over 3 passes (OOD), percent | 6 passes (OOD) minus 3 passes, bpb | 3 passes lowest of six (resamples) | documents best at 3 passes |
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

The full per-slice table for all six pass counts, with nats per token, is `results/summary_tables.md`.

### V1: the variable-loop research model, where 1 to 5 passes are in distribution

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), `TML-d24-varloop-research-IQ4_NL.gguf` (the file sets `loop.varying=true`), `tools/nll.cpp` at 17 digits, ctx 2048, ubatch 512, the same 180 documents, one run per pass count. Measured. Intervals: paired, slice-stratified document bootstrap, 2,000 resamples, seed 0; point estimate [95% interval]. 1 to 5 passes are in its training range, 6 is outside.

| passes | pooled bpb [95% CI] | pooled minus 3 passes [95% CI] | pooled relative to 3 passes [95% CI] |
|---|---|---|---|
| 1p | 0.5080 [0.4886, 0.5275] | +0.0172 [+0.0159, +0.0186] | +3.5 [+3.3, +3.8] % |
| 2p | 0.4983 [0.4793, 0.5177] | +0.0075 [+0.0068, +0.0082] | +1.5 [+1.4, +1.7] % |
| 3p | 0.4908 [0.4719, 0.5100] | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] % |
| 4p | 0.4901 [0.4714, 0.5091] | -0.0007 [-0.0009, -0.0004] | -0.1 [-0.2, -0.1] % |
| 5p | 0.4901 [0.4713, 0.5090] | -0.0007 [-0.0011, -0.0004] | -0.1 [-0.2, -0.1] % |
| 6p (outside training range) | 0.4906 [0.4719, 0.5095] | -0.0002 [-0.0007, +0.0002] | -0.0 [-0.1, +0.0] % |

For the variable-loop model, going from 3 passes to 1 costs 3.5% [3.3, 3.8] of loss and 4 and 5 passes are 0.1% better than 3 (all small, and 6 passes, outside its training range, is within noise of 3). For the released model the same 3-to-1 step costs 51.6% [49.3, 53.9]. **So most of the released model's 1-pass penalty comes from running it off its trained count. Neither model measures what the loop is worth against a model trained without it** (they are two checkpoints, and neither is compared with a model trained without the loop). Relative increase in bpb from 3 passes to 1, per slice:

Setup: as the V1 table and the A1 table; entry = bpb(1 pass) / bpb(3 passes) - 1, in percent, point estimate [95% interval], paired over documents.

| slice | variable-loop model | released IQ4_NL (OOD at 1 pass) | variable-loop minus released, percentage points |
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

At 6 passes (outside the training range of both) the variable-loop model is at -0.0% [-0.1, +0.0] against 3 passes and the released model at +3.0% [+2.7, +3.3] (`results/summary_followups.md`, V1f). I also tried 8 passes on the variable-loop model: llama.cpp aborts while building the graph (the graph-building context is sized once from the tensor count and is 368 bytes too small for 108 layer visits), so 8 passes is not measured; 6 passes (84 visits) builds.

### Indic and code

Relative increase from 3 passes to 1, released model: English +25.9% [+22.3, +29.6]; every Indic slice +48 to +68%; code +65%. The interval on each Indic slice's difference from English excludes zero (13 of 14 non-English slices are resolved; science is not: +4.5 points [-0.7, +9.7]). A ratio grows when the 3-pass loss is low, so in absolute terms the picture depends on the unit:

Setup: as above; document bootstrap stratified by slice, 10,000 resamples, seed 12345 (Indic = the 11 Indic slices pooled, 82 documents); entry = loss(1 pass) minus loss(3 passes) for the group minus the same for English, in the unit named; point estimate [95% interval]; `a1_extra_stats.py` (bits per character uses the scored part's characters).

| model | group minus English | relative, percentage points | nats per token | bits per byte | bits per character |
|---|---|---|---|---|---|
| released model | Indic (11 slices) | +32.4 [+27.8, +37.0] | +0.392 [+0.333, +0.453] | +0.0472 [+0.0249, +0.0714] | +0.4752 [+0.4428, +0.5081] |
| released model | code | +39.0 [+31.3, +46.3] | -0.050 [-0.113, +0.018] | +0.0704 [+0.0363, +0.1072] | +0.0698 [+0.0357, +0.1067] |
| released model | hi | +23.5 [+17.2, +28.2] | +0.323 [+0.245, +0.405] | -0.0376 [-0.0620, -0.0100] | +0.2363 [+0.1944, +0.2810] |
| released model | English itself | +25.9 [+22.3, +29.6] % | +0.623 [+0.572, +0.671] | +0.2133 [+0.1908, +0.2336] | +0.2139 [+0.1914, +0.2340] |
| variable-loop model | Indic (11 slices) | +2.1 [+1.6, +2.8] | +0.024 [+0.010, +0.039] | +0.0023 [-0.0024, +0.0073] | +0.0308 [+0.0248, +0.0375] |
| variable-loop model | code | +2.2 [+1.4, +3.0] | -0.009 [-0.023, +0.006] | +0.0022 [-0.0032, +0.0078] | +0.0022 [-0.0032, +0.0078] |
| variable-loop model | hi | +1.7 [+0.3, +3.4] | +0.025 [-0.004, +0.060] | -0.0023 [-0.0090, +0.0057] | +0.0175 [+0.0040, +0.0349] |
| variable-loop model | English itself | +1.8 [+1.3, +2.3] % | +0.044 [+0.031, +0.056] | +0.0151 [+0.0103, +0.0195] | +0.0151 [+0.0103, +0.0196] |

Wording: *"Dropping from 3 passes to 1 raises loss by a larger fraction on every Indic slice (48 to 68%) and on code (65%) than on English (26%), and the intervals on the differences exclude zero. In absolute terms Indic rises more in every unit; code rises more per byte but not per token, and Hindi rises less per byte. The released model declares 3 passes, so 1 pass is out of distribution. In the variable-loop model, which was trained for 1 to 5 passes, the same step costs 1.8% on English and about 3 to 5% on Indic and code (for the slices that differ from English, about 1 to 3 points above it instead of 20 to 42), so most of the released model's gap comes from running it off its trained count. A small excess over English remains on the variable-loop model (Indic +2.1 points [+1.6, +2.8], code +2.2 [+1.4, +3.0], relative; 12 of 14 slices resolved), which is not resolved per byte."*

### N1: NVFP4 against IQ4_NL (released model)

Setup: as the V1 table, released model (`Inkling-2-Mini-NVFP4.gguf` and the IQ4_NL A1 files, 17 and 6 digits respectively, so the IQ4_NL side carries rounding of order 1e-6 relative), 180 documents, one run per cell, paired slice-stratified bootstrap (2,000 resamples, seed 0). Every pass count but 3 is OOD for both files. Per-slice tables: `results/summary_followups.md`, N1a to N1d.

| passes | IQ4_NL pooled bpb | NVFP4 pooled bpb | NVFP4 minus IQ4_NL, pooled [95% CI] |
|---|---|---|---|
| 1 (OOD) | 0.7486 | 0.7482 | -0.0004 [-0.0008, -0.0000] |
| 3 | 0.4937 | 0.4930 | -0.0006 [-0.0009, -0.0004] |
| 6 (OOD) | 0.5085 | 0.5078 | -0.0006 [-0.0010, -0.0002] |
| 1 over 3, relative (OOD) | +51.6 [+49.3, +53.9] % | +51.8 [+49.5, +54.0] % | +0.1 [+0.0, +0.2] points |

Re-quantising the experts to IQ4_NL does not change the picture: the largest per-slice difference is 0.0028 bpb (Punjabi, 6 passes), pooled differences are 0.0004 to 0.0006 bpb in favour of NVFP4 (intervals exclude zero but are tiny), and the 1-pass relative increase is +51.8% for NVFP4 against +51.6% for IQ4_NL (difference +0.1 points [+0.0, +0.2]). The ggml-org page reports its own KL divergence from BF16 on wikitext (NVFP4 0.0029, IQ4_NL 0.0095); I did not measure that, and I did not compare either file with BF16.

### A2: speed and memory per pass count (OOD except 3)

Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal, -ngl 99, flash attention auto, f16 KV, 8 threads), tools/bench.cpp, one model load per pass count, n_ctx 648 (pp 512 + tg 128 + 8), one warm-up then 3 timed reps, prompt = first 512 tokens of 6 held-out C4 documents, released Inkling-2-Mini-IQ4_NL.gguf. These tools use llama_context_default_params, so the sliding-window layers hold a full-size cache (swa_full true); the KV column is at 768 cells only. Max RSS is dominated by the memory-mapped weights and the peak footprint excludes mapped file pages, so neither says how much GPU memory a pass count needs. Measured; OOD except 3 passes.

| passes (OOD except 3) | layer visits | pp512 tok/s (reps) | tg128 tok/s (reps) | weights MiB (Metal+CPU) | KV MiB @ n_ctx=648 (768 cells) | recurrent MiB | compute MiB (Metal+CPU) | max RSS GiB | peak footprint GiB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 663.2 (670, 684, 635) | 41.93 (43.4, 41.2, 41.1) | 16800 | 72 | 1.8 | 788+15 | 16.66 | 0.29 |
| 2 | 36 | 432.1 (433, 432, 431) | 29.65 (29.6, 29.7, 29.7) | 16800 | 108 | 2.7 | 788+15 | 16.71 | 0.34 |
| 3 | 48 | 302.4 (310, 286, 311) | 21.94 (21.9, 21.5, 22.4) | 16800 | 144 | 3.7 | 788+15 | 16.75 | 0.39 |
| 4 | 60 | 230.5 (246, 210, 236) | 17.63 (18.0, 17.2, 17.7) | 16800 | 180 | 4.6 | 788+15 | 16.81 | 0.44 |
| 5 | 72 | 201.2 (202, 200, 202) | 14.87 (14.9, 14.9, 14.9) | 16800 | 216 | 5.5 | 788+15 | 16.87 | 0.49 |
| 6 | 84 | 169.3 (171, 169, 168) | 12.68 (12.7, 12.7, 12.7) | 16800 | 252 | 6.4 | 788+15 | 16.90 | 0.53 |

Time per token is close to linear in layer visits (estimated by a straight-line fit, not a new measurement): generation 1.29 ms + 0.92 ms per visit (largest residual 0.7 ms), so 1 pass is 1.91 times as fast as 3 against 2.00 if exactly proportional; prompt processing is slightly cheaper per visit at fewer passes (1 pass is 2.19 times as fast as 3). Memory:

- **Weights are shared across passes**: the logged weight buffers sum to 16,800 MiB (16.41 GiB; the file is 17,627,940,768 bytes, 16.42 GiB), and the compute buffer (788 MiB on Metal plus 15 MiB on the CPU) does not change with the pass count.
- **KV grows with the pass count, each pass has its own cache.** The table's KV column is measured at 768 cells (n_ctx 648) and says nothing about longer contexts. These tools call `llama_context_default_params`, where the sliding-window layers keep a full-size cache (the log says "using full-size SWA cache"); llama-server and llama-cli default to `swa_full=false`, where those layers hold 1,536 cells (not 1,024). *Estimated, not measured*: one extra pass adds about 92 MiB of f16 KV at a 4k context, 316 MiB at 32k, 1.06 GiB at 128k and 8.1 GiB at the 1M-token trained context (4,096 bytes per layer per cell, 10 sliding-window and 2 global layers per pass, the global layers being 11 and 17 in the GGUF's `sliding_window_pattern`).
- **Max RSS (16.7 to 16.9 GiB) is dominated by the memory-mapped weights and the "peak memory footprint" (0.3 to 0.5 GiB) excludes mapped file pages**, so neither says how much GPU memory a pass count needs. The "Metal working set" of about 25,558 MiB that llama.cpp prints is the free memory it may use (a budget), not what the run used. I have no measurement of total GPU use per pass count.

### bpb, runs and checks

- **bpb.** Bits per byte of the stored NFC text (all 180 documents are NFC; the bytes are those of the scored tokens' UTF-8, not of joined letters), first token of each 2,048-token window unscored, no document-start token, documents not concatenated, 7 of 180 documents span more than one window. Not comparable with llama-perplexity or with the Team 5 harness's numbers.
- **One run per cell, no repeats.** The subset is 180 documents (34.6 to 36.0 KB per slice, 4 to 9 documents per Indic slice, only documents under 36 KB), 532,013 scored bytes, 107,722 scored tokens; the same documents for every pass count, so pass comparisons are paired. Intervals are slice-stratified document bootstraps (2,000 resamples, seed 0; 10,000, seed 12345, for the per-slice and unit tables), the printed value is the point estimate. The tokenizer round trip is byte-exact on 180 of 180 documents (`roundtrip_bad_docs: 0` in the result files).
- **Checks not in this pull request.** The scoring tool, the tokenizer round trip and the padding were checked on CPU against a tiny model; those scripts are not in this pull request.
- **Not done:** no comparison with an unquantised model; no context length other than 2,048 for loss; no batch above 1 for speed; no downstream task; the A3 (DSpark) results are in the G12 pull request, not here.

