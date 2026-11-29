# Design tasks 1-4: unit lists, compression and the lossless check (G3)

Made by `harness/design_units.py`; every number is in `design_units.json`, the plots are `design_units_*.png`. Run on Linux-6.18.55+-x86_64-with-glibc2.39, 4 CPUs, tokenizers 0.23.3, tiktoken 0.14.0, script sha256 `5cae0bdd83347728…`.

## Setup

- **Training text:** sample v0 `train/` (sha256 of its `SHA256SUMS`: `0b7da76396a7078b…`). 0 exact duplicate docs and 0 docs that are also held out dropped first, then a fixed random order (seed 20261128) and nested sets: 10MB = 2,438 docs, 9,998,796 bytes; 100MB = 23,843 docs, 99,993,726 bytes; 1GB = 239,774 docs, 999,999,251 bytes. `train_text.parquet` sha256 `a4d416211d528711…`.
- **Held-out text:** every `heldout/` doc of the same packs, never in training. The 12 domains of the brief; the other Stage 1 packs are extra rows, not in the mean.

| Domain | Packs | Docs | Bytes | Docs not in NFC |
|---|---|---:|---:|---:|
| English web | en-dclm, en-fineweb-edu, en-nemotroncc | 2,294 | 10,658,248 | 0 |
| Science PDFs | sci-finepdfs | 63 | 851,970 | 1 |
| Math | math-finemath, math-megamath | 481 | 2,623,284 | 2 |
| Python | code-python | 718 | 3,385,804 | 1 |
| C++ | code-cpp | 613 | 3,814,681 | 0 |
| JS/TS | code-js-ts | 1,234 | 3,731,529 | 0 |
| Notebooks | cadj-notebooks | 169 | 1,379,992 | 0 |
| Hindi | ind-hi-fw2, ind-hi-hplt, ind-hi-indiccorp, ind-hi-sangraha-s, ind-hi-sangraha-v | 1,531 | 3,704,933 | 145 |
| Marathi | ind-mr-fw2, ind-mr-sangraha-v | 222 | 1,231,485 | 53 |
| Tamil | ind-ta-fw2, ind-ta-sangraha-s, ind-ta-sangraha-v | 159 | 1,388,439 | 0 |
| Bengali | ind-bn-fw2, ind-bn-sangraha-v | 214 | 1,604,130 | 0 |
| Sanskrit | ind-sa-fw2 | 55 | 766,547 | 0 |
| English synthetic (extra) | en-nemotroncc-synth | 1,975 | 3,308,100 | 0 |
| Java (extra) | code-java | 847 | 3,359,568 | 0 |
| Go (extra) | code-go | 872 | 3,544,872 | 0 |
| Rust (extra) | code-rust | 612 | 3,958,724 | 0 |
| Commits (extra) | cadj-commits | 826 | 1,549,806 | 0 |
| StackExchange (extra) | cadj-stackexchange | 409 | 1,371,886 | 1 |
| Telugu (extra) | ind-te-fw2, ind-te-sangraha-s, ind-te-sangraha-v | 189 | 1,068,436 | 0 |
| Kannada (extra) | ind-kn-fw2, ind-kn-sangraha-s, ind-kn-sangraha-v | 224 | 1,332,749 | 0 |
| Malayalam (extra) | ind-ml-fw2 | 185 | 1,174,302 | 0 |
| Gujarati (extra) | ind-gu-fw2 | 239 | 1,348,910 | 0 |
| Odia (extra) | ind-or-fw2 | 328 | 1,265,224 | 0 |

- **Word rule:** a word is a maximal run of non-whitespace (`str.split()`), for every domain. For code this is only a relative measure; bytes per token is the comparable one.
- **Mean:** the plain average over the 12 brief domains, so each counts the same.
- **Names of our lists:** `plain <set> <merges>` is BPE with p1536's pre-tokenizer; `SuperBPE <set> tNk <rule> <merges>` is stage 1 cut at N merges, then stage 2 with that split rule; `≤32B` drops every merge whose unit is longer than 32 bytes. Ids = 256 bytes + merges (a few fewer when two merges make the same unit).

## Task 1: tokens per word by domain (lower is better)

| Unit list | Ids | English web | Science PDFs | Math | Python | C++ | JS/TS | Notebooks | Hindi | Marathi | Tamil | Bengali | Sanskrit | **Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 1.280 | 1.468 | 1.627 | 2.957 | 3.246 | 2.799 | 2.450 | 1.537 | 1.904 | 2.374 | 2.029 | 3.454 | **2.260** |
| o200k_base | 200,019 | 1.268 | 1.448 | 1.573 | 2.889 | 3.114 | 2.686 | 2.400 | 1.629 | 2.511 | 3.146 | 2.330 | 3.727 | **2.393** |
| Sarvam-1 | 68,096 | 1.542 | 1.845 | 2.058 | 4.360 | 4.433 | 4.099 | 3.635 | 1.460 | 1.932 | 2.356 | 2.045 | 3.700 | **2.789** |
| SuperBPE 128k (released) | 128,001 | 0.938 | 1.182 | 1.306 | 3.011 | 3.187 | 2.740 | 2.414 | 3.876 | 5.371 | 9.705 | 7.245 | 6.154 | **3.927** |
| UW OLMo2 SuperBPE t180k | 200,005 | 0.939 | 1.152 | 1.283 | 2.993 | 3.151 | 2.679 | 2.429 | 3.838 | 5.670 | 8.159 | 5.973 | 6.608 | **3.739** |
| plain 1GB 100,000 ≤32B | 100,256 | 1.302 | 1.493 | 1.562 | 2.924 | 3.167 | 2.737 | 2.400 | 1.414 | 1.866 | 2.448 | 1.996 | 2.764 | **2.173** |
| plain 1GB 130,816 ≤32B | 131,072 | 1.282 | 1.469 | 1.545 | 2.884 | 3.128 | 2.707 | 2.367 | 1.369 | 1.777 | 2.303 | 1.875 | 2.653 | **2.113** |
| plain 1GB 199,749 ≤32B | 200,005 | 1.257 | 1.438 | 1.524 | 2.831 | 3.076 | 2.669 | 2.323 | 1.312 | 1.659 | 2.115 | 1.718 | 2.474 | **2.033** |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 1.052 | 1.252 | 1.301 | 2.611 | 2.800 | 2.378 | 2.021 | 1.274 | 1.884 | 2.498 | 2.055 | 2.795 | **1.993** |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 1.006 | 1.205 | 1.250 | 2.531 | 2.724 | 2.305 | 1.936 | 1.211 | 1.814 | 2.385 | 1.977 | 2.705 | **1.921** |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 0.951 | 1.149 | 1.197 | 2.433 | 2.635 | 2.216 | 1.840 | 1.124 | 1.674 | 2.185 | 1.801 | 2.549 | **1.813** |

## Task 1: bytes per token by domain (higher is better)

| Unit list | Ids | English web | Science PDFs | Math | Python | C++ | JS/TS | Notebooks | Hindi | Marathi | Tamil | Bengali | Sanskrit | **Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 4.70 | 4.23 | 3.69 | 3.95 | 3.40 | 3.86 | 3.72 | 8.44 | 9.49 | 10.16 | 8.35 | 6.04 | **5.84** |
| o200k_base | 200,019 | 4.75 | 4.29 | 3.81 | 4.04 | 3.54 | 4.02 | 3.79 | 7.97 | 7.19 | 7.67 | 7.27 | 5.60 | **5.33** |
| Sarvam-1 | 68,096 | 3.90 | 3.36 | 2.92 | 2.68 | 2.49 | 2.64 | 2.50 | 8.89 | 9.35 | 10.24 | 8.28 | 5.64 | **5.24** |
| SuperBPE 128k (released) | 128,001 | 6.42 | 5.25 | 4.59 | 3.88 | 3.46 | 3.94 | 3.77 | 3.35 | 3.36 | 2.49 | 2.34 | 3.39 | **3.85** |
| UW OLMo2 SuperBPE t180k | 200,005 | 6.41 | 5.39 | 4.67 | 3.91 | 3.50 | 4.03 | 3.75 | 3.38 | 3.19 | 2.96 | 2.84 | 3.16 | **3.93** |
| plain 1GB 100,000 ≤32B | 100,256 | 4.62 | 4.16 | 3.84 | 4.00 | 3.48 | 3.95 | 3.79 | 9.18 | 9.68 | 9.86 | 8.49 | 7.55 | **6.05** |
| plain 1GB 130,816 ≤32B | 131,072 | 4.69 | 4.23 | 3.88 | 4.05 | 3.52 | 3.99 | 3.85 | 9.48 | 10.16 | 10.48 | 9.03 | 7.86 | **6.27** |
| plain 1GB 199,749 ≤32B | 200,005 | 4.79 | 4.32 | 3.94 | 4.13 | 3.58 | 4.05 | 3.92 | 9.89 | 10.88 | 11.41 | 9.86 | 8.43 | **6.60** |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 5.72 | 4.96 | 4.61 | 4.48 | 3.94 | 4.54 | 4.51 | 10.19 | 9.59 | 9.66 | 8.24 | 7.46 | **6.49** |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 5.98 | 5.15 | 4.80 | 4.62 | 4.05 | 4.69 | 4.70 | 10.71 | 9.95 | 10.12 | 8.57 | 7.71 | **6.75** |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 6.33 | 5.40 | 5.01 | 4.80 | 4.18 | 4.88 | 4.95 | 11.55 | 10.79 | 11.05 | 9.40 | 8.18 | **7.21** |

Extra domains, bytes per token (not in the mean):

| Unit list | Ids | English synthetic | Java | Go | Rust | Commits | StackExchange | Telugu | Kannada | Malayalam | Gujarati | Odia |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 5.01 | 4.21 | 3.33 | 3.84 | 4.08 | 3.85 | 8.61 | 9.19 | 10.18 | 8.13 | 8.97 |
| o200k_base | 200,019 | 5.06 | 4.40 | 3.44 | 3.98 | 4.20 | 3.92 | 6.67 | 7.00 | 7.89 | 6.92 | 2.71 |
| Sarvam-1 | 68,096 | 4.07 | 2.86 | 2.29 | 2.69 | 2.77 | 2.89 | 8.65 | 9.04 | 8.33 | 7.88 | 7.30 |
| SuperBPE 128k (released) | 128,001 | 6.53 | 4.35 | 3.45 | 3.78 | 4.08 | 4.44 | 1.78 | 1.65 | 1.48 | 1.61 | 1.02 |
| UW OLMo2 SuperBPE t180k | 200,005 | 6.51 | 4.55 | 3.43 | 3.85 | 4.14 | 4.49 | 2.23 | 2.19 | 1.77 | 1.91 | 1.35 |
| plain 1GB 100,000 ≤32B | 100,256 | 4.94 | 4.31 | 3.46 | 3.98 | 4.16 | 3.95 | 8.42 | 9.03 | 9.62 | 8.12 | 9.26 |
| plain 1GB 130,816 ≤32B | 131,072 | 5.03 | 4.37 | 3.50 | 4.02 | 4.21 | 3.99 | 9.00 | 9.63 | 10.29 | 8.58 | 9.83 |
| plain 1GB 199,749 ≤32B | 200,005 | 5.13 | 4.44 | 3.55 | 4.08 | 4.27 | 4.05 | 9.93 | 10.56 | 11.33 | 9.34 | 10.76 |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 5.97 | 5.22 | 4.53 | 4.56 | 5.04 | 4.79 | 8.21 | 8.76 | 9.27 | 8.12 | 8.91 |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 6.26 | 5.41 | 4.71 | 4.69 | 5.21 | 4.96 | 8.52 | 9.13 | 9.72 | 8.51 | 9.32 |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 6.64 | 5.64 | 4.92 | 4.86 | 5.43 | 5.17 | 9.33 | 10.04 | 10.65 | 9.31 | 10.24 |

## Task 1: compression against dictionary size

![curve](design_units_curve.png)

Mean bytes per token over the 12 domains. Each list is cut to its first k merges (a prefix of a BPE is a BPE). Below t = 80k merges SuperBPE is its stage 1, the plain list. A dash: no list of that size (training stopped earlier because no pair was seen twice, or the list is smaller).

| Unit list | 1,000 | 10,000 | 100,000 | 200,000 | 500,000 | 1,000,000 |
|---|---:|---:|---:|---:|---:|---:|
| o200k (cut) | 2.096 | 3.305 | 4.848 | – | – | – |
| UW SuperBPE t180k (cut) | 1.601 | 2.258 | 3.234 | – | – | – |
| plain 10MB | 2.561 | 3.977 | 5.672 | – | – | – |
| plain 10MB ≤32B | – | – | 5.667 | – | – | – |
| plain 100MB | 2.528 | 4.008 | 5.943 | – | – | – |
| plain 100MB ≤32B | – | – | 5.935 | – | – | – |
| plain 1GB | 2.533 | 4.051 | 6.056 | – | – | 7.641 |
| plain 1GB ≤32B | 2.533 | 4.051 | 6.048 | – | – | 7.516 |
| SuperBPE 100MB t80k | 2.528 | 4.008 | 6.361 | 7.012 | 7.818 | 8.331 |
| SuperBPE 100MB t80k ≤32B | – | – | 6.353 | 7.002 | 7.777 | 8.211 |
| SuperBPE 1GB t80k | 2.533 | 4.051 | 6.499 | 7.238 | 8.182 | 8.837 |
| SuperBPE 1GB t80k ≤32B | 2.533 | 4.051 | 6.490 | 7.212 | 8.103 | 8.664 |

## Task 1: the 32- and 64-byte caps

| Unit list | No cap | ≤64 B | ≤32 B | Longest unit with no cap (bytes) |
|---|---:|---:|---:|---:|
| plain 10MB 100,000 | 5.672 | 5.672 | 5.667 | 161 |
| plain 100MB 100,000 | 5.943 | 5.944 | 5.935 | 232 |
| plain 1GB 1,000 | 2.533 | 2.533 | 2.533 | 32 |
| plain 1GB 10,000 | 4.051 | 4.051 | 4.051 | 64 |
| plain 1GB 67,840 | 5.706 | 5.706 | 5.703 | 128 |
| plain 1GB 100,000 | 6.056 | 6.056 | 6.048 | 128 |
| plain 1GB 127,745 | 6.262 | 6.263 | 6.251 | 128 |
| plain 1GB 130,816 | 6.281 | 6.282 | 6.269 | 128 |
| plain 1GB 199,749 | 6.624 | 6.623 | 6.600 | 131 |
| plain 1GB 1,000,000 | 7.641 | 7.640 | 7.516 | 576 |
| SuperBPE 100MB t80k upstream 100,000 | 6.128 | 6.127 | 6.118 | 325 |
| SuperBPE 100MB t80k marks 100,000 | 6.361 | 6.360 | 6.349 | 325 |
| SuperBPE 100MB t80k names 100,000 | 6.361 | 6.360 | 6.353 | 325 |
| SuperBPE 100MB t80k names 200,000 | 7.012 | 7.013 | 7.002 | 328 |
| SuperBPE 100MB t80k names 500,000 | 7.818 | 7.818 | 7.777 | 1101 |
| SuperBPE 100MB t80k names 1,000,000 | 8.331 | 8.325 | 8.211 | 1101 |
| SuperBPE 1GB t80k names 100,000 | 6.499 | 6.499 | 6.490 | 325 |
| SuperBPE 1GB t80k names 127,745 | 6.741 | 6.741 | 6.728 | 325 |
| SuperBPE 1GB t80k names 130,816 | 6.767 | 6.767 | 6.755 | 354 |
| SuperBPE 1GB t80k names 199,749 | 7.237 | 7.236 | 7.210 | 354 |
| SuperBPE 1GB t80k names 200,000 | 7.238 | 7.237 | 7.212 | 354 |
| SuperBPE 1GB t80k names 500,000 | 8.182 | 8.178 | 8.103 | 520 |
| SuperBPE 1GB t80k names 1,000,000 | 8.837 | 8.829 | 8.664 | 1583 |
| SuperBPE 1GB t180k names 200,000 | 7.253 | 7.251 | 7.216 | 325 |

## Task 1: names kept whole

4,313 distinct names seen at least twice in the 12 held-out domains (29,137 occurrences): identifiers like `x45`, `fp16` and dotted names like `E.UFL`. The share of occurrences that encode as one unit with a leading space. Most frequent: `v8`, `U.S.`, `cv2`, `uint32_t`, `uint8_t`, `V_OP4_S`, `int64_t`, `c1`, `c2`, `p1`, `O2`, `h1`, `x1`, `v2`, `x2`.

| Unit list | Ids | Names kept whole |
|---|---:|---:|
| p1536 (frozen) | 131,072 | 0.0% |
| o200k_base | 200,019 | 0.0% |
| Sarvam-1 | 68,096 | 0.0% |
| SuperBPE 128k (released) | 128,001 | 1.6% |
| UW OLMo2 SuperBPE t80k | 200,005 | 2.0% |
| UW OLMo2 SuperBPE t180k | 200,005 | 1.5% |
| plain 10MB 1,000 | 1,256 | 0.0% |
| plain 10MB 10,000 | 10,256 | 0.0% |
| plain 10MB 100,000 | 100,256 | 0.0% |
| plain 10MB 100,000 ≤32B | 100,256 | 0.0% |
| plain 100MB 1,000 | 1,256 | 0.0% |
| plain 100MB 10,000 | 10,256 | 0.0% |
| plain 100MB 100,000 | 100,256 | 0.0% |
| plain 100MB 100,000 ≤32B | 100,256 | 0.0% |
| plain 1GB 1,000 | 1,256 | 0.0% |
| plain 1GB 1,000 ≤32B | 1,256 | 0.0% |
| plain 1GB 10,000 | 10,256 | 0.0% |
| plain 1GB 10,000 ≤32B | 10,256 | 0.0% |
| plain 1GB 67,840 | 68,096 | 0.0% |
| plain 1GB 67,840 ≤32B | 68,096 | 0.0% |
| plain 1GB 100,000 | 100,256 | 0.0% |
| plain 1GB 100,000 ≤32B | 100,256 | 0.0% |
| plain 1GB 127,745 | 128,001 | 0.0% |
| plain 1GB 127,745 ≤32B | 128,001 | 0.0% |
| plain 1GB 130,816 | 131,072 | 0.0% |
| plain 1GB 130,816 ≤32B | 131,072 | 0.0% |
| plain 1GB 199,749 | 200,005 | 0.0% |
| plain 1GB 199,749 ≤32B | 200,005 | 0.0% |
| plain 1GB 1,000,000 | 1,000,256 | 0.0% |
| plain 1GB 1,000,000 ≤32B | 959,323 | 0.0% |
| plain 100MB 100,000 digits r2l3 | 100,256 | 0.0% |
| plain 100MB 100,000 digits single | 100,256 | 0.0% |
| plain 100MB 100,000 digits whole | 100,256 | 0.0% |
| SuperBPE 100MB t80k upstream 100,000 | 100,222 | 1.3% |
| SuperBPE 100MB t80k upstream 100,000 ≤32B | 99,583 | 1.3% |
| SuperBPE 100MB t80k marks 100,000 | 100,221 | 1.3% |
| SuperBPE 100MB t80k marks 100,000 ≤32B | 99,565 | 1.3% |
| SuperBPE 100MB t80k names 100,000 | 100,223 | 12.7% |
| SuperBPE 100MB t80k names 100,000 ≤32B | 100,221 | 12.8% |
| SuperBPE 100MB t80k names 200,000 | 200,181 | 21.6% |
| SuperBPE 100MB t80k names 200,000 ≤32B | 200,181 | 21.7% |
| SuperBPE 100MB t80k names 500,000 | 500,118 | 28.3% |
| SuperBPE 100MB t80k names 500,000 ≤32B | 500,108 | 28.4% |
| SuperBPE 100MB t80k names 1,000,000 | 1,000,036 | 31.2% |
| SuperBPE 100MB t80k names 1,000,000 ≤32B | 949,464 | 31.2% |
| SuperBPE 1GB t80k names 100,000 | 100,211 | 14.2% |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 14.6% |
| SuperBPE 1GB t80k names 127,745 | 127,935 | 20.4% |
| SuperBPE 1GB t80k names 127,745 ≤32B | 127,934 | 20.4% |
| SuperBPE 1GB t80k names 130,816 | 131,004 | 20.5% |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 20.6% |
| SuperBPE 1GB t80k names 199,749 | 199,911 | 25.3% |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 25.3% |
| SuperBPE 1GB t80k names 200,000 | 200,162 | 25.3% |
| SuperBPE 1GB t80k names 200,000 ≤32B | 200,161 | 25.3% |
| SuperBPE 1GB t80k names 500,000 | 500,049 | 31.3% |
| SuperBPE 1GB t80k names 500,000 ≤32B | 500,047 | 31.6% |
| SuperBPE 1GB t80k names 1,000,000 | 999,926 | 34.5% |
| SuperBPE 1GB t80k names 1,000,000 ≤32B | 962,539 | 34.5% |
| SuperBPE 1GB t180k names 200,000 | 200,224 | 16.5% |
| SuperBPE 1GB t180k names 200,000 ≤32B | 198,467 | 16.5% |

## Task 2: lossless

decode(encode(x)) == x, counted over every held-out doc (brief and extra domains). `== normalizer(x)` is the same check after the list's own normalizer (p1536: NFC and the v1 fixes; ours and o200k have none).

| Unit list | Docs | decode(encode(x)) == x | == normalizer(x) |
|---|---:|---:|---:|
| p1536 (frozen) | 14,459 | 14,040 | 14,459 |
| o200k_base | 14,459 | 14,459 | 14,459 |
| o200k first 1k | 14,459 | 14,459 | 14,459 |
| o200k first 10k | 14,459 | 14,459 | 14,459 |
| o200k first 100k | 14,459 | 14,459 | 14,459 |
| Sarvam-1 | 14,459 | 14,426 | 14,426 |
| SuperBPE 128k (released) | 14,459 | 14,459 | 14,459 |
| UW OLMo2 SuperBPE t80k | 14,459 | 14,459 | 14,459 |
| UW OLMo2 SuperBPE t180k | 14,459 | 14,459 | 14,459 |
| UW OLMo2 SuperBPE t180k first 1k | 14,459 | 14,459 | 14,459 |
| UW OLMo2 SuperBPE t180k first 10k | 14,459 | 14,459 | 14,459 |
| UW OLMo2 SuperBPE t180k first 100k | 14,459 | 14,459 | 14,459 |
| plain 10MB 1,000 | 14,459 | 14,459 | 14,459 |
| plain 10MB 10,000 | 14,459 | 14,459 | 14,459 |
| plain 10MB 100,000 | 14,459 | 14,459 | 14,459 |
| plain 10MB 100,000 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 10MB 100,000 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 100MB 1,000 | 14,459 | 14,459 | 14,459 |
| plain 100MB 10,000 | 14,459 | 14,459 | 14,459 |
| plain 100MB 100,000 | 14,459 | 14,459 | 14,459 |
| plain 100MB 100,000 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 100MB 100,000 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 1,000 | 14,459 | 14,459 | 14,459 |
| plain 1GB 1,000 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 1,000 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 10,000 | 14,459 | 14,459 | 14,459 |
| plain 1GB 10,000 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 10,000 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 67,840 | 14,459 | 14,459 | 14,459 |
| plain 1GB 67,840 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 67,840 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 100,000 | 14,459 | 14,459 | 14,459 |
| plain 1GB 100,000 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 100,000 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 127,745 | 14,459 | 14,459 | 14,459 |
| plain 1GB 127,745 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 127,745 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 130,816 | 14,459 | 14,459 | 14,459 |
| plain 1GB 130,816 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 130,816 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 199,749 | 14,459 | 14,459 | 14,459 |
| plain 1GB 199,749 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 199,749 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 1GB 1,000,000 | 14,459 | 14,459 | 14,459 |
| plain 1GB 1,000,000 ≤32B | 14,459 | 14,459 | 14,459 |
| plain 1GB 1,000,000 ≤64B | 14,459 | 14,459 | 14,459 |
| plain 100MB 100,000 digits r2l3 | 14,459 | 14,459 | 14,459 |
| plain 100MB 100,000 digits single | 14,459 | 14,459 | 14,459 |
| plain 100MB 100,000 digits whole | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k upstream 100,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k upstream 100,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k upstream 100,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k marks 100,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k marks 100,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k marks 100,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 100,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 100,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 100,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 200,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 200,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 200,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 500,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 500,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 500,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 1,000,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 1,000,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 100MB t80k names 1,000,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 100,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 100,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 100,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 127,745 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 127,745 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 127,745 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 130,816 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 130,816 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 130,816 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 199,749 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 199,749 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 199,749 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 200,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 200,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 200,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 500,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 500,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 500,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 1,000,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 1,000,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t80k names 1,000,000 ≤64B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t180k names 200,000 | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t180k names 200,000 ≤32B | 14,459 | 14,459 | 14,459 |
| SuperBPE 1GB t180k names 200,000 ≤64B | 14,459 | 14,459 | 14,459 |

## Task 2: unseen units and byte fallback

- **Unseen units:** the share of held-out tokens whose id never occurs when the list encodes its own training text (p1536: its training-text counts from #719). Such ids have untrained embeddings.
- **Zero-count ids:** ids of the list that never occur on its own training text.
- **Byte fallback:** the share of held-out tokens that are only part of one character's UTF-8 bytes.

| Unit list | Ids | Zero-count ids | Unseen units (held-out) | Byte fallback (held-out) | Ids unused on held-out |
|---|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 9,702 | 0.6109% | 0.341% | 22,103 |
| o200k_base | 200,019 | – | – | 1.321% | 90,203 |
| o200k first 1k | 1,256 | – | – | 25.258% | 79 |
| o200k first 10k | 10,256 | – | – | 11.480% | 781 |
| o200k first 100k | 100,256 | – | – | 3.005% | 32,813 |
| Sarvam-1 | 68,096 | – | – | 1.416% | 13,196 |
| SuperBPE 128k (released) | 128,001 | – | – | 32.589% | 13,533 |
| UW OLMo2 SuperBPE t80k | 200,005 | – | – | 31.113% | 22,773 |
| UW OLMo2 SuperBPE t180k | 200,005 | – | – | 17.936% | 61,671 |
| UW OLMo2 SuperBPE t180k first 1k | 1,248 | – | – | 38.276% | 41 |
| UW OLMo2 SuperBPE t180k first 10k | 10,248 | – | – | 42.684% | 59 |
| UW OLMo2 SuperBPE t180k first 100k | 100,248 | – | – | 24.207% | 14,635 |
| plain 10MB 1,000 | 1,256 | – | – | 12.617% | 49 |
| plain 10MB 10,000 | 10,256 | 85 | 0.0057% | 2.781% | 90 |
| plain 10MB 100,000 | 100,256 | 7,006 | 0.3900% | 0.822% | 13,918 |
| plain 10MB 100,000 ≤32B | 100,256 | 6,935 | 0.3912% | 0.820% | 13,835 |
| plain 10MB 100,000 ≤64B | 100,256 | – | – | 0.822% | 13,913 |
| plain 100MB 1,000 | 1,256 | – | – | 12.191% | 49 |
| plain 100MB 10,000 | 10,256 | 48 | 0.0001% | 2.360% | 59 |
| plain 100MB 100,000 | 100,256 | 606 | 0.0032% | 0.483% | 5,704 |
| plain 100MB 100,000 ≤32B | 100,256 | 619 | 0.0031% | 0.482% | 5,728 |
| plain 100MB 100,000 ≤64B | 100,256 | – | – | 0.482% | 5,710 |
| plain 1GB 1,000 | 1,256 | – | – | 11.881% | 49 |
| plain 1GB 1,000 ≤32B | 1,256 | – | – | 11.881% | 49 |
| plain 1GB 1,000 ≤64B | 1,256 | – | – | 11.881% | 49 |
| plain 1GB 10,000 | 10,256 | 21 | 0.0000% | 2.223% | 53 |
| plain 1GB 10,000 ≤32B | 10,256 | 21 | 0.0000% | 2.223% | 53 |
| plain 1GB 10,000 ≤64B | 10,256 | – | – | 2.223% | 53 |
| plain 1GB 67,840 | 68,096 | 35 | 0.0000% | 0.400% | 695 |
| plain 1GB 67,840 ≤32B | 68,096 | 35 | 0.0000% | 0.396% | 681 |
| plain 1GB 67,840 ≤64B | 68,096 | – | – | 0.398% | 689 |
| plain 1GB 100,000 | 100,256 | 62 | 0.0000% | 0.271% | 2,301 |
| plain 1GB 100,000 ≤32B | 100,256 | 61 | 0.0000% | 0.269% | 2,297 |
| plain 1GB 100,000 ≤64B | 100,256 | – | – | 0.271% | 2,299 |
| plain 1GB 127,745 | 128,001 | 100 | 0.0000% | 0.215% | 5,103 |
| plain 1GB 127,745 ≤32B | 128,001 | 98 | 0.0000% | 0.214% | 5,127 |
| plain 1GB 127,745 ≤64B | 128,001 | – | – | 0.215% | 5,097 |
| plain 1GB 130,816 | 131,072 | 103 | 0.0000% | 0.210% | 5,536 |
| plain 1GB 130,816 ≤32B | 131,072 | 101 | 0.0000% | 0.210% | 5,535 |
| plain 1GB 130,816 ≤64B | 131,072 | – | – | 0.210% | 5,526 |
| plain 1GB 199,749 | 200,005 | 269 | 0.0001% | 0.149% | 20,589 |
| plain 1GB 199,749 ≤32B | 200,005 | 260 | 0.0001% | 0.147% | 20,734 |
| plain 1GB 199,749 ≤64B | 200,005 | – | – | 0.149% | 20,603 |
| plain 1GB 1,000,000 | 1,000,256 | 17,006 | 0.0091% | 0.044% | 620,256 |
| plain 1GB 1,000,000 ≤32B | 959,323 | 15,188 | 0.0078% | 0.045% | 588,489 |
| plain 1GB 1,000,000 ≤64B | 998,588 | – | – | 0.044% | 618,882 |
| plain 100MB 100,000 digits r2l3 | 100,256 | 606 | 0.0032% | 0.482% | 5,701 |
| plain 100MB 100,000 digits single | 100,256 | 635 | 0.0032% | 0.453% | 5,905 |
| plain 100MB 100,000 digits whole | 100,256 | 623 | 0.0032% | 0.483% | 5,731 |
| SuperBPE 100MB t80k upstream 100,000 | 100,222 | 2,455 | 0.0057% | 0.630% | 7,004 |
| SuperBPE 100MB t80k upstream 100,000 ≤32B | 99,583 | 2,258 | 0.0052% | 0.629% | 6,723 |
| SuperBPE 100MB t80k upstream 100,000 ≤64B | 100,110 | – | – | 0.630% | 6,962 |
| SuperBPE 100MB t80k marks 100,000 | 100,221 | 1,181 | 0.0057% | 0.641% | 5,803 |
| SuperBPE 100MB t80k marks 100,000 ≤32B | 99,565 | 997 | 0.0052% | 0.639% | 5,533 |
| SuperBPE 100MB t80k marks 100,000 ≤64B | 100,102 | – | – | 0.640% | 5,754 |
| SuperBPE 100MB t80k names 100,000 | 100,223 | 1,180 | 0.0058% | 0.642% | 5,800 |
| SuperBPE 100MB t80k names 100,000 ≤32B | 100,221 | 1,024 | 0.0053% | 0.641% | 5,674 |
| SuperBPE 100MB t80k names 100,000 ≤64B | 100,223 | – | – | 0.642% | 5,773 |
| SuperBPE 100MB t80k names 200,000 | 200,181 | 5,606 | 0.0189% | 0.514% | 30,159 |
| SuperBPE 100MB t80k names 200,000 ≤32B | 200,181 | 4,388 | 0.0177% | 0.510% | 28,929 |
| SuperBPE 100MB t80k names 200,000 ≤64B | 200,181 | – | – | 0.513% | 29,905 |
| SuperBPE 100MB t80k names 500,000 | 500,118 | 30,814 | 0.0991% | 0.408% | 169,221 |
| SuperBPE 100MB t80k names 500,000 ≤32B | 500,108 | 23,433 | 0.0901% | 0.406% | 165,871 |
| SuperBPE 100MB t80k names 500,000 ≤64B | 500,117 | – | – | 0.408% | 168,471 |
| SuperBPE 100MB t80k names 1,000,000 | 1,000,036 | 93,704 | 0.3214% | 0.372% | 521,411 |
| SuperBPE 100MB t80k names 1,000,000 ≤32B | 949,464 | 67,420 | 0.2859% | 0.370% | 479,696 |
| SuperBPE 100MB t80k names 1,000,000 ≤64B | 994,113 | – | – | 0.372% | 515,909 |
| SuperBPE 1GB t80k names 100,000 | 100,211 | 429 | 0.0002% | 0.398% | 2,470 |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 370 | 0.0001% | 0.398% | 2,355 |
| SuperBPE 1GB t80k names 100,000 ≤64B | 100,211 | – | – | 0.398% | 2,446 |
| SuperBPE 1GB t80k names 127,745 | 127,935 | 799 | 0.0002% | 0.369% | 5,291 |
| SuperBPE 1GB t80k names 127,745 ≤32B | 127,934 | 636 | 0.0001% | 0.363% | 5,066 |
| SuperBPE 1GB t80k names 127,745 ≤64B | 127,935 | – | – | 0.369% | 5,244 |
| SuperBPE 1GB t80k names 130,816 | 131,004 | 828 | 0.0002% | 0.361% | 5,622 |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 647 | 0.0001% | 0.358% | 5,381 |
| SuperBPE 1GB t80k names 130,816 ≤64B | 131,004 | – | – | 0.360% | 5,551 |
| SuperBPE 1GB t80k names 199,749 | 199,911 | 1,661 | 0.0004% | 0.271% | 15,483 |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 1,317 | 0.0004% | 0.270% | 15,018 |
| SuperBPE 1GB t80k names 199,749 ≤64B | 199,911 | – | – | 0.271% | 15,405 |
| SuperBPE 1GB t80k names 200,000 | 200,162 | 1,669 | 0.0004% | 0.272% | 15,522 |
| SuperBPE 1GB t80k names 200,000 ≤32B | 200,161 | 1,317 | 0.0004% | 0.270% | 15,054 |
| SuperBPE 1GB t80k names 200,000 ≤64B | 200,162 | – | – | 0.271% | 15,501 |
| SuperBPE 1GB t80k names 500,000 | 500,049 | 8,262 | 0.0028% | 0.167% | 119,630 |
| SuperBPE 1GB t80k names 500,000 ≤32B | 500,047 | 6,291 | 0.0025% | 0.165% | 118,946 |
| SuperBPE 1GB t80k names 500,000 ≤64B | 500,048 | – | – | 0.167% | 119,539 |
| SuperBPE 1GB t80k names 1,000,000 | 999,926 | 29,489 | 0.0102% | 0.117% | 430,234 |
| SuperBPE 1GB t80k names 1,000,000 ≤32B | 962,539 | 20,295 | 0.0085% | 0.117% | 404,752 |
| SuperBPE 1GB t80k names 1,000,000 ≤64B | 995,795 | – | – | 0.117% | 426,683 |
| SuperBPE 1GB t180k names 200,000 | 200,224 | 668 | 0.0003% | 0.192% | 16,189 |
| SuperBPE 1GB t180k names 200,000 ≤32B | 198,467 | 597 | 0.0002% | 0.191% | 15,817 |
| SuperBPE 1GB t180k names 200,000 ≤64B | 199,981 | – | – | 0.192% | 16,111 |

## Task 2: numbers

Plain BPE on 100 MB, 100k merges, four number rules (nothing else changes). `l2r3` is p1536's rule.

| Number rule | Mean bytes/token | Math | Science PDFs | Tokens per number, Math | Unseen units (held-out) |
|---|---:|---:|---:|---:|---:|
| l2r3 | 5.943 | 3.74 | 4.13 | 1.123 | 0.0032% |
| r2l3 | 5.942 | 3.74 | 4.13 | 1.123 | 0.0032% |
| single | 5.842 | 3.56 | 3.94 | 1.79 | 0.0032% |
| whole | 5.951 | 3.75 | 4.15 | 1.095 | 0.0032% |

How fixed strings split (pieces joined with `·`; `�` is part of one character's bytes):

| Unit list | `7` | `42` | `1999` | `2026` | `12345` | `1234567` | `3.14159` | `-0.0001` | `1,50,000` | `1,000,000` | `1e-9` | `0x7fff` | `2026-11-28` | `10:45` | `₹2,499` | `99.9%` | `१२३४५` | `৩৬৫` | `௨௦௨௬` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p1536 (frozen) | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e·-·9 | 0·x·7·fff | 202·6·-·11·-·28 | 10·:·45 | ₹·2·,·499 | 99·.·9·% | १२·३·४·५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| o200k_base | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e·-·9 | 0·x·7·fff | 202·6·-·11·-·28 | 10·:·45 | ₹·2·,·499 | 99·.·9·% | १२·३·४·५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| Sarvam-1 | ·7 | ·4·2 | ·1·9·9·9 | ·2·0·2·6 | ·1·2·3·4·5 | ·1·2·3·4·5·6·7 | ·3·.·1·4·1·5·9 | -·0·.·0·0·0·1 | ·1·,·5·0·,·0·0·0 | ·1·,·0·0·0·,·0·0·0 | ·1·e·-·9 | ·0·x·7·fff | ·2·0·2·6·-·1·1·-·2·8 | ·1·0·:·4·5 | ·�·�·�·2·,·4·9·9 | ·9·9·.·9·% | १२·३·४·५ | ৩·৬·৫ | ·�·�·�·�·�·�·�·�·�·�·�·� |
| SuperBPE 128k (released) | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e-·9 | 0·x·7·fff | 202·6·-·11·-·28 | 10·:·45 | �·�·2·,·499 | 99·.·9·% | �·�·�·�·�·�·�·�·�·� | �·�·�·�·�·� | �·�·�·�·�·�·�·� |
| UW OLMo2 SuperBPE t180k | 7 | 42 | 1·999 | 2·026 | 12·345 | 1·234·567 | 3·.·14·159 | -·0·.·0·001 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e-·9 | 0·x·7·fff | 2·026·-·11·-·28 | 10·:·45 | ₹·2·,·499 | 99·.·9·% | १·२·�·�·�·�·�·� | �·�·�·�·�·� | �·�·�·�·�·�·�·� |
| plain 1GB 100,000 ≤32B | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e·-·9 | 0·x·7·fff | 202·6·-·11·-·28 | 10·:·45 | �·��·2·,·499 | 99·.·9·% | १२·३·४५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| plain 1GB 130,816 ≤32B | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e·-·9 | 0·x·7·fff | 202·6·-·11·-·28 | 10·:·45 | �·��·2·,·499 | 99·.·9·% | १२·३·४५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| plain 1GB 199,749 ≤32B | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e·-·9 | 0·x·7·fff | 202·6·-·11·-·28 | 10·:·45 | ₹·2·,·499 | 99·.·9·% | १२·३·४५ | ৩৬·৫ | �·�·�·�·�·�·�·� |
| SuperBPE 1GB t80k names 100,000 ≤32B | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e-·9 | 0·x7·fff | 202·6·-·11·-·28 | 10·:·45 | �·��·2·,·499 | 99·.·9·% | १२·३·४·५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| SuperBPE 1GB t80k names 130,816 ≤32B | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e-·9 | 0·x7·fff | 202·6·-·11·-·28 | 10·:·45 | �·��·2·,·499 | 99·.·9·% | १२·३·४५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| SuperBPE 1GB t80k names 199,749 ≤32B | 7 | 42 | 199·9 | 202·6 | 123·45 | 123·456·7 | 3·.·141·59 | -·0·.·000·1 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e-·9 | 0·x7·fff | 202·6·-·11·-·28 | 10·:·45 | �·��·2·,·499 | 99·.·9·% | १२·३·४५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| plain 100MB 100,000 digits r2l3 | 7 | 42 | 1·999 | 2·026 | 12·345 | 1·234·567 | 3·.·14·159 | -·0·.·0·001 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e·-·9 | 0·x·7·fff | 2·026·-·11·-·28 | 10·:·45 | ₹·2·,·499 | 99·.·9·% | १२·३·४·५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| plain 100MB 100,000 digits single | 7 | 4·2 | 1·9·9·9 | 2·0·2·6 | 1·2·3·4·5 | 1·2·3·4·5·6·7 | 3·.·1·4·1·5·9 | -·0·.·0·0·0·1 | 1·,·5·0·,·0·0·0 | 1·,·0·0·0·,·0·0·0 | 1·e·-·9 | 0·x·7·fff | 2·0·2·6·-·1·1·-·2·8 | 1·0·:·4·5 | ₹·2·,·4·9·9 | 9·9·.·9·% | १·२·३·४·५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |
| plain 100MB 100,000 digits whole | 7 | 42 | 1999 | 2026 | 12345 | 12345·67 | 3·.·14·159 | -·0·.·0001 | 1·,·50·,·000 | 1·,·000·,·000 | 1·e·-·9 | 0·x·7·fff | 2026·-·11·-·28 | 10·:·45 | ₹·2·,·499 | 99·.·9·% | १२·३·४·५ | ৩·৬·৫ | �·�·�·�·�·�·�·� |

## Task 3: how much text the dictionary needs

![sets](design_units_sets.png)

| Set | Docs | Merges learned (stops when no pair is seen twice) | Train seconds | Mean bytes/token at 10k | at 100k |
|---|---:|---:|---:|---:|---:|
| 10MB | 2,438 | 114,845 | 6.1 | 3.977 | 5.672 |
| 100MB | 23,843 | 488,825 | 56.0 | 4.008 | 5.943 |
| 1GB | 239,774 | 1,000,000 | 652.2 | 4.051 | 6.056 |

SuperBPE stage 2, one run per row (smaller sizes are prefixes), and the one-file export against the two-stage encoder on up to 200 docs of each brief domain:

| Run | Stage-2 text (bytes) | Stage-2 merges | Seconds | Peak RSS (GB) | Two-stage tokens | One-file tokens | Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| super_100MB_t80k_100k_upstream | 99,993,726 | 20,000 | 159.8 | 3.9 | 2,293,716 | 2,294,581 | +0.038% |
| super_100MB_t80k_100k_marks | 99,993,726 | 20,000 | 151.2 | 4.0 | 2,248,534 | 2,249,399 | +0.038% |
| super_100MB_t80k_1000k_names | 99,993,726 | 920,000 | 1006.2 | 4.9 | 1,798,023 | 1,799,135 | +0.062% |
| super_1GB_t80k_1000k_names | 500,648,616 | 920,000 | 2665.0 | 14.8 | 1,703,176 | 1,704,218 | +0.061% |
| super_1GB_t180k_200k_names | 999,999,251 | 20,000 | 1612.4 | 20.1 | 2,035,067 | 2,036,000 | +0.046% |

## Task 3: encoder rate

Tokens per second on one core: one list at a time, one process, RAYON_NUM_THREADS=1, best of 3, over the first 200,000 bytes of each brief domain (2,523,482 bytes), on Linux-6.18.55+-x86_64-with-glibc2.39 (4 CPUs).

| Unit list | Ids | Tokens/s/core |
|---|---:|---:|
| p1536 (frozen) | 131,072 | 298,641 |
| o200k_base | 200,019 | 1,717,365 |
| o200k first 1k | 1,256 | 3,544,149 |
| o200k first 10k | 10,256 | 2,407,817 |
| o200k first 100k | 100,256 | 1,801,448 |
| Sarvam-1 | 68,096 | 619,945 |
| SuperBPE 128k (released) | 128,001 | 505,085 |
| UW OLMo2 SuperBPE t80k | 200,005 | 495,153 |
| UW OLMo2 SuperBPE t180k | 200,005 | 508,623 |
| UW OLMo2 SuperBPE t180k first 1k | 1,248 | 1,416,907 |
| UW OLMo2 SuperBPE t180k first 10k | 10,248 | 1,020,453 |
| UW OLMo2 SuperBPE t180k first 100k | 100,248 | 614,960 |
| plain 10MB 1,000 | 1,256 | 563,783 |
| plain 10MB 10,000 | 10,256 | 383,996 |
| plain 10MB 100,000 | 100,256 | 304,809 |
| plain 10MB 100,000 ≤32B | 100,256 | 294,658 |
| plain 10MB 100,000 ≤64B | 100,256 | 308,374 |
| plain 100MB 1,000 | 1,256 | 493,347 |
| plain 100MB 10,000 | 10,256 | 372,108 |
| plain 100MB 100,000 | 100,256 | 308,402 |
| plain 100MB 100,000 ≤32B | 100,256 | 293,847 |
| plain 100MB 100,000 ≤64B | 100,256 | 298,513 |
| plain 1GB 1,000 | 1,256 | 544,067 |
| plain 1GB 1,000 ≤32B | 1,256 | 558,230 |
| plain 1GB 1,000 ≤64B | 1,256 | 555,504 |
| plain 1GB 10,000 | 10,256 | 375,041 |
| plain 1GB 10,000 ≤32B | 10,256 | 372,823 |
| plain 1GB 10,000 ≤64B | 10,256 | 372,407 |
| plain 1GB 67,840 | 68,096 | 309,660 |
| plain 1GB 67,840 ≤32B | 68,096 | 309,125 |
| plain 1GB 67,840 ≤64B | 68,096 | 305,871 |
| plain 1GB 100,000 | 100,256 | 296,698 |
| plain 1GB 100,000 ≤32B | 100,256 | 296,260 |
| plain 1GB 100,000 ≤64B | 100,256 | 285,508 |
| plain 1GB 127,745 | 128,001 | 288,619 |
| plain 1GB 127,745 ≤32B | 128,001 | 282,033 |
| plain 1GB 127,745 ≤64B | 128,001 | 278,360 |
| plain 1GB 130,816 | 131,072 | 276,070 |
| plain 1GB 130,816 ≤32B | 131,072 | 270,149 |
| plain 1GB 130,816 ≤64B | 131,072 | 274,143 |
| plain 1GB 199,749 | 200,005 | 272,201 |
| plain 1GB 199,749 ≤32B | 200,005 | 264,029 |
| plain 1GB 199,749 ≤64B | 200,005 | 267,274 |
| plain 1GB 1,000,000 | 1,000,256 | 231,414 |
| plain 1GB 1,000,000 ≤32B | 959,323 | 226,198 |
| plain 1GB 1,000,000 ≤64B | 998,588 | 215,435 |
| plain 100MB 100,000 digits r2l3 | 100,256 | 224,276 |
| plain 100MB 100,000 digits single | 100,256 | 245,008 |
| plain 100MB 100,000 digits whole | 100,256 | 248,634 |
| SuperBPE 100MB t80k upstream 100,000 | 100,222 | 257,483 |
| SuperBPE 100MB t80k upstream 100,000 ≤32B | 99,583 | 259,292 |
| SuperBPE 100MB t80k upstream 100,000 ≤64B | 100,110 | 261,266 |
| SuperBPE 100MB t80k marks 100,000 | 100,221 | 263,453 |
| SuperBPE 100MB t80k marks 100,000 ≤32B | 99,565 | 267,372 |
| SuperBPE 100MB t80k marks 100,000 ≤64B | 100,102 | 268,800 |
| SuperBPE 100MB t80k names 100,000 | 100,223 | 260,126 |
| SuperBPE 100MB t80k names 100,000 ≤32B | 100,221 | 264,099 |
| SuperBPE 100MB t80k names 100,000 ≤64B | 100,223 | 254,093 |
| SuperBPE 100MB t80k names 200,000 | 200,181 | 234,673 |
| SuperBPE 100MB t80k names 200,000 ≤32B | 200,181 | 236,497 |
| SuperBPE 100MB t80k names 200,000 ≤64B | 200,181 | 239,393 |
| SuperBPE 100MB t80k names 500,000 | 500,118 | 207,414 |
| SuperBPE 100MB t80k names 500,000 ≤32B | 500,108 | 210,183 |
| SuperBPE 100MB t80k names 500,000 ≤64B | 500,117 | 209,058 |
| SuperBPE 100MB t80k names 1,000,000 | 1,000,036 | 188,975 |
| SuperBPE 100MB t80k names 1,000,000 ≤32B | 949,464 | 193,799 |
| SuperBPE 100MB t80k names 1,000,000 ≤64B | 994,113 | 184,094 |
| SuperBPE 1GB t80k names 100,000 | 100,211 | 241,192 |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 248,829 |
| SuperBPE 1GB t80k names 100,000 ≤64B | 100,211 | 254,990 |
| SuperBPE 1GB t80k names 127,745 | 127,935 | 237,898 |
| SuperBPE 1GB t80k names 127,745 ≤32B | 127,934 | 243,538 |
| SuperBPE 1GB t80k names 127,745 ≤64B | 127,935 | 242,461 |
| SuperBPE 1GB t80k names 130,816 | 131,004 | 241,860 |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 240,803 |
| SuperBPE 1GB t80k names 130,816 ≤64B | 131,004 | 244,463 |
| SuperBPE 1GB t80k names 199,749 | 199,911 | 222,605 |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 228,012 |
| SuperBPE 1GB t80k names 199,749 ≤64B | 199,911 | 226,250 |
| SuperBPE 1GB t80k names 200,000 | 200,162 | 231,906 |
| SuperBPE 1GB t80k names 200,000 ≤32B | 200,161 | 230,564 |
| SuperBPE 1GB t80k names 200,000 ≤64B | 200,162 | 235,104 |
| SuperBPE 1GB t80k names 500,000 | 500,049 | 200,648 |
| SuperBPE 1GB t80k names 500,000 ≤32B | 500,047 | 204,938 |
| SuperBPE 1GB t80k names 500,000 ≤64B | 500,048 | 198,332 |
| SuperBPE 1GB t80k names 1,000,000 | 999,926 | 177,256 |
| SuperBPE 1GB t80k names 1,000,000 ≤32B | 962,539 | 180,446 |
| SuperBPE 1GB t80k names 1,000,000 ≤64B | 995,795 | 174,783 |
| SuperBPE 1GB t180k names 200,000 | 200,224 | 223,195 |
| SuperBPE 1GB t180k names 200,000 ≤32B | 198,467 | 214,437 |
| SuperBPE 1GB t180k names 200,000 ≤64B | 199,981 | 205,946 |

## Task 4: published lists against ours at the same size

![matched](design_units_matched.png)

| Published list | Ids | Its mean bytes/token | Ours: plain 1 GB ≤32B | Ours: SuperBPE 1 GB ≤32B |
|---|---:|---:|---:|---:|
| Sarvam-1 | 68,096 | 5.240 | 5.703 (68,096 ids) | – |
| o200k first 100k | 100,256 | 4.848 | 6.048 (100,256 ids) | 6.490 (100,210 ids) |
| SuperBPE 128k (released) | 128,001 | 3.853 | 6.251 (128,001 ids) | 6.728 (127,934 ids) |
| p1536 (frozen) | 131,072 | 5.835 | 6.269 (131,072 ids) | 6.755 (131,003 ids) |
| o200k_base | 200,019 | 5.329 | 6.600 (200,005 ids) | 7.210 (199,910 ids) |
| UW OLMo2 SuperBPE t180k | 200,005 | 3.931 | 6.600 (200,005 ids) | 7.210 (199,910 ids) |

## Task 00: scoring cost and unseen units (for the shared table with Team 4, #924)

Same definitions as #924, on sample v0 held-out text (12 brief domains, pooled). **Times fewer tokens** = p1536 tokens / the list's tokens. **Logits per byte** = ids × tokens per byte, relative to p1536: the cost of scoring every position against the full list. **Unseen units:** share of held-out tokens whose id never occurs in the list's own training text. Every list here is lossless on all 14,459 held-out docs (decode(encode(x)) == x).

| Unit list | Ids | Times fewer tokens than p1536 | Logits per byte vs p1536 | Unseen units | Names kept whole |
|---|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 1.00x | 1.00x | 0.6109% | 0.0% |
| plain 1GB 100,000 ≤32B | 100,256 | 1.02x | 0.75x | 0.0000% | 0.0% |
| plain 1GB 127,745 ≤32B | 128,001 | 1.03x | 0.95x | 0.0000% | 0.0% |
| plain 1GB 130,816 ≤32B | 131,072 | 1.03x | 0.97x | 0.0000% | 0.0% |
| plain 1GB 199,749 ≤32B | 200,005 | 1.06x | 1.44x | 0.0001% | 0.0% |
| plain 1GB 1,000,000 ≤32B | 959,323 | 1.11x | 6.61x | 0.0078% | 0.0% |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 1.18x | 0.65x | 0.0001% | 14.6% |
| SuperBPE 1GB t80k names 127,745 ≤32B | 127,934 | 1.22x | 0.80x | 0.0001% | 20.4% |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 1.22x | 0.82x | 0.0001% | 20.6% |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 1.29x | 1.19x | 0.0004% | 25.3% |
| SuperBPE 1GB t80k names 200,000 ≤32B | 200,161 | 1.29x | 1.19x | 0.0004% | 25.3% |
| SuperBPE 1GB t80k names 500,000 ≤32B | 500,047 | 1.41x | 2.71x | 0.0025% | 31.6% |
| SuperBPE 1GB t80k names 1,000,000 ≤32B | 962,539 | 1.48x | 4.95x | 0.0085% | 34.5% |
| SuperBPE 1GB t180k names 200,000 ≤32B | 198,467 | 1.25x | 1.21x | 0.0002% | 16.5% |

## Published lists

| Unit list | Source | sha256 of the file |
|---|---|---|
| Sarvam-1 | tokenizer.json @ `e9607337286d` | `bb5115a36ddb956a…` |
| SuperBPE 128k (released) | tokenizer.json @ `fdccc3c5d682` | `669e1f163c577f71…` |
| UW OLMo2 SuperBPE t80k | tokenizer.json @ `aee0ef4c2415` | `0a9b5dda03c25cd1…` |
| UW OLMo2 SuperBPE t180k | tokenizer.json @ `695ddc45fcb4` | `c59b266e1dc9a768…` |
| UW OLMo2 SuperBPE t180k first 1k | tokenizer.json @ `695ddc45fcb4` | `c59b266e1dc9a768…` |
| UW OLMo2 SuperBPE t180k first 10k | tokenizer.json @ `695ddc45fcb4` | `c59b266e1dc9a768…` |
| UW OLMo2 SuperBPE t180k first 100k | tokenizer.json @ `695ddc45fcb4` | `c59b266e1dc9a768…` |

## All unit lists, bytes per token

| Unit list | Ids | English web | Science PDFs | Math | Python | C++ | JS/TS | Notebooks | Hindi | Marathi | Tamil | Bengali | Sanskrit | **Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 4.70 | 4.23 | 3.69 | 3.95 | 3.40 | 3.86 | 3.72 | 8.44 | 9.49 | 10.16 | 8.35 | 6.04 | **5.84** |
| o200k_base | 200,019 | 4.75 | 4.29 | 3.81 | 4.04 | 3.54 | 4.02 | 3.79 | 7.97 | 7.19 | 7.67 | 7.27 | 5.60 | **5.33** |
| o200k first 1k | 1,256 | 2.34 | 2.19 | 2.06 | 2.10 | 1.91 | 2.16 | 1.93 | 2.27 | 2.28 | 1.69 | 2.01 | 2.20 | **2.10** |
| o200k first 10k | 10,256 | 3.54 | 3.17 | 2.92 | 3.04 | 2.77 | 3.19 | 2.78 | 4.13 | 3.76 | 3.47 | 3.39 | 3.50 | **3.30** |
| o200k first 100k | 100,256 | 4.58 | 4.13 | 3.69 | 3.90 | 3.43 | 3.92 | 3.63 | 6.96 | 6.19 | 6.44 | 6.13 | 5.18 | **4.85** |
| Sarvam-1 | 68,096 | 3.90 | 3.36 | 2.92 | 2.68 | 2.49 | 2.64 | 2.50 | 8.89 | 9.35 | 10.24 | 8.28 | 5.64 | **5.24** |
| SuperBPE 128k (released) | 128,001 | 6.42 | 5.25 | 4.59 | 3.88 | 3.46 | 3.94 | 3.77 | 3.35 | 3.36 | 2.49 | 2.34 | 3.39 | **3.85** |
| UW OLMo2 SuperBPE t80k | 200,005 | 6.99 | 5.71 | 4.99 | 4.28 | 3.74 | 4.38 | 4.08 | 3.38 | 3.41 | 2.66 | 2.46 | 3.40 | **4.12** |
| UW OLMo2 SuperBPE t180k | 200,005 | 6.41 | 5.39 | 4.67 | 3.91 | 3.50 | 4.03 | 3.75 | 3.38 | 3.19 | 2.96 | 2.84 | 3.16 | **3.93** |
| UW OLMo2 SuperBPE t180k first 1k | 1,248 | 2.62 | 2.29 | 2.16 | 1.88 | 1.63 | 1.81 | 1.80 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **1.60** |
| UW OLMo2 SuperBPE t180k first 10k | 10,248 | 3.87 | 3.37 | 2.99 | 2.54 | 2.25 | 2.55 | 2.43 | 1.62 | 1.58 | 1.01 | 1.34 | 1.55 | **2.26** |
| UW OLMo2 SuperBPE t180k first 100k | 100,248 | 4.62 | 4.13 | 3.66 | 3.22 | 2.88 | 3.31 | 3.09 | 3.08 | 3.03 | 2.54 | 2.28 | 2.98 | **3.23** |
| plain 10MB 1,000 | 1,256 | 2.34 | 2.17 | 2.08 | 2.15 | 1.92 | 2.13 | 1.97 | 3.68 | 3.51 | 2.82 | 2.68 | 3.28 | **2.56** |
| plain 10MB 10,000 | 10,256 | 3.54 | 3.17 | 2.98 | 3.13 | 2.79 | 3.17 | 2.93 | 5.88 | 5.45 | 5.37 | 4.64 | 4.67 | **3.98** |
| plain 10MB 100,000 | 100,256 | 4.52 | 4.03 | 3.63 | 3.85 | 3.37 | 3.84 | 3.67 | 8.79 | 8.91 | 9.19 | 7.75 | 6.52 | **5.67** |
| plain 10MB 100,000 ≤32B | 100,256 | 4.52 | 4.03 | 3.63 | 3.85 | 3.36 | 3.84 | 3.67 | 8.78 | 8.91 | 9.15 | 7.75 | 6.52 | **5.67** |
| plain 10MB 100,000 ≤64B | 100,256 | 4.52 | 4.03 | 3.63 | 3.85 | 3.37 | 3.84 | 3.67 | 8.79 | 8.91 | 9.19 | 7.75 | 6.52 | **5.67** |
| plain 100MB 1,000 | 1,256 | 2.32 | 2.16 | 2.07 | 2.16 | 1.94 | 2.15 | 1.98 | 3.55 | 3.40 | 2.63 | 2.71 | 3.28 | **2.53** |
| plain 100MB 10,000 | 10,256 | 3.55 | 3.19 | 3.01 | 3.18 | 2.85 | 3.22 | 2.96 | 5.79 | 5.52 | 5.25 | 4.79 | 4.80 | **4.01** |
| plain 100MB 100,000 | 100,256 | 4.60 | 4.13 | 3.74 | 3.96 | 3.46 | 3.93 | 3.77 | 9.03 | 9.49 | 9.51 | 8.55 | 7.14 | **5.94** |
| plain 100MB 100,000 ≤32B | 100,256 | 4.60 | 4.13 | 3.74 | 3.96 | 3.46 | 3.92 | 3.77 | 9.02 | 9.47 | 9.47 | 8.54 | 7.14 | **5.93** |
| plain 100MB 100,000 ≤64B | 100,256 | 4.60 | 4.13 | 3.74 | 3.96 | 3.46 | 3.93 | 3.77 | 9.03 | 9.49 | 9.52 | 8.56 | 7.14 | **5.94** |
| plain 1GB 1,000 | 1,256 | 2.30 | 2.15 | 2.07 | 2.16 | 1.94 | 2.15 | 1.98 | 3.58 | 3.42 | 2.77 | 2.64 | 3.25 | **2.53** |
| plain 1GB 1,000 ≤32B | 1,256 | 2.30 | 2.15 | 2.07 | 2.16 | 1.94 | 2.15 | 1.98 | 3.58 | 3.42 | 2.77 | 2.64 | 3.25 | **2.53** |
| plain 1GB 1,000 ≤64B | 1,256 | 2.30 | 2.15 | 2.07 | 2.16 | 1.94 | 2.15 | 1.98 | 3.58 | 3.42 | 2.77 | 2.64 | 3.25 | **2.53** |
| plain 1GB 10,000 | 10,256 | 3.54 | 3.19 | 3.04 | 3.18 | 2.85 | 3.22 | 2.96 | 5.87 | 5.59 | 5.42 | 4.66 | 5.07 | **4.05** |
| plain 1GB 10,000 ≤32B | 10,256 | 3.55 | 3.19 | 3.04 | 3.18 | 2.85 | 3.22 | 2.96 | 5.87 | 5.59 | 5.42 | 4.66 | 5.07 | **4.05** |
| plain 1GB 10,000 ≤64B | 10,256 | 3.54 | 3.19 | 3.04 | 3.18 | 2.85 | 3.22 | 2.96 | 5.87 | 5.59 | 5.42 | 4.66 | 5.07 | **4.05** |
| plain 1GB 67,840 | 68,096 | 4.49 | 4.05 | 3.76 | 3.90 | 3.42 | 3.88 | 3.70 | 8.66 | 8.88 | 8.97 | 7.69 | 7.07 | **5.71** |
| plain 1GB 67,840 ≤32B | 68,096 | 4.50 | 4.04 | 3.76 | 3.90 | 3.41 | 3.88 | 3.70 | 8.65 | 8.88 | 8.96 | 7.69 | 7.07 | **5.70** |
| plain 1GB 67,840 ≤64B | 68,096 | 4.49 | 4.05 | 3.76 | 3.90 | 3.42 | 3.88 | 3.70 | 8.66 | 8.88 | 8.97 | 7.69 | 7.07 | **5.71** |
| plain 1GB 100,000 | 100,256 | 4.62 | 4.16 | 3.84 | 4.00 | 3.49 | 3.95 | 3.79 | 9.19 | 9.69 | 9.91 | 8.49 | 7.54 | **6.06** |
| plain 1GB 100,000 ≤32B | 100,256 | 4.62 | 4.16 | 3.84 | 4.00 | 3.48 | 3.95 | 3.79 | 9.18 | 9.68 | 9.86 | 8.49 | 7.55 | **6.05** |
| plain 1GB 100,000 ≤64B | 100,256 | 4.62 | 4.16 | 3.84 | 4.00 | 3.48 | 3.95 | 3.79 | 9.19 | 9.69 | 9.91 | 8.49 | 7.54 | **6.06** |
| plain 1GB 127,745 | 128,001 | 4.69 | 4.22 | 3.88 | 4.05 | 3.53 | 3.99 | 3.84 | 9.47 | 10.15 | 10.51 | 8.99 | 7.83 | **6.26** |
| plain 1GB 127,745 ≤32B | 128,001 | 4.69 | 4.22 | 3.88 | 4.05 | 3.52 | 3.99 | 3.84 | 9.45 | 10.13 | 10.43 | 8.98 | 7.83 | **6.25** |
| plain 1GB 127,745 ≤64B | 128,001 | 4.69 | 4.22 | 3.88 | 4.05 | 3.52 | 3.99 | 3.84 | 9.47 | 10.15 | 10.52 | 8.99 | 7.83 | **6.26** |
| plain 1GB 130,816 | 131,072 | 4.69 | 4.23 | 3.88 | 4.06 | 3.53 | 3.99 | 3.85 | 9.49 | 10.19 | 10.56 | 9.04 | 7.86 | **6.28** |
| plain 1GB 130,816 ≤32B | 131,072 | 4.69 | 4.23 | 3.88 | 4.05 | 3.52 | 3.99 | 3.85 | 9.48 | 10.16 | 10.48 | 9.03 | 7.86 | **6.27** |
| plain 1GB 130,816 ≤64B | 131,072 | 4.69 | 4.23 | 3.88 | 4.06 | 3.53 | 3.99 | 3.85 | 9.50 | 10.19 | 10.56 | 9.04 | 7.86 | **6.28** |
| plain 1GB 199,749 | 200,005 | 4.78 | 4.32 | 3.94 | 4.13 | 3.59 | 4.05 | 3.92 | 9.91 | 10.93 | 11.60 | 9.88 | 8.42 | **6.62** |
| plain 1GB 199,749 ≤32B | 200,005 | 4.79 | 4.32 | 3.94 | 4.13 | 3.58 | 4.05 | 3.92 | 9.89 | 10.88 | 11.41 | 9.86 | 8.43 | **6.60** |
| plain 1GB 199,749 ≤64B | 200,005 | 4.78 | 4.32 | 3.94 | 4.13 | 3.59 | 4.05 | 3.92 | 9.91 | 10.93 | 11.60 | 9.89 | 8.42 | **6.62** |
| plain 1GB 1,000,000 | 1,000,256 | 4.96 | 4.51 | 4.04 | 4.28 | 3.72 | 4.16 | 4.06 | 10.77 | 13.24 | 15.06 | 12.25 | 10.64 | **7.64** |
| plain 1GB 1,000,000 ≤32B | 959,323 | 4.96 | 4.50 | 4.04 | 4.28 | 3.71 | 4.15 | 4.06 | 10.71 | 12.98 | 14.10 | 12.11 | 10.60 | **7.52** |
| plain 1GB 1,000,000 ≤64B | 998,588 | 4.96 | 4.51 | 4.04 | 4.28 | 3.71 | 4.16 | 4.06 | 10.77 | 13.24 | 15.06 | 12.25 | 10.64 | **7.64** |
| plain 100MB 100,000 digits r2l3 | 100,256 | 4.60 | 4.13 | 3.74 | 3.96 | 3.46 | 3.93 | 3.77 | 9.03 | 9.48 | 9.51 | 8.55 | 7.14 | **5.94** |
| plain 100MB 100,000 digits single | 100,256 | 4.52 | 3.94 | 3.56 | 3.88 | 3.40 | 3.75 | 3.67 | 8.89 | 9.43 | 9.37 | 8.51 | 7.17 | **5.84** |
| plain 100MB 100,000 digits whole | 100,256 | 4.61 | 4.15 | 3.75 | 3.96 | 3.46 | 3.92 | 3.77 | 9.06 | 9.49 | 9.54 | 8.55 | 7.15 | **5.95** |
| SuperBPE 100MB t80k upstream 100,000 | 100,222 | 5.65 | 4.89 | 4.45 | 4.41 | 3.89 | 4.47 | 4.45 | 8.89 | 8.70 | 8.96 | 7.82 | 6.97 | **6.13** |
| SuperBPE 100MB t80k upstream 100,000 ≤32B | 99,583 | 5.65 | 4.88 | 4.45 | 4.39 | 3.87 | 4.47 | 4.43 | 8.87 | 8.69 | 8.94 | 7.81 | 6.97 | **6.12** |
| SuperBPE 100MB t80k upstream 100,000 ≤64B | 100,110 | 5.65 | 4.89 | 4.45 | 4.40 | 3.88 | 4.47 | 4.44 | 8.89 | 8.70 | 8.96 | 7.82 | 6.97 | **6.13** |
| SuperBPE 100MB t80k marks 100,000 | 100,221 | 5.66 | 4.89 | 4.45 | 4.41 | 3.89 | 4.48 | 4.45 | 9.94 | 9.43 | 9.29 | 8.35 | 7.09 | **6.36** |
| SuperBPE 100MB t80k marks 100,000 ≤32B | 99,565 | 5.66 | 4.88 | 4.45 | 4.40 | 3.87 | 4.47 | 4.43 | 9.91 | 9.41 | 9.27 | 8.34 | 7.09 | **6.35** |
| SuperBPE 100MB t80k marks 100,000 ≤64B | 100,102 | 5.66 | 4.89 | 4.45 | 4.41 | 3.89 | 4.47 | 4.45 | 9.94 | 9.43 | 9.29 | 8.35 | 7.09 | **6.36** |
| SuperBPE 100MB t80k names 100,000 | 100,223 | 5.65 | 4.89 | 4.45 | 4.42 | 3.90 | 4.48 | 4.45 | 9.93 | 9.42 | 9.29 | 8.35 | 7.09 | **6.36** |
| SuperBPE 100MB t80k names 100,000 ≤32B | 100,221 | 5.66 | 4.89 | 4.46 | 4.41 | 3.89 | 4.47 | 4.44 | 9.91 | 9.41 | 9.27 | 8.34 | 7.09 | **6.35** |
| SuperBPE 100MB t80k names 100,000 ≤64B | 100,223 | 5.65 | 4.89 | 4.46 | 4.42 | 3.90 | 4.48 | 4.45 | 9.93 | 9.42 | 9.29 | 8.35 | 7.09 | **6.36** |
| SuperBPE 100MB t80k names 200,000 | 200,181 | 6.22 | 5.30 | 4.82 | 4.72 | 4.13 | 4.78 | 4.87 | 11.25 | 10.50 | 10.45 | 9.40 | 7.71 | **7.01** |
| SuperBPE 100MB t80k names 200,000 ≤32B | 200,181 | 6.23 | 5.30 | 4.82 | 4.71 | 4.11 | 4.78 | 4.85 | 11.19 | 10.48 | 10.41 | 9.41 | 7.74 | **7.00** |
| SuperBPE 100MB t80k names 200,000 ≤64B | 200,181 | 6.22 | 5.30 | 4.82 | 4.71 | 4.12 | 4.78 | 4.87 | 11.25 | 10.50 | 10.45 | 9.41 | 7.72 | **7.01** |
| SuperBPE 100MB t80k names 500,000 | 500,118 | 6.83 | 5.73 | 5.18 | 5.01 | 4.37 | 5.08 | 5.29 | 12.76 | 11.99 | 12.16 | 10.85 | 8.56 | **7.82** |
| SuperBPE 100MB t80k names 500,000 ≤32B | 500,108 | 6.85 | 5.74 | 5.18 | 5.01 | 4.35 | 5.09 | 5.26 | 12.57 | 11.87 | 11.97 | 10.82 | 8.61 | **7.78** |
| SuperBPE 100MB t80k names 500,000 ≤64B | 500,117 | 6.83 | 5.74 | 5.18 | 5.01 | 4.36 | 5.09 | 5.28 | 12.76 | 11.99 | 12.16 | 10.85 | 8.57 | **7.82** |
| SuperBPE 100MB t80k names 1,000,000 | 1,000,036 | 7.22 | 6.02 | 5.41 | 5.19 | 4.49 | 5.26 | 5.53 | 13.73 | 12.98 | 13.23 | 11.78 | 9.12 | **8.33** |
| SuperBPE 100MB t80k names 1,000,000 ≤32B | 949,464 | 7.22 | 6.01 | 5.40 | 5.17 | 4.46 | 5.24 | 5.48 | 13.33 | 12.68 | 12.81 | 11.62 | 9.11 | **8.21** |
| SuperBPE 100MB t80k names 1,000,000 ≤64B | 994,113 | 7.22 | 6.02 | 5.41 | 5.19 | 4.48 | 5.26 | 5.52 | 13.73 | 12.96 | 13.23 | 11.77 | 9.12 | **8.33** |
| SuperBPE 1GB t80k names 100,000 | 100,211 | 5.71 | 4.96 | 4.61 | 4.49 | 3.95 | 4.55 | 4.52 | 10.22 | 9.60 | 9.69 | 8.25 | 7.46 | **6.50** |
| SuperBPE 1GB t80k names 100,000 ≤32B | 100,210 | 5.72 | 4.96 | 4.61 | 4.48 | 3.94 | 4.54 | 4.51 | 10.19 | 9.59 | 9.66 | 8.24 | 7.46 | **6.49** |
| SuperBPE 1GB t80k names 100,000 ≤64B | 100,211 | 5.71 | 4.96 | 4.61 | 4.48 | 3.95 | 4.55 | 4.51 | 10.22 | 9.60 | 9.69 | 8.25 | 7.46 | **6.50** |
| SuperBPE 1GB t80k names 127,745 | 127,935 | 5.95 | 5.14 | 4.79 | 4.62 | 4.06 | 4.68 | 4.71 | 10.73 | 9.93 | 10.09 | 8.53 | 7.68 | **6.74** |
| SuperBPE 1GB t80k names 127,745 ≤32B | 127,934 | 5.96 | 5.14 | 4.79 | 4.61 | 4.04 | 4.68 | 4.69 | 10.67 | 9.91 | 10.06 | 8.52 | 7.68 | **6.73** |
| SuperBPE 1GB t80k names 127,745 ≤64B | 127,935 | 5.96 | 5.14 | 4.79 | 4.61 | 4.05 | 4.68 | 4.70 | 10.73 | 9.93 | 10.09 | 8.53 | 7.68 | **6.74** |
| SuperBPE 1GB t80k names 130,816 | 131,004 | 5.97 | 5.15 | 4.80 | 4.63 | 4.07 | 4.69 | 4.72 | 10.78 | 9.97 | 10.15 | 8.57 | 7.70 | **6.77** |
| SuperBPE 1GB t80k names 130,816 ≤32B | 131,003 | 5.98 | 5.15 | 4.80 | 4.62 | 4.05 | 4.69 | 4.70 | 10.71 | 9.95 | 10.12 | 8.57 | 7.71 | **6.75** |
| SuperBPE 1GB t80k names 130,816 ≤64B | 131,004 | 5.98 | 5.15 | 4.80 | 4.62 | 4.06 | 4.69 | 4.72 | 10.78 | 9.97 | 10.15 | 8.57 | 7.70 | **6.77** |
| SuperBPE 1GB t80k names 199,749 | 199,911 | 6.32 | 5.40 | 5.01 | 4.81 | 4.21 | 4.88 | 4.97 | 11.67 | 10.84 | 11.14 | 9.42 | 8.17 | **7.24** |
| SuperBPE 1GB t80k names 199,749 ≤32B | 199,910 | 6.33 | 5.40 | 5.01 | 4.80 | 4.18 | 4.88 | 4.95 | 11.55 | 10.79 | 11.05 | 9.40 | 8.18 | **7.21** |
| SuperBPE 1GB t80k names 199,749 ≤64B | 199,911 | 6.32 | 5.40 | 5.01 | 4.81 | 4.20 | 4.88 | 4.97 | 11.67 | 10.84 | 11.14 | 9.43 | 8.17 | **7.24** |
| SuperBPE 1GB t80k names 200,000 | 200,162 | 6.32 | 5.40 | 5.01 | 4.81 | 4.21 | 4.88 | 4.97 | 11.67 | 10.84 | 11.14 | 9.43 | 8.17 | **7.24** |
| SuperBPE 1GB t80k names 200,000 ≤32B | 200,161 | 6.33 | 5.40 | 5.01 | 4.80 | 4.18 | 4.88 | 4.95 | 11.55 | 10.79 | 11.05 | 9.41 | 8.19 | **7.21** |
| SuperBPE 1GB t80k names 200,000 ≤64B | 200,162 | 6.32 | 5.40 | 5.01 | 4.81 | 4.20 | 4.88 | 4.97 | 11.67 | 10.84 | 11.14 | 9.43 | 8.17 | **7.24** |
| SuperBPE 1GB t80k names 500,000 | 500,049 | 7.00 | 5.92 | 5.45 | 5.18 | 4.48 | 5.21 | 5.45 | 13.38 | 12.60 | 13.19 | 11.10 | 9.22 | **8.18** |
| SuperBPE 1GB t80k names 500,000 ≤32B | 500,047 | 7.02 | 5.92 | 5.45 | 5.16 | 4.46 | 5.21 | 5.42 | 13.06 | 12.40 | 12.83 | 11.05 | 9.26 | **8.10** |
| SuperBPE 1GB t80k names 500,000 ≤64B | 500,048 | 7.00 | 5.92 | 5.45 | 5.17 | 4.47 | 5.21 | 5.45 | 13.37 | 12.59 | 13.19 | 11.10 | 9.22 | **8.18** |
| SuperBPE 1GB t80k names 1,000,000 | 999,926 | 7.47 | 6.25 | 5.74 | 5.41 | 4.66 | 5.42 | 5.78 | 14.52 | 13.87 | 14.62 | 12.32 | 9.97 | **8.84** |
| SuperBPE 1GB t80k names 1,000,000 ≤32B | 962,539 | 7.47 | 6.24 | 5.72 | 5.38 | 4.63 | 5.40 | 5.72 | 13.96 | 13.45 | 13.92 | 12.12 | 9.96 | **8.66** |
| SuperBPE 1GB t80k names 1,000,000 ≤64B | 995,795 | 7.47 | 6.25 | 5.73 | 5.40 | 4.65 | 5.41 | 5.77 | 14.51 | 13.85 | 14.62 | 12.32 | 9.97 | **8.83** |
| SuperBPE 1GB t180k names 200,000 | 200,224 | 6.03 | 5.24 | 4.80 | 4.69 | 4.11 | 4.72 | 4.75 | 11.40 | 11.19 | 11.67 | 9.96 | 8.48 | **7.25** |
| SuperBPE 1GB t180k names 200,000 ≤32B | 198,467 | 6.03 | 5.23 | 4.79 | 4.67 | 4.09 | 4.71 | 4.72 | 11.32 | 11.13 | 11.49 | 9.92 | 8.48 | **7.22** |
| SuperBPE 1GB t180k names 200,000 ≤64B | 199,981 | 6.03 | 5.24 | 4.80 | 4.69 | 4.11 | 4.72 | 4.74 | 11.40 | 11.19 | 11.67 | 9.96 | 8.48 | **7.25** |
