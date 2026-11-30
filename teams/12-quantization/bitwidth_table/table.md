# Size, memory, speed and quality per bit-width

## Quality loss against bf16

Not yet: the dry run 2 job has not run.

## Speed and memory per Mac

| Model | Bits | Format | bpw | Size (MB) | Mac | Prompt tok/s (512) | Gen tok/s (128) | Gen tok/s at 8192 | Memory at 8192: weights + KV + compute = total (MB) | KV per 1k tokens (MB) | GPU limit (MB) | Fits | Who |
|---|---:|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|---|
| dryrun2-F05-24273cd9 | 16 | bf16 | 16.0 | 606.0 | Apple M5 16 GB | 45323.5 | 483.8 | 377.2 | 600.1 + 34.6 + 294.7 = 929.4 | 4.19 | 12713.1 | yes | s9k96 |
| dryrun2-F05-24273cd9 | 16 | bf16 | 16.0 | 606.0 | Apple M6 32 GB | 58218.0 | 576.8 | 507.0 | 600.1 + 34.6 + 294.7 = 929.4 | 4.19 | 26800.6 | yes | sourav-dhar |
| dryrun2-F05-24273cd9 | 16 | bf16 | 16.0 | 606.0 | Apple M3 Max 64 GB | 57633.8 | 739.7 | 619.4 | 600.1 + 34.6 + 294.7 = 929.4 | 4.19 | 55662.8 | yes | SomaKorada07 |
| dryrun2-F05-24273cd9 | 8 | Q8_0 | 8.51 | 324.9 | Apple M5 16 GB | 50067.1 | 639.7 | 527.5 | 318.9 + 34.6 + 294.7 = 648.2 | 4.19 | 12713.1 | yes | s9k96 |
| dryrun2-F05-24273cd9 | 8 | Q8_0 | 8.51 | 324.9 | Apple M6 32 GB | 66868.9 | 885.5 | 712.1 | 318.9 + 34.6 + 294.7 = 648.2 | 4.19 | 26800.6 | yes | sourav-dhar |
| dryrun2-F05-24273cd9 | 8 | Q8_0 | 8.51 | 324.9 | Apple M3 Max 64 GB | 56684.5 | 783.0 | 713.5 | 318.9 + 34.6 + 294.7 = 648.2 | 4.19 | 55662.8 | yes | SomaKorada07 |
| dryrun2-F05-24273cd9 | 6 | Q6_K | 7.0 | 268.5 | Apple M5 16 GB | 46408.9 | 686.8 | 547.1 | 262.6 + 34.6 + 294.7 = 591.8 | 4.19 | 12713.1 | yes | s9k96 |
| dryrun2-F05-24273cd9 | 6 | Q6_K | 7.0 | 268.5 | Apple M6 32 GB | 61780.5 | 939.5 | 762.4 | 262.6 + 34.6 + 294.7 = 591.8 | 4.19 | 26800.6 | yes | sourav-dhar |
| dryrun2-F05-24273cd9 | 6 | Q6_K | 7.0 | 268.5 | Apple M3 Max 64 GB | 57319.9 | 771.6 | 735.8 | 262.6 + 34.6 + 294.7 = 591.8 | 4.19 | 55662.8 | yes | SomaKorada07 |
| dryrun2-F05-24273cd9 | 5 | Q5_K_M | 6.27 | 241.2 | Apple M5 16 GB | 45968.4 | 643.6 | 513.0 | 235.2 + 34.6 + 294.7 = 564.5 | 4.19 | 12713.1 | yes | s9k96 |
| dryrun2-F05-24273cd9 | 5 | Q5_K_M | 6.27 | 241.2 | Apple M6 32 GB | 59430.5 | 900.6 | 725.6 | 235.2 + 34.6 + 294.7 = 564.5 | 4.19 | 26800.6 | yes | sourav-dhar |
| dryrun2-F05-24273cd9 | 5 | Q5_K_M | 6.27 | 241.2 | Apple M3 Max 64 GB | 53047.3 | 816.2 | 716.0 | 235.2 + 34.6 + 294.7 = 564.5 | 4.19 | 55662.8 | yes | SomaKorada07 |
| dryrun2-F05-24273cd9 | 4 | Q4_K_M | 5.59 | 215.4 | Apple M5 16 GB | 48750.7 | 671.1 | 551.1 | 209.5 + 34.6 + 294.7 = 538.8 | 4.19 | 12713.1 | yes | s9k96 |
| dryrun2-F05-24273cd9 | 4 | Q4_K_M | 5.59 | 215.4 | Apple M6 32 GB | 63746.3 | 923.5 | 762.7 | 209.5 + 34.6 + 294.7 = 538.8 | 4.19 | 26800.6 | yes | sourav-dhar |
| dryrun2-F05-24273cd9 | 4 | Q4_K_M | 5.59 | 215.4 | Apple M3 Max 64 GB | 55377.4 | 790.7 | 742.1 | 209.5 + 34.6 + 294.7 = 538.8 | 4.19 | 55662.8 | yes | SomaKorada07 |
| llama-3.1-8b-instruct | 16 | bf16 | 16.0 | 16068.9 | Apple M6 32 GB | 831.3 | 10.0 | 9.3 | 16063.2 + 1107.3 + 347.6 = 17518.1 | 134.22 | 26800.6 | yes | sourav-dhar |
| llama-3.1-8b-instruct | 8 | Q8_0 | 8.5 | 8540.8 | Apple M6 32 GB | 863.6 | 18.0 | 16.2 | 8536.2 + 1107.3 + 347.6 = 9991.2 | 134.22 | 26800.6 | yes | sourav-dhar |
| llama-3.1-8b-instruct | 6 | Q6_K | 6.69 | 6723.2 | Apple M6 32 GB | 880.0 | 22.7 | 19.3 | 6710.9 + 1107.3 + 347.6 = 8165.8 | 134.22 | 26800.6 | yes | sourav-dhar |
| llama-3.1-8b-instruct | 5 | Q5_K_M | 5.83 | 5860.2 | Apple M6 32 GB | 829.9 | 25.1 | 21.5 | 5851.9 + 1107.3 + 347.6 = 7306.8 | 134.22 | 26800.6 | yes | sourav-dhar |
| llama-3.1-8b-instruct | 4 | Q4_K_M | 5.02 | 5048.0 | Apple M6 32 GB | 851.3 | 29.0 | 23.9 | 5035.8 + 1107.3 + 347.6 = 6490.8 | 134.22 | 26800.6 | yes | sourav-dhar |
| llama-3.2-1b-instruct | 16 | bf16 | 16.0 | 2479.6 | Apple M6 32 GB | 5864.2 | 58.1 | 33.4 | 2469.6 + 276.8 + 314.1 = 3060.5 | 33.55 | 26800.6 | yes | sourav-dhar |
| llama-3.2-1b-instruct | 8 | Q8_0 | 8.5 | 1321.1 | Apple M6 32 GB | 6251.8 | 88.6 | 89.2 | 1310.0 + 276.8 + 314.1 = 1900.9 | 33.55 | 26800.6 | yes | sourav-dhar |
| llama-3.2-1b-instruct | 6 | Q6_K | 6.98 | 1085.4 | Apple M6 32 GB | 5983.7 | 114.0 | 83.8 | 1073.7 + 276.8 + 314.1 = 1664.6 | 33.55 | 26800.6 | yes | sourav-dhar |
| llama-3.2-1b-instruct | 5 | Q5_K_M | 6.26 | 975.1 | Apple M6 32 GB | 5636.8 | 134.2 | 106.9 | 967.3 + 276.8 + 314.1 = 1558.2 | 33.55 | 26800.6 | yes | sourav-dhar |
| llama-3.2-1b-instruct | 4 | Q4_K_M | 5.59 | 871.3 | Apple M6 32 GB | 5926.0 | 151.7 | 120.4 | 863.5 + 276.8 + 314.1 = 1454.4 | 33.55 | 26800.6 | yes | sourav-dhar |
| llama-3.2-3b-instruct | 16 | bf16 | 16.0 | 6433.7 | Apple M6 32 GB | 2108.3 | 23.3 | 16.4 | 6421.0 + 968.9 + 330.9 = 7720.7 | 117.44 | 26800.6 | yes | sourav-dhar |
| llama-3.2-3b-instruct | 8 | Q8_0 | 8.5 | 3421.9 | Apple M6 32 GB | 2140.2 | 37.1 | 33.3 | 3414.5 + 968.9 + 330.9 = 4714.2 | 117.44 | 26800.6 | yes | sourav-dhar |
| llama-3.2-3b-instruct | 6 | Q6_K | 6.8 | 2739.3 | Apple M6 32 GB | 2014.5 | 49.9 | 38.9 | 2727.3 + 968.9 + 330.9 = 4027.0 | 117.44 | 26800.6 | yes | sourav-dhar |
| llama-3.2-3b-instruct | 5 | Q5_K_M | 6.0 | 2417.6 | Apple M6 32 GB | 2009.8 | 56.7 | 41.9 | 2405.2 + 968.9 + 330.9 = 3704.9 | 117.44 | 26800.6 | yes | sourav-dhar |
| llama-3.2-3b-instruct | 4 | Q4_K_M | 5.25 | 2114.8 | Apple M6 32 GB | 2117.0 | 63.4 | 43.8 | 2104.5 + 968.9 + 330.9 = 3404.3 | 117.44 | 26800.6 | yes | sourav-dhar |

Runtime: llama.cpp b11669 (620d222), Metal, ngl 99. Memory is what llama.cpp allocates with 8192 tokens in the cache, from its own log: the weights, the KV cache and the compute buffers. Fits: the total is at or under the GPU working-set limit Metal reports for that Mac. MB = 10^6 bytes.

## Fits on each Mac

The memory of a file is the same on every Mac, so each file is checked against the GPU working-set limit of every Mac that sent rows (in brackets), measured there or not.

| Model | Format | Memory at 8192 (MB) | 16 GB (12713 MB) | 32 GB (26801 MB) | 64 GB (55663 MB) |
|---|---|---:|---|---|---|
| dryrun2-F05-24273cd9 | bf16 | 929.4 | yes | yes | yes |
| dryrun2-F05-24273cd9 | Q8_0 | 648.2 | yes | yes | yes |
| dryrun2-F05-24273cd9 | Q6_K | 591.8 | yes | yes | yes |
| dryrun2-F05-24273cd9 | Q5_K_M | 564.5 | yes | yes | yes |
| dryrun2-F05-24273cd9 | Q4_K_M | 538.8 | yes | yes | yes |
| llama-3.1-8b-instruct | bf16 | 17518.1 | **no** | yes | yes |
| llama-3.1-8b-instruct | Q8_0 | 9991.2 | yes | yes | yes |
| llama-3.1-8b-instruct | Q6_K | 8165.8 | yes | yes | yes |
| llama-3.1-8b-instruct | Q5_K_M | 7306.8 | yes | yes | yes |
| llama-3.1-8b-instruct | Q4_K_M | 6490.8 | yes | yes | yes |
| llama-3.2-1b-instruct | bf16 | 3060.5 | yes | yes | yes |
| llama-3.2-1b-instruct | Q8_0 | 1900.9 | yes | yes | yes |
| llama-3.2-1b-instruct | Q6_K | 1664.6 | yes | yes | yes |
| llama-3.2-1b-instruct | Q5_K_M | 1558.2 | yes | yes | yes |
| llama-3.2-1b-instruct | Q4_K_M | 1454.4 | yes | yes | yes |
| llama-3.2-3b-instruct | bf16 | 7720.7 | yes | yes | yes |
| llama-3.2-3b-instruct | Q8_0 | 4714.2 | yes | yes | yes |
| llama-3.2-3b-instruct | Q6_K | 4027.0 | yes | yes | yes |
| llama-3.2-3b-instruct | Q5_K_M | 3704.9 | yes | yes | yes |
| llama-3.2-3b-instruct | Q4_K_M | 3404.3 | yes | yes | yes |

## Checks

- Every model and format has one sha256 across all rows.
