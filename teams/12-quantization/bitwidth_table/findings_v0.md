# Per bit-width table v0: what the three Macs show (29 Nov)

`table.md` is built from the three row files on main (16 GB M5 #957, 32 GB M6 #928, 64 GB M3 Max #942) with `python build_table.py --rows rows/*.csv --out table.md --strict` (exit 0: every model and format has one sha256 on all three Macs). The quality columns wait for the dry run 2 job. Our model's rows are the random stand-in in dry run 2's shape (`dryrun2-F05-24273cd9`), so its memory is exact for that shape and its speed is a wiring check, not the trained model's. Its G5 checkpoint has 176M parameters (176,398,881, as `make_random_checkpoint.py` reports). The bf16 GGUF is 606 MB, about 300M weights at 2 bytes, because the export writes the input embedding and the output layer as full tables of 131,072 x 512 (`docs/exotic_heads_and_export_checks.md`, #884).

## Where the 16 GB limit is (design task 7)

Memory depends on the file, the build and the context, not the Mac, so `table.md` checks every file against every Mac's GPU working-set limit (16 GB M5: 12,713 MB; 32 GB: 26,801 MB; 64 GB: 55,663 MB).

| Model | First format that fits 16 GB, with 8,192 tokens in the cache | Memory (MB) |
|---|---|---:|
| dry run 2 stand-in (176M checkpoint parameters, 606 MB bf16 file) | every format, bf16 included | 929.4 at bf16 |
| Llama-3.2-1B, 3B | every format, bf16 included | 3,060.5 and 7,720.7 at bf16 |
| Llama-3.1-8B | Q8_0 (bf16 needs 17,518.1) | 9,991.2 |

So the 16 GB line falls between 3B and 8B at bf16. With Q8_0 an 8B model fits, with 2.7 GB to spare under the limit. The limit is the GPU working set Metal reports, and other apps share it. The 8B files were measured on the 32 GB Mac only.

## Where the memory-bound limit is

To check whether generation is memory-bound, multiply generation tokens/s by the weight bytes. If every token reads every weight, that product is the memory bandwidth used, and it stays the same across bit widths.

| Model (Mac) | Weights x generation tokens/s, bf16 to Q4_K_M (GB/s) | Generation tokens/s, bf16 to Q4_K_M |
|---|---|---|
| Llama-3.1-8B (32 GB) | 161, 154, 152, 147, 146 | 10.0, 18.0, 22.7, 25.1, 29.0 |
| Llama-3.2-3B (32 GB) | 150, 127, 136, 136, 133 | 23.3, 37.1, 49.9, 56.7, 63.4 |
| dry run 2 stand-in (32 GB) | 346, 282, 247, 212, 194 | 577, 886, 940, 901, 924 |
| dry run 2 stand-in (16 GB) | 290, 204, 180, 151, 141 | 484, 640, 687, 644, 671 |

- The dense Llama models are memory-bound. The product stays near 150 GB/s at every bit width, so tokens/s goes up roughly as the file gets smaller: 2.9 times from bf16 to Q4_K_M on the 8B.
- Our model's shape is not memory-bound, from Q8_0 down. Generation varies by about 7 percent from Q8_0 to Q4_K_M on each Mac (7.4 on the 16 GB Mac), and the product falls as the file shrinks. So the time per token is not set by the size of the file. Fewer bits make the file smaller, but they do not make our model faster.
- For our model the memory at 8k is mostly the compute buffers (294.7 MB), not the KV cache (34.6 MB, 4.19 MB per 1k tokens). The large vocabulary (131,072) makes the logits buffer big. At bf16 the weights are 600.1 MB.

## What this means for the bit-width choice

On the dry run 2 shape, every format fits every Mac by a wide margin, and Q4_K_M is no faster than Q8_0. So going below Q8_0 buys only file size, about 34% (325 MB to 215 MB), while proposal v2's wide pass showed Q4_K_M losing MMLU on all four public models. This supports Q8_0 as the default. The trained model's quality columns are still open.

## Things to check

- The 16 GB bf16 row of our stand-in generates more slowly at 8k (377 tok/s) than the other formats on the same Mac (513 to 551). Soma saw the same on the 64 GB Mac when bf16 ran first, and it went away when bf16 ran last. Shubham, could you measure bf16 again, last?
- Speed rows are one sitting on one machine each. Differences under about 10% between formats on the same Mac are within run-to-run noise (README, "What I ran").
- The Llama files were converted by one contributor. Sourav found the converter writes the download folder name into the metadata (96 bytes, a different sha256), so the other Macs should use those same files, not convert their own.
