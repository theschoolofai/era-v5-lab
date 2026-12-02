# val_bpb: shards

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `..\..\week5\dryrun2\manifest.json` (sha256 `7802ed8cb2a2bab8…`), weights: `random init`
- device cuda, bf16 autocast (as train_week2.py), segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: all
- bytes: docs.parquet n_raw_bytes (the text as stored); tokens: the shards' own; lane checked on every shard; NFC: not checked here (shards hold tokens, not text)
- wall time 3071.5 s, 12,175 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| cadj-commits | code-adjacent | 3,255 | 3,059,752 | 803,041 | 13,377,563.9 | 4.3721 |
| cadj-notebooks | code-adjacent | 674 | 5,991,860 | 1,639,225 | 25,728,903.7 | 4.2940 |
| cadj-stackexchange | code-adjacent | 1,635 | 4,709,851 | 1,215,996 | 18,728,251.6 | 3.9764 |
| code-cpp | code | 2,411 | 21,084,242 | 6,018,902 | 98,732,379.7 | 4.6828 |
| code-go | code | 3,244 | 10,093,527 | 2,997,022 | 49,372,283.6 | 4.8915 |
| code-java | code | 3,376 | 13,725,277 | 3,214,106 | 54,122,936.1 | 3.9433 |
| code-js-ts | code | 4,644 | 12,798,195 | 3,419,812 | 54,477,699.8 | 4.2567 |
| code-python | code | 2,792 | 13,172,528 | 3,435,937 | 52,472,603.1 | 3.9835 |
| code-rust | code | 2,381 | 12,961,740 | 3,404,183 | 54,219,604.8 | 4.1830 |
| en-fineweb-edu | english | 2,893 | 13,571,971 | 2,895,105 | 43,436,635.9 | 3.2005 |
| ind-bn-fw2 | indic | 432 | 2,420,406 | 277,990 | 4,492,886.4 | 1.8563 |
| ind-bn-sangraha-v | indic | 397 | 2,824,415 | 348,334 | 5,615,755.1 | 1.9883 |
| ind-gu-fw2 | indic | 953 | 5,516,316 | 695,813 | 9,523,141.9 | 1.7264 |
| ind-hi-fw2 | indic | 520 | 3,089,787 | 358,566 | 4,183,973.4 | 1.3541 |
| ind-hi-indiccorp | indic | 4,341 | 3,017,738 | 347,583 | 3,998,728.4 | 1.3251 |
| ind-hi-sangraha-s | indic | 323 | 2,087,392 | 258,663 | 2,936,168.6 | 1.4066 |
| ind-hi-sangraha-v | indic | 475 | 2,404,372 | 281,895 | 3,265,402.4 | 1.3581 |
| ind-kn-fw2 | indic | 325 | 1,934,780 | 209,573 | 3,149,129.0 | 1.6276 |
| ind-kn-sangraha-s | indic | 212 | 1,572,753 | 179,039 | 2,660,878.2 | 1.6919 |
| ind-kn-sangraha-v | indic | 350 | 1,711,550 | 183,649 | 2,748,098.0 | 1.6056 |
| ind-ml-fw2 | indic | 740 | 5,798,733 | 572,768 | 8,884,147.6 | 1.5321 |
| ind-mr-fw2 | indic | 379 | 3,729,173 | 408,746 | 5,314,349.8 | 1.4251 |
| ind-mr-sangraha-v | indic | 508 | 2,877,559 | 307,718 | 3,995,693.2 | 1.3886 |
| ind-or-fw2 | indic | 1,312 | 5,489,819 | 622,482 | 8,473,905.7 | 1.5436 |
| ind-sa-fw2 | indic | 224 | 6,537,582 | 1,060,697 | 13,726,181.9 | 2.0996 |
| ind-ta-fw2 | indic | 232 | 1,912,921 | 184,738 | 2,845,146.1 | 1.4873 |
| ind-ta-sangraha-s | indic | 144 | 1,485,592 | 156,206 | 2,349,590.5 | 1.5816 |
| ind-ta-sangraha-v | indic | 259 | 1,966,785 | 196,025 | 2,985,059.8 | 1.5177 |
| ind-te-fw2 | indic | 230 | 2,055,353 | 232,085 | 3,459,818.1 | 1.6833 |
| ind-te-sangraha-s | indic | 172 | 1,423,445 | 171,355 | 2,522,739.3 | 1.7723 |
| ind-te-sangraha-v | indic | 332 | 1,828,134 | 216,792 | 3,237,677.9 | 1.7710 |
| math-megamath | math | 559 | 2,253,836 | 565,240 | 8,448,896.8 | 3.7487 |
| sci-finepdfs | science | 234 | 2,238,426 | 517,828 | 7,972,081.7 | 3.5615 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 6 | 18,848 | 83,835,509 | 22,489,962 | 363,397,507.1 | 4.3346 | 4.3235 |
| code-adjacent | 3 | 5,564 | 13,761,463 | 3,658,262 | 57,834,719.2 | 4.2027 | 4.2142 |
| english | 1 | 2,893 | 13,571,971 | 2,895,105 | 43,436,635.9 | 3.2005 | 3.2005 |
| indic | 21 | 12,860 | 61,684,605 | 7,270,717 | 100,368,471.1 | 1.6271 | 1.6068 |
| math | 1 | 559 | 2,253,836 | 565,240 | 8,448,896.8 | 3.7487 | 3.7487 |
| science | 1 | 234 | 2,238,426 | 517,828 | 7,972,081.7 | 3.5615 | 3.5615 |
| ALL | 33 | 40,958 | 177,345,810 | 37,397,114 | 581,458,311.8 | 3.2787 | 2.5102 |
