# val_bpb: packs

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `dryrun2\manifest.json` (sha256 `7802ed8cb2a2bab8…`), weights: `random init`
- device cpu, float32, segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: 2
- wall time 128.4 s, 612 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| cadj-commits | code-adjacent | 2 | 2,812 | 734 | 11,954.1 | 4.2511 |
| cadj-notebooks | code-adjacent | 2 | 23,811 | 6,937 | 104,418.5 | 4.3853 |
| cadj-stackexchange | code-adjacent | 2 | 6,626 | 1,608 | 25,290.2 | 3.8168 |
| code-cpp | code | 2 | 20,973 | 5,681 | 91,780.3 | 4.3761 |
| code-go | code | 2 | 5,463 | 1,369 | 22,600.7 | 4.1370 |
| code-java | code | 2 | 15,655 | 4,026 | 62,848.2 | 4.0146 |
| code-js-ts | code | 2 | 5,250 | 1,450 | 23,992.2 | 4.5699 |
| code-python | code | 2 | 3,801 | 999 | 14,940.8 | 3.9308 |
| code-rust | code | 2 | 10,663 | 3,470 | 57,019.0 | 5.3474 |
| en-dclm | english | 2 | 8,112 | 1,654 | 24,669.7 | 3.0411 |
| en-fineweb-edu | english | 2 | 8,390 | 1,629 | 23,951.4 | 2.8548 |
| en-nemotroncc | english | 2 | 1,320 | 268 | 4,152.9 | 3.1461 |
| en-nemotroncc-synth | english | 2 | 1,844 | 353 | 5,476.4 | 2.9699 |
| ind-bn-fw2 | indic | 2 | 48,931 | 5,578 | 89,893.5 | 1.8371 |
| ind-bn-sangraha-v | indic | 2 | 7,366 | 836 | 13,499.3 | 1.8326 |
| ind-gu-fw2 | indic | 2 | 6,218 | 831 | 11,348.1 | 1.8250 |
| ind-hi-fw2 | indic | 2 | 14,123 | 1,518 | 17,656.9 | 1.2502 |
| ind-hi-hplt | indic | 2 | 13,441 | 1,456 | 16,692.2 | 1.2419 |
| ind-hi-indiccorp | indic | 2 | 1,141 | 139 | 1,647.5 | 1.4439 |
| ind-hi-sangraha-s | indic | 2 | 28,438 | 3,393 | 39,006.7 | 1.3716 |
| ind-hi-sangraha-v | indic | 2 | 15,665 | 1,731 | 20,143.3 | 1.2859 |
| ind-kn-fw2 | indic | 2 | 26,788 | 2,785 | 41,999.2 | 1.5678 |
| ind-kn-sangraha-s | indic | 2 | 56,313 | 5,837 | 85,658.2 | 1.5211 |
| ind-kn-sangraha-v | indic | 2 | 13,095 | 1,265 | 18,825.8 | 1.4376 |
| ind-ml-fw2 | indic | 2 | 6,731 | 719 | 11,161.5 | 1.6582 |
| ind-mr-fw2 | indic | 2 | 3,811 | 395 | 5,106.0 | 1.3398 |
| ind-mr-sangraha-v | indic | 2 | 4,657 | 485 | 6,394.8 | 1.3732 |
| ind-or-fw2 | indic | 2 | 10,635 | 1,209 | 16,666.2 | 1.5671 |
| ind-sa-fw2 | indic | 2 | 30,568 | 4,931 | 63,531.5 | 2.0784 |
| ind-ta-fw2 | indic | 2 | 21,985 | 2,040 | 31,923.7 | 1.4521 |
| ind-ta-sangraha-s | indic | 2 | 4,424 | 497 | 7,382.8 | 1.6688 |
| ind-ta-sangraha-v | indic | 2 | 6,178 | 694 | 10,392.7 | 1.6822 |
| ind-te-fw2 | indic | 2 | 12,273 | 1,224 | 18,304.7 | 1.4915 |
| ind-te-sangraha-s | indic | 2 | 1,323 | 174 | 2,524.7 | 1.9083 |
| ind-te-sangraha-v | indic | 2 | 4,044 | 481 | 7,032.3 | 1.7389 |
| math-finemath | math | 2 | 4,333 | 1,255 | 18,847.4 | 4.3497 |
| math-megamath | math | 2 | 16,432 | 5,914 | 86,284.0 | 5.2510 |
| sci-finepdfs | science | 2 | 11,030 | 2,976 | 42,766.2 | 3.8773 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 6 | 12 | 61,805 | 16,995 | 273,181.2 | 4.4201 | 4.3960 |
| code-adjacent | 3 | 6 | 33,249 | 9,279 | 141,662.8 | 4.2607 | 4.1511 |
| english | 4 | 8 | 19,666 | 3,904 | 58,250.3 | 2.9620 | 3.0030 |
| indic | 22 | 44 | 338,148 | 38,218 | 536,791.3 | 1.5874 | 1.5715 |
| math | 2 | 4 | 20,765 | 7,169 | 105,131.4 | 5.0629 | 4.8004 |
| science | 1 | 2 | 11,030 | 2,976 | 42,766.2 | 3.8773 | 3.8773 |
| ALL | 38 | 76 | 484,663 | 78,541 | 1,157,783.2 | 2.3888 | 2.6024 |
