# val_bpb: packs

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `dryrun2\manifest.json` (sha256 `7802ed8cb2a2bab8…`), weights: `random init`
- device cuda, bf16 autocast (as train_week2.py), segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: all
- wall time 1041.6 s, 12,005 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| cadj-commits | code-adjacent | 826 | 1,549,806 | 379,598 | 6,188,364.6 | 3.9930 |
| cadj-notebooks | code-adjacent | 169 | 1,379,992 | 371,305 | 5,789,163.1 | 4.1951 |
| cadj-stackexchange | code-adjacent | 409 | 1,371,886 | 356,717 | 5,538,382.4 | 4.0371 |
| code-cpp | code | 613 | 3,814,681 | 1,123,283 | 18,307,715.5 | 4.7993 |
| code-go | code | 872 | 3,544,872 | 1,063,374 | 17,286,661.8 | 4.8765 |
| code-java | code | 847 | 3,359,568 | 798,293 | 13,387,474.4 | 3.9849 |
| code-js-ts | code | 1,234 | 3,731,529 | 966,815 | 15,663,627.6 | 4.1976 |
| code-python | code | 718 | 3,385,804 | 856,670 | 13,163,264.7 | 3.8878 |
| code-rust | code | 612 | 3,958,724 | 1,031,533 | 16,914,739.3 | 4.2728 |
| en-dclm | english | 608 | 3,264,636 | 711,705 | 10,628,956.7 | 3.2558 |
| en-fineweb-edu | english | 732 | 3,466,386 | 726,389 | 10,905,735.5 | 3.1461 |
| en-nemotroncc | english | 954 | 3,927,226 | 829,403 | 12,501,529.9 | 3.1833 |
| en-nemotroncc-synth | english | 1,975 | 3,308,100 | 660,773 | 10,113,366.1 | 3.0572 |
| ind-bn-fw2 | indic | 112 | 780,940 | 91,503 | 1,472,707.4 | 1.8858 |
| ind-bn-sangraha-v | indic | 102 | 823,190 | 100,619 | 1,604,159.4 | 1.9487 |
| ind-gu-fw2 | indic | 239 | 1,348,910 | 165,881 | 2,263,181.3 | 1.6778 |
| ind-hi-fw2 | indic | 132 | 754,534 | 88,070 | 1,025,367.1 | 1.3589 |
| ind-hi-hplt | indic | 95 | 777,572 | 92,566 | 1,069,558.3 | 1.3755 |
| ind-hi-indiccorp | indic | 1,094 | 787,772 | 90,325 | 1,038,614.5 | 1.3184 |
| ind-hi-sangraha-s | indic | 88 | 778,667 | 98,334 | 1,117,008.7 | 1.4345 |
| ind-hi-sangraha-v | indic | 122 | 606,388 | 69,620 | 805,458.4 | 1.3283 |
| ind-kn-fw2 | indic | 82 | 479,062 | 49,730 | 749,349.0 | 1.5642 |
| ind-kn-sangraha-s | indic | 53 | 423,013 | 49,366 | 730,338.8 | 1.7265 |
| ind-kn-sangraha-v | indic | 89 | 430,674 | 45,877 | 688,864.7 | 1.5995 |
| ind-ml-fw2 | indic | 185 | 1,174,302 | 115,371 | 1,790,070.5 | 1.5244 |
| ind-mr-fw2 | indic | 95 | 491,167 | 51,938 | 678,611.6 | 1.3816 |
| ind-mr-sangraha-v | indic | 127 | 740,318 | 77,876 | 1,013,455.4 | 1.3689 |
| ind-or-fw2 | indic | 328 | 1,265,224 | 141,044 | 1,921,038.2 | 1.5183 |
| ind-sa-fw2 | indic | 55 | 766,547 | 126,934 | 1,649,156.4 | 2.1514 |
| ind-ta-fw2 | indic | 58 | 373,897 | 35,819 | 551,299.2 | 1.4745 |
| ind-ta-sangraha-s | indic | 36 | 590,351 | 59,543 | 897,558.0 | 1.5204 |
| ind-ta-sangraha-v | indic | 65 | 424,191 | 41,229 | 630,368.5 | 1.4860 |
| ind-te-fw2 | indic | 59 | 382,539 | 42,678 | 639,448.5 | 1.6716 |
| ind-te-sangraha-s | indic | 47 | 280,086 | 34,558 | 504,561.2 | 1.8015 |
| ind-te-sangraha-v | indic | 83 | 405,811 | 46,816 | 697,036.0 | 1.7176 |
| math-finemath | math | 312 | 1,483,525 | 433,375 | 6,404,366.1 | 4.3170 |
| math-megamath | math | 169 | 1,139,759 | 278,116 | 4,136,615.4 | 3.6294 |
| sci-finepdfs | science | 63 | 851,970 | 201,501 | 2,979,368.8 | 3.4970 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 6 | 4,896 | 21,795,178 | 5,839,968 | 94,723,483.2 | 4.3461 | 4.3365 |
| code-adjacent | 3 | 1,404 | 4,301,684 | 1,107,620 | 17,515,910.1 | 4.0719 | 4.0750 |
| english | 4 | 4,269 | 13,966,348 | 2,928,270 | 44,149,588.2 | 3.1611 | 3.1606 |
| indic | 22 | 3,346 | 14,885,155 | 1,715,697 | 23,537,210.9 | 1.5813 | 1.5834 |
| math | 2 | 481 | 2,623,284 | 711,491 | 10,540,981.5 | 4.0182 | 3.9732 |
| science | 1 | 63 | 851,970 | 201,501 | 2,979,368.8 | 3.4970 | 3.4970 |
| ALL | 38 | 14,459 | 58,423,619 | 12,504,547 | 193,446,542.7 | 3.3111 | 2.5570 |
