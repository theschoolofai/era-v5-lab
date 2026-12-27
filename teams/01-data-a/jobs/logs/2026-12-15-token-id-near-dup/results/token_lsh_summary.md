# Token-id shingles, k = 8: 1,432,552 documents, 86 parts, 12 workers

Thresholds: code 0.5, code-adjacent 0.6, english 0.6, indic 0.6, math 0.8, science 0.6 (others 0.5); with v1's guards on H2 (prose >= 50 words, math identical numbers; code's 20-line guard not applied); H1 bypasses them, as in v1

## v1's matches the token pass finds

| Lane | rule | v1 | found | recall | found without guards | LSH candidates |
|---|---|---:|---:|---:|---:|---:|
| all | H1 | 98 | 66 | 0.6735 | 66 | 66 |
| all | H2 | 2,612 | 2,029 | 0.7768 | 2,029 | 2,124 |
| code | H1 | 24 | 12 | 0.5 | 12 | 12 |
| code | H2 | 565 | 13 | 0.023 | 13 | 93 |
| code-adjacent | H1 | 45 | 43 | 0.9556 | 43 | 43 |
| code-adjacent | H2 | 1,272 | 1,246 | 0.9796 | 1,246 | 1,257 |
| cross-lane | H2 | 10 | 10 | 1.0 | 10 | 10 |
| english | H1 | 18 | 3 | 0.1667 | 3 | 3 |
| english | H2 | 34 | 31 | 0.9118 | 31 | 33 |
| indic | H1 | 11 | 8 | 0.7273 | 8 | 8 |
| indic | H2 | 695 | 695 | 1.0 | 695 | 695 |
| math | H2 | 36 | 34 | 0.9444 | 34 | 36 |

## Token matches v1 did not make

| Lane | over threshold | removed: prose < 50 words | removed: math numbers | after guards | word J >= 0.8 | 0.5-0.8 | < 0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 5,777 | 591 | 34 | 5,152 | 29 | 4,742 | 381 |
| code | 270 | 0 | 0 | 270 | 4 | 116 | 150 |
| code-adjacent | 4,517 | 26 | 0 | 4,491 | 0 | 4,285 | 206 |
| cross-lane | 167 | 20 | 7 | 140 | 15 | 108 | 17 |
| english | 73 | 13 | 0 | 60 | 1 | 59 | 0 |
| indic | 714 | 532 | 0 | 182 | 0 | 174 | 8 |
| math | 36 | 0 | 27 | 9 | 9 | 0 | 0 |

## Cost (CPU seconds, summed over workers)

| Lane | documents | text MB | encode s (not a cost: the shards hold the ids) | shingle s | signature s | shingle+signature s per MB |
|---|---:|---:|---:|---:|---:|---:|
| all | 1,432,552 | 5,799.5 | 9,635.8 | 899.1 | 3,368.5 | 0.74 |
| code | 467,985 | 1,898.2 | 3,625.4 | 351.1 | 1,322.6 | 0.88 |
| code-adjacent | 133,116 | 420.0 | 813.1 | 76.4 | 290.1 | 0.87 |
| english | 421,030 | 1,355.1 | 2,516.0 | 245.0 | 927.7 | 0.87 |
| indic | 357,710 | 1,652.4 | 2,144.2 | 178.6 | 649.3 | 0.5 |
| math | 46,637 | 293.7 | 337.4 | 31.8 | 127.3 | 0.54 |
| science | 6,074 | 180.1 | 199.7 | 16.2 | 51.5 | 0.38 |

LSH: 229,236 candidates (10.8 s). Sign wall 1.1 s, total wall 52.4 s: a rerun on the stored signatures (`reload_s` 15.2 in the JSON), not the pass's wall time.
