# val_bpb: reference

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `..\..\week5\shortrun\train-03\manifest.json` (sha256 `d0862fe33615ffb3…`), weights: `56a600f67f1fb2f9cfabad9ea7283fa79625d7baa0ed8ef535f54a01d0c3782a`
- device cpu, float32, segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: all
- text not in NFC: 0 of 1,059 docs (0 bytes)
- wall time 493.7 s, 1,112 scored tokens/s

Compared with `..\..\week5\shortrun\train-03\metrics.jsonl` (sha256 `582d9d2a445f6fae…`) at step 40. Limits: ALL ±0.001, each group ±0.002; scored tokens and bytes must be equal.

| row | bpb | reference | difference | limit | bpb result | tokens | ref tokens | bytes | ref bytes | counts |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| ALL (pooled) | 4.241562 | 4.241562 | +0.000000 | ±0.001 | PASS | 549,042 | 549,042 | 3,775,551 | 3,775,551 | PASS |
| three-group mean | 5.179626 | 5.179626 | +0.000000 | ±0.002 | PASS |  |  |  |  |  |
| english | 4.828014 | 4.828014 | +0.000000 | ±0.002 | PASS |  |  |  |  |  |
| code | 7.039942 | 7.039942 | +0.000000 | ±0.002 | PASS |  |  |  |  |  |
| indic mean | 3.670922 | 3.670922 | +0.000000 | ±0.002 | PASS |  |  |  |  |  |
| slice: as | 3.847078 | 3.847078 | +0.000000 |  |  | 30,229 | 30,229 | 253,230 | 253,230 | PASS |
| slice: bn | 3.706654 | 3.706654 | +0.000000 |  |  | 30,311 | 30,311 | 265,042 | 265,042 | PASS |
| slice: code | 7.039942 | 7.039942 | +0.000000 |  |  | 64,445 | 64,445 | 250,262 | 250,262 | PASS |
| slice: en | 4.828014 | 4.828014 | +0.000000 |  |  | 52,871 | 52,871 | 247,056 | 247,056 | PASS |
| slice: gu | 4.341875 | 4.341875 | +0.000000 |  |  | 31,388 | 31,388 | 250,826 | 250,826 | PASS |
| slice: hi | 3.081391 | 3.081391 | +0.000000 |  |  | 29,410 | 29,410 | 255,134 | 255,134 | PASS |
| slice: kn | 3.847120 | 3.847120 | +0.000000 |  |  | 28,243 | 28,243 | 250,459 | 250,459 | PASS |
| slice: math | 6.805268 | 6.805268 | +0.000000 |  |  | 71,444 | 71,444 | 259,449 | 259,449 | PASS |
| slice: ml | 3.308659 | 3.308659 | +0.000000 |  |  | 24,389 | 24,389 | 251,018 | 251,018 | PASS |
| slice: mr | 3.259180 | 3.259180 | +0.000000 |  |  | 26,912 | 26,912 | 250,524 | 250,524 | PASS |
| slice: or | 3.764832 | 3.764832 | +0.000000 |  |  | 24,704 | 24,704 | 225,421 | 225,421 | PASS |
| slice: pa | 4.387365 | 4.387365 | +0.000000 |  |  | 32,329 | 32,329 | 254,686 | 254,686 | PASS |
| slice: sci | 4.534168 | 4.534168 | +0.000000 |  |  | 49,611 | 49,611 | 250,710 | 250,710 | PASS |
| slice: ta | 3.150000 | 3.150000 | +0.000000 |  |  | 24,353 | 24,353 | 256,545 | 256,545 | PASS |
| slice: te | 3.685987 | 3.685987 | +0.000000 |  |  | 28,403 | 28,403 | 255,189 | 255,189 | PASS |

Largest slice difference: 0.000000. **Verdict: PASS**
