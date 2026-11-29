Cleaned = raw x 0.9794 (sample-v0: cleaning dropped 1.97% of docs, dedup 1,345 of 1,414,996).

| Part | Measured p1536 (B) | Card-only, other tokenizer (B) | Counted rows | Rows with no number | Raw max share of 20T, 4 passes | 3 passes | Cleaned, 4 passes | 3 passes |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| code | 84.3 | 0.0 | 6 | - | 1.69% | 1.26% | 1.65% | 1.24% |
| synthetic code | 0.0 | 0.0 | 0 | - | 0.00% | 0.00% | 0.00% | 0.00% |
| code-adjacent | 11.0 | 0.0 | 3 | - | 0.22% | 0.16% | 0.21% | 0.16% |
| math | 219.4 | 0.0 | 2 | - | 4.39% | 3.29% | 4.30% | 3.22% |
| English real | 3,664.0 | 0.0 | 1 | - | 73.28% | 54.96% | 71.77% | 53.83% |
| English synthetic | 0.0 | 1,900.0 | 1 | - | 38.00% | 28.50% | 37.22% | 27.91% |
| science | 1,206.9 | 0.0 | 1 | - | 24.14% | 18.10% | 23.64% | 17.73% |
| Indic | 144.1 | 0.0 | 22 | - | 2.88% | 2.16% | 2.82% | 2.12% |

## Indic: unique tokens per language (p1536, B)

| Language | Native | Translated (sangraha-s) | Total | Packs | Share of Indic supply | Total x 4 passes |
|---|---:|---:|---:|---|---:|---:|
| Hindi (hi) | 71.2 | 5.7 | 76.9 | fw2, sangraha-v, sangraha-s, indiccorp, hplt | 53.4% | 307.6 |
| Bengali (bn) | 20.4 | 0.0 | 20.4 | fw2, sangraha-v | 14.2% | 81.7 |
| Tamil (ta) | 9.0 | 5.6 | 14.6 | fw2, sangraha-v, sangraha-s | 10.1% | 58.2 |
| Telugu (te) | 6.1 | 5.9 | 12.1 | fw2, sangraha-v, sangraha-s | 8.4% | 48.3 |
| Kannada (kn) | 3.6 | 5.8 | 9.4 | fw2, sangraha-v, sangraha-s | 6.5% | 37.6 |
| Marathi (mr) | 6.1 | 0.0 | 6.1 | fw2, sangraha-v | 4.2% | 24.4 |
| Malayalam (ml) | 2.4 | 0.0 | 2.4 | fw2 | 1.6% | 9.5 |
| Gujarati (gu) | 1.6 | 0.0 | 1.6 | fw2 | 1.1% | 6.3 |
| Odia (or) | 0.6 | 0.0 | 0.6 | fw2 | 0.4% | 2.4 |
| Sanskrit (sa) | 0.1 | 0.0 | 0.1 | fw2 | 0.0% | 0.2 |
| **All Indic** | **121.0** | **23.1** | **144.1** | 22 packs | 100% | **576.3** |

8% check: the share needs 1,600B tokens of the 20T. Supply is 144.1B unique (16% translated).
- At 4 passes it fills 2.88% of 20T (cleaned: 2.82%); 3 passes: 2.16%.
- To fill 8% from this supply, each Indic token is read 11.1 times on average (rule: at most 4).
- Gap at 4 passes: 8% needs 400B unique tokens (1,600B / 4); supply is 144.1B, so 256B short.
