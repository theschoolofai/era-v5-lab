# FLORES-200 devtest: our own unit lists vs the frozen p1536 (Task 5)

Made by `harness/flores_ours.py`, with the method of `flores_task5.py` (same FLORES files, sha256 checked). The unit lists are the ones in `design_units.md`, rebuilt by `design_units_unseen.py train` and written as standard `tokenizer.json` files (SuperBPE: the one-file form). FLORES reports on them; it does not choose one.

- **Word rule (all languages):** maximal runs of non-whitespace (str.split()); no word segmentation for Zh, Ja.
- **Encoding:** each of the 1,012 devtest sentences per language alone, `add_special_tokens=False`.
- **Mean:** the 11 Indic languages (Hi … Or).
- **Caveat:** our lists were trained on a public stand-in for sample v0 (FineWeb-2 Indic + Sanskrit, FineWeb-Edu English; no code) (100 MB or 1 GB), p1536 on corpus60 (#414), with 131,072 ids against our 100k or 200k.

## Tokens per word (lower is better)

*Table: public stand-in, not sample v0.*

| Tokenizer | Ids | Hi | Mr | Bn | As | Ta | Te | Kn | Ml | Gu | Pa | Or | Sa | En | Fr | De | Es | Ru | Zh | Ja | Ko | **Indic mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 1.558 | 1.980 | 2.057 | 2.109 | 2.359 | 2.334 | 2.496 | 2.807 | 1.976 | 1.721 | 2.125 | 3.061 | 1.237 | 1.577 | 1.832 | 1.500 | 3.140 | 21.448* | 49.739* | 4.048 | **2.139** |
| plain 100MB 100k | 100,256 | 1.370 | 1.791 | 1.789 | 1.843 | 2.285 | 2.222 | 2.398 | 2.703 | 1.856 | 1.547 | 1.880 | 2.208 | 1.278 | 2.213 | 2.795 | 2.135 | 7.400 | 47.752* | 94.861* | 10.091 | **1.971** |
| plain 1GB 100k | 100,256 | 1.360 | 1.795 | 1.762 | 1.823 | 2.247 | 2.183 | 2.380 | 2.706 | 1.822 | 1.528 | 1.872 | 2.181 | 1.269 | 2.206 | 2.768 | 2.123 | 6.718 | 48.601* | 112.727* | 9.648 | **1.952** |
| SuperBPE 100MB t80k→100k | 100,256 | 1.139 | 1.765 | 1.789 | 1.820 | 2.310 | 2.245 | 2.405 | 2.758 | 1.786 | 1.405 | 1.894 | 2.183 | 1.040 | 2.202 | 2.781 | 2.097 | 7.814 | 49.264* | 99.998* | 10.041 | **1.938** |
| SuperBPE 100MB t180k→200k | 200,256 | 1.044 | 1.571 | 1.562 | 1.595 | 1.988 | 1.895 | 2.047 | 2.334 | 1.554 | 1.256 | 1.635 | 1.956 | 0.979 | 2.041 | 2.588 | 1.993 | 6.069 | 40.960* | 82.323* | 9.404 | **1.680** |

\* Chinese and Japanese have no spaces between words: read bytes per token there.

## Tokens against p1536 (negative = fewer tokens than p1536)

*Table: public stand-in, not sample v0.*

| Tokenizer | Hi | Mr | Bn | As | Ta | Te | Kn | Ml | Gu | Pa | Or | Sa | En | Fr | De | Es | Ru | Zh | Ja | Ko | **Indic total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain 100MB 100k | -12.1% | -9.6% | -13.0% | -12.6% | -3.2% | -4.8% | -3.9% | -3.7% | -6.1% | -10.1% | -11.5% | -27.9% | +3.3% | +40.3% | +52.6% | +42.3% | +135.7% | +122.6% | +90.7% | +149.3% | **-8.2%** |
| plain 1GB 100k | -12.7% | -9.4% | -14.3% | -13.6% | -4.7% | -6.5% | -4.7% | -3.6% | -7.8% | -11.2% | -11.9% | -28.8% | +2.6% | +39.9% | +51.1% | +41.5% | +113.9% | +126.6% | +126.6% | +138.4% | **-9.1%** |
| SuperBPE 100MB t80k→100k | -26.9% | -10.9% | -13.0% | -13.7% | -2.1% | -3.8% | -3.6% | -1.7% | -9.6% | -18.4% | -10.9% | -28.7% | -15.9% | +39.6% | +51.8% | +39.8% | +148.8% | +129.7% | +101.0% | +148.1% | **-10.5%** |
| SuperBPE 100MB t180k→200k | -33.0% | -20.7% | -24.0% | -24.4% | -15.7% | -18.8% | -18.0% | -16.8% | -21.3% | -27.1% | -23.1% | -36.1% | -20.9% | +29.4% | +41.3% | +32.9% | +93.3% | +91.0% | +65.5% | +132.3% | **-22.1%** |

## Bytes per token (higher is better)

*Table: public stand-in, not sample v0.*

| Tokenizer | Hi | Mr | Bn | As | Ta | Te | Kn | Ml | Gu | Pa | Or | Sa | En | Fr | De | Es | Ru | Zh | Ja | Ko |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 8.44 | 9.43 | 8.59 | 8.24 | 10.65 | 8.95 | 9.34 | 9.82 | 8.02 | 7.72 | 8.67 | 6.67 | 4.88 | 4.06 | 3.92 | 4.09 | 4.22 | 2.72 | 3.11 | 2.53 |
| plain 100MB 100k | 9.60 | 10.43 | 9.88 | 9.43 | 11.00 | 9.40 | 9.73 | 10.20 | 8.54 | 8.59 | 9.80 | 9.25 | 4.72 | 2.89 | 2.57 | 2.87 | 1.79 | 1.22 | 1.63 | 1.01 |
| plain 1GB 100k | 9.67 | 10.40 | 10.03 | 9.53 | 11.18 | 9.57 | 9.80 | 10.19 | 8.70 | 8.70 | 9.84 | 9.37 | 4.75 | 2.90 | 2.60 | 2.89 | 1.97 | 1.20 | 1.37 | 1.06 |
| SuperBPE 100MB t80k→100k | 11.55 | 10.58 | 9.88 | 9.54 | 10.88 | 9.30 | 9.70 | 10.00 | 8.87 | 9.46 | 9.73 | 9.36 | 5.80 | 2.91 | 2.58 | 2.92 | 1.70 | 1.19 | 1.55 | 1.02 |
| SuperBPE 100MB t180k→200k | 12.59 | 11.89 | 11.31 | 10.89 | 12.65 | 11.02 | 11.39 | 11.81 | 10.20 | 10.58 | 11.27 | 10.45 | 6.16 | 3.14 | 2.78 | 3.08 | 2.18 | 1.43 | 1.88 | 1.09 |

## Lossless (share of sentences where decode(encode(x)) equals x after the normalizer)

*Table: public stand-in, not sample v0.*

| Tokenizer | Hi | Mr | Bn | As | Ta | Te | Kn | Ml | Gu | Pa | Or | Sa | En | Fr | De | Es | Ru | Zh | Ja | Ko |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| plain 100MB 100k | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| plain 1GB 100k | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SuperBPE 100MB t80k→100k | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SuperBPE 100MB t180k→200k | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Files

*Table: public stand-in, not sample v0.*

| Tokenizer | sha256 of the tokenizer.json |
|---|---|
| p1536 (frozen) | `e6b93a93a60520d7…` |
| plain 100MB 100k | `411995293fe6863e…` |
| plain 1GB 100k | `f5844f608bd2ac21…` |
| SuperBPE 100MB t80k→100k | `cfa9d27f3474d109…` |
| SuperBPE 100MB t180k→200k | `f9cbfd81a4f8912a…` |

FLORES files: `flores200_dataset/devtest/<lang>.devtest`; sha256 values in the JSON.
