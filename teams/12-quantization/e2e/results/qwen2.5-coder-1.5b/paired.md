Paired against **bf16** on the same items. Differences in points (format minus base); b = right in base, wrong in format; c = the reverse.

| Format | Task | n | Base | Format | Difference (95% CI) | b / c | McNemar p |
|---|---|---|---|---|---|---|---|
| Q4_K_M | mmlu | 14042 | 53.0 | 51.5 | -1.5 (-2.0 to -1.0) | 728 / 514 | 0.000 |
| Q4_K_M | arc_challenge | 1172 | 39.7 | 38.7 | -0.9 (-2.5 to +0.6) | 50 / 39 | 0.289 |
| Q5_K_M | mmlu | 14042 | 53.0 | 52.2 | -0.8 (-1.3 to -0.4) | 476 / 357 | 0.000 |
| Q5_K_M | arc_challenge | 1172 | 39.7 | 39.9 | +0.3 (-0.8 to +1.3) | 17 / 20 | 0.743 |
| Q6_K | mmlu | 14042 | 53.0 | 52.7 | -0.3 (-0.6 to -0.0) | 249 / 201 | 0.027 |
| Q6_K | arc_challenge | 1172 | 39.7 | 39.2 | -0.4 (-1.3 to +0.4) | 15 / 10 | 0.424 |
| Q8_0 | mmlu | 14042 | 53.0 | 53.0 | +0.0 (-0.2 to +0.3) | 142 / 145 | 0.906 |
| Q8_0 | arc_challenge | 1172 | 39.7 | 40.1 | +0.4 (-0.3 to +1.2) | 7 / 12 | 0.359 |
