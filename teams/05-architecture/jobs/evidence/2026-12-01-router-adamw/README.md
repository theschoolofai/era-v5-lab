# Evidence: A8, the router on AdamW, beside A4b+A7x (#1093), 1 Dec 2026

The run behind [`lab5/router_adamw/README.md`](../../../lab5/router_adamw/README.md). It follows up [#892](https://github.com/theschoolofai/era-v5-lab/pull/892) (router balance, merged 30 Nov), whose A4b+A7 run is in [`../2026-11-29-router-balance/kaggle-1221/A4b+A7/`](../2026-11-29-router-balance/kaggle-1221/A4b+A7/).

| File | What |
|---|---|
| `A4b+A7x/metrics.jsonl`, `A4b+A8/metrics.jsonl` | The trainer's metrics for both arms, steps 0 to 1,221: expert load and router drift every 5 steps, held-out bpb at 0, 600, 1,200 and 1,221 |
| `kaggle_a8_measures.json` | The six measures as the Kaggle notebook printed them (cell 7) |
| `measures.py` | Recomputes the measures from the metrics files for both seeds (this folder, the seed 1235 folder [`../2026-12-02-router-adamw-seed1235/`](../2026-12-02-router-adamw-seed1235/), and #892's A4b+A7 run for reference) under the same rules; writes `measures.json` and prints the README's two tables |
| `measures.json` | Its output |
| `commit.txt` | The commit the run trained (`0c23d914`) |

**Setup.** Kaggle, GPU T4 &times;2, one arm per GPU, side by side; [#892](https://github.com/theschoolofai/era-v5-lab/pull/892)'s setup: dry run 2's model and recipe in fp32, seed 1234, the T3 training file, 1,221 steps. Arm files: `configs/arms/router_balance/sample_window_bias_guard_mask_exact.yaml` (A4b+A7x) and `sample_window_bias_router_adamw.yaml` (A4b+A8). The notebook's log files came back empty; the metrics files are complete, so every number is recomputed from them.

**One seed: an early screen**, below TSAI's protocol.
