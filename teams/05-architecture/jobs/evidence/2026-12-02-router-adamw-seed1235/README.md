# Evidence: A8's second seed (1235), with A4b+A7, A4b+A7x and A4b+A8 side by side (#1093), 2 Dec 2026

The second seed TSAI asked for in the review of [#1093](https://github.com/theschoolofai/era-v5-lab/pull/1093) ("Add a second seed, or say the result is inconclusive"). After the lead's point that [#892](https://github.com/theschoolofai/era-v5-lab/pull/892)'s A4b+A7 numbers came from a separate run, A4b+A7 is trained here beside the other two. Results: [`lab5/router_adamw/README.md`](../../../lab5/router_adamw/README.md#results-two-seeds-early-screen).

| File | What |
|---|---|
| `A4b+A7/metrics.jsonl`, `A4b+A7x/metrics.jsonl`, `A4b+A8/metrics.jsonl` | The trainer's metrics for each arm, steps 0 to 1,221: expert load and router drift every 5 steps, held-out bpb at 0, 600, 1,200 and 1,221 |
| `kaggle_a8_s1235_measures.json` | The measures as the Kaggle notebook printed them |
| `commit.txt` | The commit the run trained (`484ce503`) |

**Recompute:** `python teams/05-architecture/jobs/evidence/2026-12-01-router-adamw/measures.py` measures both seeds with the same rules and writes `../2026-12-01-router-adamw/measures.json`.

**Setup.** Kaggle, GPU T4 &times;2, one session: A4b+A7 (GPU 0) and A4b+A8 (GPU 1) together, then A4b+A7x on the GPU that freed first. Dry run 2's model and recipe in fp32, seed 1235, the T3 training file, 1,221 steps. Arm files in `configs/arms/router_balance/`: `sample_window_bias_guard_mask.yaml` (A4b+A7), `sample_window_bias_guard_mask_exact.yaml` (A4b+A7x), `sample_window_bias_router_adamw.yaml` (A4b+A8). The notebook's log files came back empty; the metrics files are complete.

**Two seeds: still an early screen**, below TSAI's protocol.
