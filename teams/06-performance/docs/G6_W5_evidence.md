# G6 W5 evidence list

Named owner: **Raj H**. Index keeper: **Tharun**.

Team members: add a row when you have a command, output hash, and git SHA.  
Result write-ups stay under `teams/06-performance/results/` (or a linked gist).  
Bring-up rows must say GPU, seeds, and “not official 2×” until the baseline run.

| Task | Command | Output file / hash | Git SHA | Diff vs reference | Status | Filled by |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Metrics three fields (PR-C) | `pytest correctness/test_throughput_rates.py` (+ mfu guards) | class [#888](https://github.com/theschoolofai/era-v5-lab/pull/888) | `63b2d314` (merge) | old `tokens_per_s` kept; added `positions_per_s`, `scored_tokens_per_s`, `bytes_per_s`. Headline for 2× = scored tokens/s | **MERGED** | Raj |
| #805 SDPA vs eager | TSAI job comment on [#805](https://github.com/theschoolofai/era-v5-lab/pull/805) | job folder `summary.json` / `metrics.jsonl` | (job) | 1.33× wall, 1.48× median tok/s; quality **no claim** (eval ranges after step 600) | Result in | Raj / Varshith tip fill |
| Loader contract 1/2/4 | `G6_MIXTURE_CONFIG=configs/mixture/stage1_placeholder.yaml python ../07-infrastructure/ckpt/loader_contract.py --factory dataio.mixture:make_loader`; world 1/2/4 also in `python -m dataio.mixture --data <shards> --weights equal --fix-lanes general_language --allow-missing proofs` | [`jobs/2026-11-29-loader-proofs.md`](../jobs/2026-11-29-loader-proofs.md); `proofs.json` → `contract` | `02a246bb` | pass at world 1, 2, 4 (and 8) and through the contract CLI, sample-v0 shards, macOS arm64 and Linux x86_64 CPU | Pass on sample (CPU), fork #109 | Tharun / Vaibhav |
| Resume proof | `python -m dataio.mixture --data <shards> --weights equal --fix-lanes general_language --allow-missing proofs` (`jobs/mixture_proofs.py`) | [`jobs/2026-11-29-loader-proofs.md`](../jobs/2026-11-29-loader-proofs.md); `proofs.json` → `resume` | `02a246bb` | same world, 4→2 and 2→4 byte-identical to the straight run, each loader in its own process; a state saved on macOS resumes on Linux 12/12 identical | Pass on sample (CPU), fork #109 | Tharun / Vaibhav |
| Composition log sample | same `proofs` command | [`jobs/2026-11-29-loader-proofs.md`](../jobs/2026-11-29-loader-proofs.md); `composition.jsonl` (self-describing JSONL) | `02a246bb` | per batch: tokens and bytes per pack, lane, language, docs, always-on share vs target (native Indic 8%: worst batch 0.057 points off at 32 × 4096), passes per source | Pass on sample (CPU), fork #109 | Vaibhav |
| KAS loss-goes-down (PR-B) | | | | | | Sunil |
| Baseline 1(b) | | | | scored / positions / bytes per s, peak mem, bpb, ≥2 seeds | | Sunil |
| Design 3 packing (bring-up) | | class [#940](https://github.com/theschoolofai/era-v5-lab/pull/940) | | Colab T4 / small model — not official 2×; official V4 arms = window + packed-no-mask until mask patch | Bring-up | Shashank |
| Design 6 waste (bring-up) | | class [#920](https://github.com/theschoolofai/era-v5-lab/pull/920) | | Within-run stalls + #869 outside-step ~24%; between-job idle needs TSAI timestamps | Bring-up | Shashank |
| Design 5 NS share | | tip [#108](https://github.com/vaibh27/era-v5-lab/pull/108) | | Full + zero-grad + bpb after P0 / TSAI optim note | Prep | Adinath |
