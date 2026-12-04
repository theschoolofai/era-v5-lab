# val_bpb: shards

**RANDOM WEIGHTS: a plumbing test. These numbers mean nothing.**

- tokenizer sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`, byte table sha256 `e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0`
- model config `dryrun2\manifest.json` (sha256 `7802ed8cb2a2bab8…`), weights: `random init`
- device cuda, bf16 autocast (as train_week2.py), segmentation `bpb@tokwin (2048-token windows)`, max docs per pack: all
- bytes: docs.parquet n_raw_bytes (the text as stored); tokens: the shards' own
- wall time 9.2 s, 8,828 scored tokens/s

| pack | lane | docs | UTF-8 bytes | scored tokens | bits | bpb |
|---|---|---:|---:|---:|---:|---:|
| ind-bn-fw2 | indic | 94 | 633,270 | 73,957 | 1,191,027.7 | 1.8808 |
| ind-hi-indiccorp | indic | 99 | 61,020 | 7,038 | 80,690.1 | 1.3224 |

| lane | packs | docs | UTF-8 bytes | scored tokens | bits | bpb pooled (main) | pack mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| indic | 2 | 193 | 694,290 | 80,995 | 1,271,717.8 | 1.8317 | 1.6016 |
| ALL | 2 | 193 | 694,290 | 80,995 | 1,271,717.8 | 1.8317 | 1.6016 |
