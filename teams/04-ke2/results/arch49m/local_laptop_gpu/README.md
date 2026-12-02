# Design task 4 screen: `ngram4`, local GPU

The two `ngram4` runs (seeds 1234 and 1235) from the end of both Kaggle queues, run on one local GPU with
`teams/04-ke2/src/arch49m/local_screen.sh` (`HEAD=fold GPUS=0 QUEUE=ngram4:1234,ngram4:1235`), 1 Dec 2026.

| run | status | bpb 10M | bpb 20M | bpb 30M | s/step | tokens/s | peak GB | optimizer share |
|---|---|---|---|---|---|---|---|---|
| ngram4:1234 | complete | 1.4745 | 1.3787 | 1.2298 | 1.46 | 5592 | 3.71 | 0.046 |
| ngram4:1235 | complete | 1.4838 | 1.3934 | 1.2619 | 1.46 | 5604 | 3.71 | 0.045 |

* Same model, config, fold head, fp32, 3,663 steps (30M tokens), seeds and data order as the Kaggle runs. The training
  text sha256 is `557d6a1f988c038fa7bd572dec1048402b8b7c369e1f8dec1321cd5287813c81` (`train_public.sha256`), the same as
  the Kaggle sessions' text. Bits per byte is comparable with the Kaggle rows.
* GPU: one laptop GPU (8 GB), torch 2.14.1+cu130. s/step, tokens/s and peak GB are **not** comparable with the
  cloud-GPU rows.
* No base ran here, so the kill rule never applied: both runs went to 30M. Compare each seed with `base` at the same
  seed from the Kaggle sessions.
* Local paths in the logs and manifests are replaced by `<repo>/` (the clone) and `<local>/`, and the manifests' `"gpu"` value by "one laptop GPU". `original_sha256.txt`
  holds the hashes of the files before that replacement. No checkpoints: n-gram runs do not write them.
