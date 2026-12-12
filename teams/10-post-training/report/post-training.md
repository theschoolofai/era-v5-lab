# Post-training

Post-training (the team that tunes the model after pre-training) tested deletion tuning and ran a chat-template round trip. The team also set out the post-training data plan and ran the studies on smaller runs before the main run.

The team tested deletion tuning with the R2 suite and logged the results in [#1287](https://github.com/theschoolofai/era-v5-lab/pull/1287).

The team ran a chat-template round trip with the Tokenizer team, using the p1536 tokenizer and a sample of the training data.

The team set out the post-training data plan as separate shard sets for supervised fine-tuning, the reinforcement-learning prompt pools, and the mini benchmarks. Each set has its own manifest.

The team ran the studies on smaller runs. Studies 6C, 7, 12 and 13 are on main in [#1278](https://github.com/theschoolofai/era-v5-lab/pull/1278). Studies 15 and 15B are in [#1334](https://github.com/theschoolofai/era-v5-lab/pull/1334).
