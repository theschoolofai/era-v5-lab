# Study 34 · Replay prefixes on DR2

Keep EOS 130822 because it is the adapter setting corrected in [#1884](https://github.com/theschoolofai/era-v5-lab/pull/1884). This pilot did not distinguish the prefixes on retention. Across the three replay arms, the largest absolute difference on the primary BOS probe was 0.000603 nats against a 0.01-nat replication threshold. The corrected mixture reduced BOS loss by 0.037140 nats relative to full-rate plain SFT, with a paired 95% interval of [−0.044850, −0.029348]. Its development loss was 0.015662 nats lower, just outside the 0.015-nat window for matching development proficiency. Half-rate plain SFT had the least drift and higher development loss than all replay arms. The comparison supports testing replay against a calibrated plain SFT baseline at matched development proficiency.

| Arm | Dev NLL | BOS drift | Historical 36 drift | Configured EOS drift |
| --- | ---: | ---: | ---: | ---: |
| Frozen base | 5.732169 | 0 | 0 | 0 |
| Plain SFT | 5.515745 | +0.078975 | +0.096754 | +0.093129 |
| Plain SFT, half LR | 5.565988 | +0.032923 | +0.037571 | +0.036545 |
| Replay, BOS and historical 36 | 5.502770 | +0.042437 | +0.049502 | +0.044854 |
| Replay, BOS and configured EOS | 5.500084 | +0.041835 | +0.050205 | +0.043612 |
| Replay, BOS only | 5.500364 | +0.042294 | +0.052453 | +0.047222 |

Drift is NLL minus the frozen base NLL on the same rows. Lower NLL is better. Corrected minus historical on BOS was −0.000603 nats, with a paired 95% interval of [−0.005671, +0.004496] and lower loss on 17 of 32 rows. Ordering flipped between the two secondary probes.

## Reproduce the offline analysis

Run from the repository root with Python 3.12 and NumPy (verified with NumPy 2.5.4). The commands use only the bundled loss receipts.

```bash
cd teams/10-post-training/results/study34_replay_prefix_dr2
(cd out && shasum -a 256 -c SHA256SUMS)
python -B analyze.py
python -B -m unittest -q
```

The verifier pins the original manifest and checks all six receipts. It checks the development and probe dimensions, recorded update counts, training seed, chat target counts, frozen router and bias hashes, and first-step agreement. Development NLL is the sum of 147 row losses divided by 168,892 shifted targets. Development intervals require private per-row target counts. For each probe, the analysis pairs the same 32 rows across arms and uses 10,000 bootstrap resamples with seed 34002. The intervals describe row variation with one fitted policy per arm. Advance a prefix pair only when the absolute development NLL difference is at most 0.015, the absolute BOS NLL difference is at least 0.01, and its BOS interval excludes zero. All three prefix comparisons failed this gate. Half-rate plain SFT counts as a match when the dev and BOS gaps are at most 0.015 and 0.01 nats respectively. It missed the dev tolerance for all three replay arms.

## Historical training provenance

Five arms shared 48 updates of four chat rows from the same shuffled order (seed 1234, 192 rows, 13,176 shifted targets). The three replay arms added one 128-target row per update (6,144 targets). The two mixtures alternated BOS with their second prefix. Replay used 75% mean chat NLL and 25% mean replay NLL. The replay bank and held-independent probes were generated from the frozen checkpoint with seeds 34000 and 34001 respectively, and the runner verified the sets shared zero exact full rows. The three probes each had 32 rows of 128 targets. Muon NS5 trained 408 MLP matrices with full-rate routed/shared LR 0.004/0.0004, 10 warmup updates, cosine schedule to 0.1 of the initial rate, weight decay 0.1, and gradient clipping at 1. Weights were FP32 with BF16 autocast for hidden forwards. Attention, head, embeddings, router weights and router bias stayed frozen.

The [archived runner](historical_runner.md) contains the original Python source. The original training entry point was called as follows, with the staged private inputs under `root` and the job's persistence callback as `commit`. Historical training requires that runner, its dependencies, and separately authorized inputs. The offline commands above reproduce the published analysis from the saved losses.

```python
from study34 import run

run(root=root, device="cuda", smoke=False, commit=commit)
```

| Historical artifact | SHA-256 |
| --- | --- |
| Original DR2 `checkpoint.pt` | `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac` |
| DR2 model-only checkpoint derived from the original | `010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1` |
| DR2 `manifest.json` | `b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124` |
| Staged input archive | `c4f18086f4f3b01b94bf3cbf91a2c9f63f7228cfe3d8f3ab2682479f71e2e241` |
| Historical runner `study34.py` | `9e4a4e5a8a9c6640a0d8efa6e34610f6db255b1163def413d5400c9e2bc23ab5` |
| [Historical source manifest](SOURCES.sha256) | `33b674c46da17d9feec12837f653a6cecdf7fad6f9c91d69b560fff3130ac385` |

The single-seed DR2 pilot matched chat exposure. Replay arms used more compute and a lower chat loss weight. The study leaves training-seed variability, equal-proficiency retention, benchmark capabilities, and transfer to production scale unresolved.
