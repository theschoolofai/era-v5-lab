# Study 35 · Does a better replay score transfer to held-out text?

**Keep replay experimental.** In [Study 34](https://github.com/theschoolofai/era-v5-lab/pull/1920), adding replay also reduced the chat loss weight. Here we separate those changes. Replay improved the base-generated BOS probe on both training seeds. On independent text, the sign of the result changed across seeds.

Each arm ran 48 Muon updates on 192 training rows with the same four chat rows and one 128-target replay continuation per step within a seed. All arms compute both backward passes. Plain uses chat loss and zero times replay, scaled uses 0.75 times chat and zero times replay, mixed uses 0.75 times chat and 0.25 times replay. Each loss is a separate target mean. This matches forward and backward workloads. Which experts receive nonzero gradients can still change optimizer work.

| Seed | Loss | Dev NLL | BOS probe NLL increase | Held-out BPB |
| --- | --- | ---: | ---: | ---: |
| Base | Frozen | 5.732169 | 0 | 2.056083 |
| 4242 | Plain | 5.515594 | 0.067824 | 2.056012 |
| 4242 | Scaled | 5.516907 | 0.068980 | 2.056591 |
| 4242 | Mixed | 5.502247 | 0.034413 | 2.056768 |
| 8888 | Plain | 5.521613 | 0.072742 | 2.051155 |
| 8888 | Scaled | 5.523129 | 0.073838 | 2.051461 |
| 8888 | Mixed | 5.500930 | 0.033157 | 2.047636 |

Lower is better. Mixed minus scaled on 1,059 held-out documents was +0.000177 BPB (95% paired interval −0.000416 to +0.000742) and −0.003825 (−0.004396 to −0.003248). Against plain it was +0.000756 and −0.003519. No contrast met the required reduction of 0.005 BPB. The rule also required an upper interval bound below zero and dev NLL no more than 0.015 worse against both controls on both seeds. The second seed exceeded the absolute 0.015 gap for matching proficiency in the favorable direction.

Punjabi rose by 0.05065 BPB from base for mixed 4242. This crosses the predeclared +0.05 guard and falls within the 0.01 margin that `sft/tests/forgetting.py` marks as “at the limit”. All arms hit the 512-token budget on 32 dev rows. These rows represent only nine distinct prefixes and six user statements, and no reference closes within the budget. See the [coverage check](coverage_note.md). This screen cannot establish task accuracy or support a production recipe. Scaling alone did not reproduce the BOS change. Treat the BOS result as conditional on the generated probe distribution.

## Audit and limits

From this folder run `python verify.py` and `python -m unittest -q` with Python 3 and NumPy. The verifier checks both public digests, reconciles the 1,059 document losses and byte counts to the aggregate records and regenerates all six paired intervals. The tests reject a changed interval, a swapped pairing and a changed byte denominator.

Each column of `paired_totals.json` uses the same document order. It holds original byte counts and per-arm summed negative log likelihood in nats. No text, token IDs, document names, labels or source paths are included. Each draw resamples documents with replacement and divides the sum of paired differences by the sum of the corresponding bytes and by ln 2. We use 10,000 draws with NumPy's default generator seeded at 35003 and report the 2.5th and 97.5th percentiles. Intervals describe document variation conditional on each pair of fitted models. The two training orders share their evaluation documents.

The historical invocation was `study35.run(root=volume_root, device="cuda", smoke=False, commit=volume.commit)`. It needs the original authorized harness and data. The runner SHA-256 was `2475ff1cb30eba8c389ace50501d301b0de8beeadc3ff5fc1b2fde07ae7a7e7a`. DR2 model-only checkpoint SHA-256 was `010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1`. The 408 MLP matrices used NS5, routed/shared rates 0.004/0.0004, ten-step warmup then cosine to 0.1, weight decay 0.1 and norm clip 1. The router and bias stayed frozen. Replay alternated BOS 130725 and EOS 130822 with marker exclusion. Each order used replay seed 35000 plus the training seed. Probe seed 35002 supplied 32 independent rows per prefix. No raw text is included.
