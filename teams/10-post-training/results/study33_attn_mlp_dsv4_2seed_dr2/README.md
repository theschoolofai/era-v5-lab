# Study 33 • Does attention earn its retention cost?

Keep the MLP-only Keller baseline for now. Replay supplied 5% of rows but 27.68% of available supervised targets. The headwise variant looked best on reply closure, but its retention cost exceeded the adoption rule. This follow-up to [Study 32](https://github.com/theschoolofai/era-v5-lab/pull/1773) evaluates existing runs. No trainer settings change.

## Results on dryrun2-1234

Each cell lists seeds 1234 and 4242 in order. Lower evaluation negative log likelihood (NLL) and lower change in held-out bits per byte (BPB) are better. Closure counts replies that end correctly out of 32 greedy prompts. The last column counts slices with more than 0.05 BPB of regression out of 15.

| Muon variant | NLL (nats) | Closed | BPB change | Slices over limit |
| --- | --- | --- | --- | --- |
| MLP, Keller | 5.12235 / 5.15227 | 23 / 22 | -0.02780 / -0.02328 | 1 / 2 |
| MLP, Keller at 1.15x LR | 5.11259 / 5.14550 | 24 / 23 | -0.02128 / -0.01623 | 2 / 3 |
| MLP, deepseek_v4 | 5.11497 / 5.14732 | 22 / 25 | -0.02236 / -0.01614 | 2 / 2 |
| MLP plus unpartitioned attention | 5.11559 / 5.14223 | 17 / 25 | -0.02055 / -0.01603 | 1 / 1 |
| MLP plus headwise attention | 5.11358 / 5.13788 | 21 / 30 | -0.01337 / -0.01272 | 2 / 3 |

### Decision rules and outcomes

1. **Pinning (H1) failed its selection rule.** It needed to lower NLL by at least 0.004 on each seed against the higher-rate Keller control, with at most 0.005 deterioration in either maximum slice regression or base-probe KL. Keller instead led by 0.00238 and 0.00182 nats. The pinning update had 4.82% and 4.67% greater Frobenius displacement even after the LR adjustment. The LR control narrows the gap in movement but cannot isolate a pure direction effect.
2. **Neither attention variant qualified (H2).** Both needed lower NLL on each seed, a mean gain of at least 0.005, equal or better mean closure and BPB change versus standard Keller, at most one slice over 0.05 per seed, and math, English and science each at most +0.055. Unpartitioned attention lost 1.5 closed replies on average. Headwise gained three, but on seed 4242 Telugu (+0.11284), Tamil (+0.05539) and math (+0.05121) exceeded 0.05. Both variants worsened mean BPB change. Even the baseline has slice regressions.
3. **Headwise won the comparison within attention (H3).** It needed lower NLL and either more closures or lower BPB change than unpartitioned attention on both seeds. It achieved lower NLL and more closures on each. H3 alone cannot authorize deployment.

## Exposure and limits

**Historical prefix correction (12 December).** Both the replay generator and the separate base probe alternated token IDs 130725 and 36. The archived field named `eos_id` records the second prefix actually used. In the frozen p1536 tokenizer, 36 is `<|end_of_text|>` and the adapter's configured end of sequence is 130822 (`<|endoftext|>`). These are different tokens. The DR2 loader used BOS 130725 at document starts.

The table compares arms under the same historical prefix mixture. It does not establish retention under the corrected [#1884](https://github.com/theschoolofai/era-v5-lab/pull/1884) mixture or a BOS-only policy. The reported base-probe KL is conditional on the historical probe distribution. Keep both IDs fixed when reproducing this analysis and run a separate matched comparison before transferring the effect.

All ten arms used 243 updates, batch size 16, weight decay 0.1, 147 evaluation rows and no MBPP training rows. The standard routed/shared learning rates were 0.004/0.0004 on 384/24 matrices. The LR control used 0.0046/0.00046. Both attention arms added 32 projection matrices at 0.0004. The stored frozen, router and bias checksums were unchanged within each arm.

Base self-replay at temperature 1 contributed 205 of 4,108 rows but 104,755 of 378,417 available supervised targets (27.68%). These are file-level shares. Actual target exposure per update and relative gradient contributions remain unmeasured. The two training seeds and aggregate greedy counts cannot establish per-problem gains, functional code correctness or transfer to the final model. The earlier study used a different replay dose.

## Reproduce the decision audit

Run from the lab root with Python 3.11 or later and pytest.

```bash
study=teams/10-post-training/results/study33_attn_mlp_dsv4_2seed_dr2
python "$study/verify_study33.py"
python -m pytest -q "$study/test_study33.py"
```

The verifier checks the public summary digest, exposure and freeze gates, counts regressions from per-slice measurements and applies the decision rules. The tests also alter a count and construct a one-seed win to check rejection. The summary omits hardware and working paths. Its signature identifies the historical runner. The base arm was reused. Checkpoint SHA-256 values were verified separately.

| Artifact | SHA-256 |
| --- | --- |
| Original checkpoint | `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac` |
| Model-only checkpoint used for training | `010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1` |
| Model state common to both, sorted names, shapes, dtypes and tensor bytes | `39dfcf3b4c583abc5337eb47e152fcd2077beaee71d6db4a7bd39c965301b720` |

The [historical runner](historical_runner.md) shows the training and measurement logic. For provenance, the original training command with environment-specific paths parameterized was

```bash
python -u "$STUDIES/study33_attn_mlp_dsv4_2seed_dr2/study_s33.py" \
  --mount "$MOUNT" --repo "$LAB" \
  --base-source "$STUDIES/study26_muonh_polar_express_dr2/.ops/base-staged" --max-seconds 8400
```

Fresh training requires the original study harness, base artifacts, input bundle and model weights. This folder reproduces the analysis from saved measurements only.
