# Training bits per byte

Loss per position depends on how much text each position represents. Padding also means input positions are not all scored tokens; using input positions as the loss denominator would count empty positions. BPB normalizes the next-token negative log-likelihood (NLL) by UTF-8 bytes:

```text
training BPB = sum_rank(mean NLL per scored token × scored tokens)
               / (ln(2) × sum_rank(scored normalized-text UTF-8 bytes))
validation BPB = validation NLL in nats / (ln(2) × original UTF-8 bytes)
```

In dry run 2, row fill (`scored_tokens / input_positions`) has median 0.412048, minimum 0.172058 and maximum 0.839111. Normalized-text bytes per scored token have median 4.784034, minimum 3.941339 and maximum 5.407311. Both describe variation across steps; bytes per token can also differ across languages. Training BPB describes the training batch and is not directly comparable to held-out BPB: the mixes differ (this run used one English web shard), and the tokenizer normalizes text, so training uses normalized-text bytes while validation uses original bytes. At step 1221 validation reports 3,762,753 encoded bytes and 3,775,551 original bytes. For the earlier explanation and slice example, see [PR #903](https://github.com/theschoolofai/era-v5-lab/pull/903).

Three-group BPB is the plain mean of English (`en`), code, and the Indic mean. The Indic mean is the plain mean of `hi`, `bn`, `ta`, `te`, `kn`, `ml`, `mr`, `gu`, `pa`, `or`, and `as`; math and science are excluded. Each of the three groups has equal weight, unlike whole-file `val/bpb`, which is weighted by bytes. See the [merged dashboard research note](dashboard_research_w5.md) for the earlier design.

The group fallback uses stored slice BPBs only; duplicate rows produce NULL or fall back to derived values, and validation logged by more than one rank is not supported.

Reproduce these numbers and check all 15 final validation slices and the four group values:

```bash
python teams/08-monitoring/metrics/check_bpb.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl
```
