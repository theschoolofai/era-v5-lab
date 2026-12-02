# D7 v1: annealing on the best 10% of documents (proxy runs)

> **Setup.** 92M dense proxy (d512, 8 layers, 8 heads, tied embeddings; 24.9M without the embedding), 99,991,552 tokens per run
> (6,103 steps × 16 × 1,024), seeds 1234, 1235 and 1236, Team 5's Muon/AdamW and WSD schedule (5% warmup, 10% decay), on D6's train
> shards (`d6-sample33-noh3`: 1,012,619 documents, 887,558,196 tokens, 33 packs) with D6's baseline mix B0, compared with D6's B0 runs
> paired by seed. Execution revision: `e08f039a` (D6's trainer `5746c990` + `--anneal-keep` + the review fixes; sourav-dhar/era-v5-lab#2),
> one cloud GPU on Modal. The same setup as D5 and D6 (TSAI, 30 Nov).

**Answer: no demonstrated benefit.** Annealing on each scored pack's top 10% leaves the 5-lane objective 0.0033 bits per byte
**worse** than B0 (inside the seed range, so not a counted change), makes English and science worse past D6's decision rule, and
improves no lane past it. **D7 is complete with no benefit over B0: B0 stays the reference, and this annealing recipe is not
recommended.**

## 1. The question and the recipe

The brief asks whether training's last, low-learning-rate phase on the best 5-10% of documents helps. The recipe tested:

1. **Annealing phase = the WSD decay:** the last 10% of steps, from step 5,494 of 6,103 (about 10M tokens), where the learning rate
   already falls to 0.
2. **Annealing data = the top tier from D5's scores.** "Top 10%" is measured **by tokens, within each scored pack**: in each of the 11
   scored packs, D6's train documents are ranked by their classifier score, highest first (ties by doc_id), and the tier takes
   documents until it holds 10% of that pack's tokens (the document that crosses the line is included). It is not 10% of documents,
   and not 10% of the corpus or a lane (`anneal_tiers.py`; 76,466 documents, 69.0M tokens; `d7_anneal_top10.csv`, sha256 `f1ee3070…`).
3. **Held back, then alone:** before the switch the scored packs serve everything except their top tier; from the switch they serve
   only it. The arm sees almost the same documents as B0, in a different order, and nothing is read twice.
4. **Shares fixed:** lane shares and each pack's share inside its lane stay B0's (D5 showed a share shift can pass for a quality
   effect). The 22 unscored packs (Indic, cadj-commits) are unchanged.

Top 10% fits every lane's decay without repeats (English needs 5.0M of 7.1M listed; the first 90% needs 45M of the 63.6M left).

| Pack | Top-tier documents | Tokens | Share of pack tokens | Score cut | Tier tokens by int_score |
|---|---|---|---|---|---|
| cadj-notebooks | 1,700 | 3.7M | 10.0% | 3.68 | 97% at 4, 3% at 5 |
| cadj-stackexchange | 3,660 | 3.6M | 10.0% | 2.30 | 63% at 3, 36% at 2, 2% at 4 |
| code-cpp | 11,141 | 9.1M | 10.0% | 2.62 | 97% at 3, 3% at 4 |
| code-go | 10,348 | 7.7M | 10.0% | 2.72 | 98% at 3, 2% at 4 |
| code-java | 12,018 | 7.6M | 10.0% | 2.69 | 88% at 3, 12% at 4 |
| code-js-ts | 10,354 | 7.9M | 10.0% | 2.60 | 98% at 3, 2% at 4 |
| code-python | 11,615 | 8.2M | 10.0% | 3.01 | 75% at 3, 24% at 4 |
| code-rust | 6,461 | 8.1M | 10.0% | 2.96 | 92% at 3, 8% at 4 |
| en-fineweb-edu | 6,815 | 7.1M | 10.0% | 3.59 | 99% at 4 |
| math-megamath | 1,662 | 2.1M | 10.0% | 3.91 | 76% at 4, 24% at 5 |
| sci-finepdfs | 692 | 4.0M | 10.1% | 2.24 | 54% at 3, 39% at 2, 7% at 4 |

Score cut is the lowest score in the tier. sci-finepdfs reaches 10.1% because the document that crosses 10% is a long PDF.

## 2. Results

5-lane objective (mean bits per byte over english, code, math and science on held-out text and code-adjacent on the validation
shards), paired by seed against B0; positive = D7 worse:

| seed 1234 | seed 1235 | seed 1236 | mean | B0 seed range | D7 seed range |
|---|---|---|---|---|---|
| +0.0077 | -0.0043 | +0.0065 | **+0.0033** [+0.0012, +0.0053] | 0.0090 | 0.0058 |

By lane: delta against B0 in bits per byte [95% document-bootstrap interval]; \* = past D6's rule (larger than the larger seed range
of the arm and B0, and the interval excludes 0).

| Lane | H1 held-out: B0 | H1: D7 − B0 | H2 validation: B0 | H2: D7 − B0 |
|---|---|---|---|---|
| english | 1.4576 | **+0.0146** [+0.0126, +0.0169] \* | 1.2994 | **+0.0051** [+0.0041, +0.0061] \* |
| code | 1.1317 | -0.0012 [-0.0042, +0.0017] | 0.9666 | +0.0044 [+0.0036, +0.0053] |
| code-adjacent | | | 1.0389 | +0.0032 [+0.0023, +0.0042] |
| math | 1.5356 | -0.0105 [-0.0200, -0.0014] | 1.4445 | -0.0041 [-0.0079, -0.0007] |
| science | 1.2275 | **+0.0103** [+0.0084, +0.0123] \* | 1.3660 | **+0.0130** [+0.0097, +0.0159] \* |
| indic | 1.0658 | +0.0017 [+0.0004, +0.0030] | 0.8483 | +0.0003 [-0.0001, +0.0007] |
| pooled | 1.1388 | +0.0021 [+0.0008, +0.0033] | 0.9800 | +0.0031 [+0.0026, +0.0035] |

**Reading it.**
- **English and science get worse past the rule** on both evaluations. No lane improves past it; math is the closest (H2 -0.0041,
  better in all three seeds; H1 -0.0105 rests on B0's outlying seed-1235 math run).
- **A shift, not a verdict on quality.** Inside each annealed pack, validation documents that resemble the top tier got better and the
  rest got worse (D6's analysis on the run files), so the losses read as the model moving toward the top tier's distribution in the
  last 10% of training. That test does not cover H1 science; section 5 gives the likely reason for it.
- **Consistent with D5.** D5 found that removing the bottom 20% helps a little at most; concentrating the end of training on the top
  10% narrows what the model sees last, and the proxy's evaluation sets are broader than the top tier.
- **Indic is a control, and it held.** Indic was not scored or annealed and kept its 8% exact lane; it moved +0.0017 (H1) and +0.0003
  (H2), far inside its seed range (0.022, 0.026). The changes above are in the annealed lanes, not a general drift between the runs.

**Same scores, three uses.** D5's two arms and D7 use the same classifier scores against the same B0 runs and seeds. The D5 columns are from D5's report (#1150). Delta against B0
in bits per byte; \* = past D6's rule.

| Lane | D5 drop bottom 20% | D5 down-weight bottom 20% to 0.5 | D7 anneal on top 10% | Classifier |
|---|---|---|---|---|
| H1 english | +0.0025 | +0.0011 | **+0.0146** \* | FineWeb-Edu |
| H1 code | **-0.0145** \* | -0.0102 | -0.0012 | Stack-Edu |
| H1 math | -0.0122 | -0.0036 | -0.0105 | FineMath |
| H1 science | -0.0015 | -0.0024 | **+0.0103** \* | FineWeb-Edu |
| H2 english | -0.0024 | -0.0017 | **+0.0051** \* | FineWeb-Edu |
| H2 code | -0.0091 | -0.0073 | +0.0044 | Stack-Edu |
| H2 code-adjacent | -0.0067 | -0.0045 | +0.0032 | Stack-Edu / FineWeb-Edu / none |
| H2 math | **-0.0099** \* | -0.0077 | -0.0041 | FineMath |
| H2 science | +0.0094 | +0.0038 | **+0.0130** \* | FineWeb-Edu |
| H2 pooled | -0.0065 | -0.0054 | +0.0031 | |

- Removing or down-weighting the lowest-scored documents is neutral to slightly better almost everywhere; ending training on the
  highest-scored ones is worse in every FineWeb-Edu lane. The scores are useful for what to leave out, not for what to finish on.
- Math is the one lane where all three uses point the same way (better), and it is ranked by a classifier built for math.
- H2 science is worse in all three arms (+0.0094 when the bottom 20% is dropped): the finepdfs documents FineWeb-Edu rates low are part
  of what held-out finepdfs looks like, so leaving them out or finishing without them both cost on that set (section 5).

**Where each top tier starts.** The cut is the score of the last document in; the tier's documents are 9-20% of a pack's because
document length differs with score.

| Pack | Classifier | Score cut | Tier documents (share) | Tier tokens by int score |
|---|---|---|---|---|
| en-fineweb-edu | FineWeb-Edu | 3.59 | 6,815 (9.6%) | 4: 7.02M, 5: 0.05M |
| sci-finepdfs | FineWeb-Edu | 2.24 | 692 (11.9%) | 2: 1.54M, 3: 2.16M, 4: 0.27M |
| cadj-stackexchange | FineWeb-Edu | 2.30 | 3,660 (8.9%) | 2: 1.29M, 3: 2.27M, 4: 0.06M |
| math-megamath | FineMath | 3.91 | 1,662 (11.2%) | 4: 1.58M, 5: 0.50M |
| cadj-notebooks | Stack-Edu Python | 3.68 | 1,700 (11.0%) | 4: 3.62M, 5: 0.09M |
| code-python | Stack-Edu Python | 3.01 | 11,615 (16.1%) | 3: 6.14M, 4: 2.00M, 5: 0.07M |
| code-cpp | Stack-Edu C++ | 2.63 | 11,141 (20.4%) | 3: 8.79M, 4: 0.29M |
| code-go | Stack-Edu Go | 2.72 | 10,348 (13.5%) | 3: 7.51M, 4: 0.19M |
| code-java | Stack-Edu Java | 2.69 | 12,018 (14.2%) | 3: 6.66M, 4: 0.92M |
| code-js-ts | Stack-Edu JavaScript | 2.60 | 10,354 (8.9%) | 3: 7.70M, 4: 0.19M |
| code-rust | Stack-Edu Rust | 2.96 | 6,461 (11.1%) | 3: 7.39M, 4: 0.66M |

The English tier is almost entirely score 4, already the top of a pack that FineWeb-Edu itself filtered at 3, so it is the narrowest
slice of the run; the science and Stack Exchange tiers reach down to score 2.

## 3. Tokens per phase, shares and repeats (the runs' sampler summaries)

The switch came at step 5,494 in all three runs, and **no pack in any run left its first epoch**: no document of any of the 33 packs was
read twice. Lane shares are B0's in every run: Indic is the trainer's exact lane (7,999,324 tokens, 8.0%), and over the other five
lanes delivered tokens are english 0.5435, code 0.2391, code-adjacent 0.0543, math 0.0870 and science 0.0761, which is B0's
0.50 / 0.22 / 0.05 / 0.08 / 0.07 divided by 0.92. The lane weights do not change at the switch; only which documents a pack serves. Per annealed pack, tokens drawn from the
pack before and after the switch (seed 1234; the other seeds are within 0.1 percentage points, except science: 16.0-16.8% before, 17.7-21.0% after):

| Pack | Before the switch | Share of the pack | After the switch | Share of its top tier |
|---|---|---|---|---|
| en-fineweb-edu | 45,014,097 | 63.7% | 4,999,248 | 70.7% |
| math-megamath | 7,200,965 | 34.6% | 799,274 | 38.4% |
| sci-finepdfs | 6,304,513 | 16.0% | 830,589 | 21.0% |
| code-cpp | 3,696,813 | 4.1% | 409,885 | 4.5% |
| code-go | 3,143,656 | 4.1% | 349,686 | 4.5% |
| code-java | 3,100,968 | 4.1% | 339,369 | 4.5% |
| code-js-ts | 3,218,236 | 4.1% | 365,977 | 4.6% |
| code-python | 3,349,494 | 4.1% | 377,217 | 4.6% |
| code-rust | 3,291,105 | 4.1% | 360,191 | 4.5% |
| cadj-notebooks | 1,566,303 | 4.2% | 173,194 | 4.7% |
| cadj-stackexchange | 1,530,867 | 4.2% | 170,774 | 4.7% |

- **Before the switch** the annealed packs drew only from their other 90% (held back by the sampler); English used 45.0M of the 63.6M
  unlisted tokens, so no repeat.
- **After the switch** English drew 5.0M of its 7.07M top tier (70.7%), math 38%, science 18-21%, code and code-adjacent under 5%: the
  top tier was never exhausted, so no repeat there either.
- **Pack shares inside a lane held.** In the code lane the decay's pack shares are within 0.4 percentage points of B0's targets
  (e.g. code-cpp 0.1861 against 0.1867, code-python 0.1713 against 0.1693).
- "Drawn" counts tokens taken from the pack into its lane, including the queued tail dropped at the switch (section 4); per-seed values
  for every pack are in `jobs/logs/2026-12-02-d7-anneal/proxy_runs/anneal_phases.json`.

## 4. Execution and evidence

| What | Identity |
|---|---|
| Trainer | `e08f039a` on `g1-d7-anneal-run` (sourav-dhar/era-v5-lab), one commit on top of `33746a0` (#2's `--anneal-keep`), on D6's `5746c990`. Without the flag the stream is byte-identical to `5746c990` (B0 seed 1234, all 6,103 batches) |
| Keep-list | `jobs/logs/2026-12-02-d7-anneal/d7_anneal_top10.csv`, sha256 `f1ee3070604b1ac08c51510c84617be139db83124ea2a2880e1d1f799141df75`; also release `d7-anneal-v1` of kunal2016/era-v5-lab |
| Train documents | D6's `d6_train_doc_ids.parquet`, sha256 `327f733b21fc84bfc7c5027dc5f12ff5848a65094203a82fe0cc82395ac454b9` |
| Run files | `d7_runs_v1.tar.gz` on D6's `d6-v1` release, sha256 `e8c6d0b9c836cca6510b7e0c2cffe85d5814dd702c1b4e576cd594583a2499a8` (manifests, sampler summaries, per-document scores, analysis); its `analysis_summary.csv` is in `jobs/logs/2026-12-02-d7-anneal/proxy_runs/` |
| Each run | commit `e08f039a`, keep-list `f1ee3070`, switch at step 5,494 = the first decay step, 6,103 steps |

**The switch boundary.** At the switch, a lane's queue may hold the rest of an unlisted document being served; `e08f039a` drops those
queued pieces for the keep-list packs and records them: seed 1234 english 14,939 / science 4,166 / math 269 tokens; seed 1235 science
8,528 / code-adjacent 3,436 / code 471; seed 1236 science 301,369 (one long PDF) / math 10,254 / code 1,540 / english 808. After the
switch at most two pieces (1,163 tokens) per lane of unlisted documents get through, all at step 5,494.

**Tests.** `--anneal-keep` has 16 test functions (more cases through parameters) in `mix/proxy/tests/test_anneal.py` (held back then alone, no repeats, shares unchanged, the
switch at the first decay step, the queue drop, refusals, doc weights together) plus `test_modal_app.py` and `test_reuse.py` (the
keep-list sha in the reuse identity). On `e08f039a` with the real-shard check: 208 passed, 1 skipped (Linux). The switch step was
checked against Team 5's `lr_scale` for 427 run lengths. `quality/tests/test_anneal_tiers.py`: 6 tests for the keep-list builder; `quality/tests/test_d7_check.py`: 3 tests for the
reproduction script (9 passed).

## 5. Limitations

- One 100M-token proxy (92M dense) and one recipe: top 10%, switched at the decay start, lane shares fixed. Not tested: top 5%, a
  mixed annealing set, other lane shares in the decay, a longer decay, or a larger model.
- Bits per byte only; no task set.
- Three seeds; B0's seed range (0.0090) is larger than the objective's change.
- B0 and D7 ran in different Modal workspaces and on different commits, on the same type of cloud GPU, with the same torch, shards and evaluation
  inputs; the B0 sampler replays exactly under `e08f039a`.
- The classifiers rank documents within a pack; FineWeb-Edu was not trained on PDFs or Q&A (D5's report, section 5).

**Why science and English got worse.** The setup behaved as designed (section 3: no repeats, lane shares unchanged, the science top
tier only 18-21% used, the queued tail dropped rather than trained on), and the loss is consistent across seeds (H1 science +0.0127,
+0.0071, +0.0112; H2 science +0.0130), so the cause is which documents the top tier picked, not the trainer:

- **The science pack was ranked by a classifier built for something else.** `sci-finepdfs` is scored by FineWeb-Edu, which rates the
  educational value of web pages and was not trained on PDFs. Its top tier is 692 documents (3.96M tokens): all of int score 3-4 and
  the top of score 2 (cut 2.24).
- **The tier is a narrower register than either test set.** Compared with the pack's other D6 train documents (5,137), the tier has
  fewer digits (1.4% of characters against 2.1%; held-out finepdfs 2.0%), longer documents (median 8,069 characters against 5,791),
  more school and education vocabulary (for example, words such as "students" appear in 26% of tier documents against 14%), and
  almost none of the legal, financial and meeting-minutes vocabulary that is common in the rest. Research-paper-like documents are
  still a minority (about 9% against 5%). H1 science is peS2o research abstracts and H2 science is held-out finepdfs; neither looks
  like the tier.
- **The decay sets the final loss.** In D7 the whole science share of the last 10% of steps came from that slice, so the model ends
  fitted to it and loses on both science sets.
- **The same pattern holds by classifier.** English is also ranked by FineWeb-Edu and also got worse, on C4 (H1) and held-out English
  (H2). Math (FineMath) and code (Stack-Edu), ranked by classifiers built for their domain, did not get worse past the rule, and math
  moved slightly the other way.

This is consistent with the numbers but not proven: the direct check, whether D7's extra H2 science loss sits in the held-out
documents with many numbers or tables, needs B0's per-document H2 scores (`h2_docs.csv.gz` in D6's B0 runs), which this report does
not include. The feature comparison was run on the sample-v0 text of the D6 train documents; no document text is committed.

## 6. Unfinished

- `--anneal-keep` lives on the fork (#2 → D6's branch); it reaches main only if D6's #1046 takes it. With no benefit shown, merging it is
  optional.
- The trainer does not warn when a keep-list is smaller than the decay needs; repeats would then show only in the sampler summary
  (`d7_check.py phases`). Not reached here: the decay drew about 10M tokens against 69.0M listed, and every pack stayed in epoch 0.
- D7 used B0 only. W1 stays experimental under D6 (supply feasibility, independent verification, adoption); D7 makes no claim about
  annealing on W1 and none is planned, given this result.

## 7. Reproduce

```bash
# 1. keep-list (CPU, seconds)
python -I teams/01-data-a/quality/anneal_tiers.py --scores out/d5_scores/scores \
    --train-ids d6_train_doc_ids.parquet --share 0.10 --out out/d7_tiers
# 2. runs (D6's trainer at e08f039a, mix/proxy/README.md "Annealing keep-list")
modal run modal_app.py::upload_doc_weights --file d7_anneal_top10.csv
modal run --detach modal_app.py::main --arms B0 --seeds 1234,1235,1236 --anneal-keep d7_anneal_top10.csv
# 3. analysis: D6's analyze.py over a folder holding B0/s123{4,5,6} (D6's runs) and B0+d7_anneal_top10-f1ee3070/s123{4,5,6}
#    (d7_runs_v1.tar.gz), at e08f039a; it writes analysis_summary.csv (deltas, 95% intervals, seed ranges, the rule's flags)
python teams/01-data-a/mix/proxy/analyze.py --runs-dir <runs> --baseline B0 --out <runs>/analysis --bootstrap 10000
# 4. the 5-lane objective and lane table of section 2, from the committed analysis_summary.csv
python -I teams/01-data-a/quality/d7_check.py objective \
    --analysis teams/01-data-a/jobs/logs/2026-12-02-d7-anneal/proxy_runs/analysis_summary.csv
# 5. section 3's phase table, from the runs' sampler_summary.json
python -I teams/01-data-a/quality/d7_check.py phases --runs <unpacked d7_runs_v1>/runs --out anneal_phases.json
```

Steps 4 and 5 reproduce the report's numbers exactly; `d7_runs_v1.tar.gz` also holds an independent recompute from the per-document
scores (`recompute_d7.py <runs> 10000`, which reads B0's and D7's `eval/h1_docs.csv` and `eval/h2_docs.csv.gz`).
