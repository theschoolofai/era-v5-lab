# Design 10a: the v2 → v3 delta on Team 10's math SFT sets

Team 09, `tanmays369`, 1 Dec 2026. The agreement Rahul asked me to reach with Sai Teja, answered by measurement
instead of by waiting.

## What I could and could not measure

**Could:** the **source** datasets. Both are public and reachable.
**Could not:** Team 10's **clean** files. Those are the product of their converter plus their v2 decontamination run,
and they are not in the repo — only their sha256 values are.

So this is a measurement on the sources, not on their cleaned output. That is enough to size the delta and it is not
enough to replace their rerun.

**600 real rows:** 300 from `nvidia/OpenMathReasoning` (`cot` split) and 300 from `open-r1/OpenR1-Math-220k`
(`train` split). Same checker, same settings, once per set version.

**Which rows, exactly.** The **first 300 rows of each split, in the order the Hugging Face datasets-server returns
them** — no sampling, no shuffle, so the sample is reproducible without a seed. The two files as checked:

| Sample | Rows | sha256 |
|---|---:|---|
| `nvidia/OpenMathReasoning`, config `default`, split `cot`, offsets 0–299 | 300 | `cd9bd33a91beb8b36dde1eaa8c4b7c764b996e8b4b2cdd90b24a2aa20881b129` |
| `open-r1/OpenR1-Math-220k`, config `default`, split `train`, offsets 0–299 | 300 | `94bb1f5e77db38fc35e521bbb7d0e0b69a588d9134e02400e8773292f66f0200` |

Each row is `{"doc_id": "<source>:<index>", "text": "<every string field joined by one space>"}`. The text join is
crude on purpose: it is what a naive loader would feed a checker, so the number is an upper bound rather than a
best case.

## The delta

| Set (300 rows) | v2 `2826a3b8` | v3 `db85c9a0` | added by v3 |
|---|---:|---:|---:|
| `OpenMathReasoning/cot` | **4 (1.33 %)** | **13 (4.33 %)** | **9, every one `math`** |
| `OpenR1-Math-220k` | **1 (0.33 %)** | **3 (1.00 %)** | **2, every one `math`** |

v3.1 gives the identical numbers on both — IndicQA adds nothing to math, as expected.

**Every document v2 flags, v3 also flags.** Nothing is lost by moving; the whole difference is the MATH set that
did not exist in v2.

## What the MATH hits actually are — and this is the important part

Coverage per hit on `OpenMathReasoning`:

| Document | Item | Shared runs | Coverage |
|---|---|---:|---:|
| `omr_cot:293` | `math:test:4521` | 5 | 7.4 % |
| `omr_cot:256` | `math:test:2326` | 10 | 4.0 % |
| `omr_cot:130` | `math:test:2871` | 10 | 3.7 % |
| `omr_cot:269` | `math:test:2832` | 4 | 1.5 % |
| 6 more | — | **1** | **0.4–1.4 %** |

**Six of the nine share exactly one 13-word run at under 1.4 % coverage.** That is shared phrasing — LaTeX, a
standard statement of a common problem type — not a copied benchmark problem.

This is the **same class of false positive Nisarg found** on the corpus-v1 validation shards: 5 documents, all
matching MATH test items, all sharing only 2 n-grams, all traced to plain C nested loops inside `[asy]` drawing code.

## So what the rerun should do

**My recommendation, and it is a change from what I proposed yesterday.** Yesterday I said "the seven math sets
first, because they show heavy proxy flagging". The measurement says something more useful:

1. **A rerun at `--min-hits 1` will over-remove.** On these two sets, **6 of 9 new flags are one shared 13-word run**.
   Applying that to 7.08 M rows would drop a large number of genuine SFT problems for shared boilerplate.
2. **The fix for MATH is the one Nisarg proposed**: drop the `[asy]` blocks, and require more than one shared run
   before a flag counts. That is a **v3.2** change, not a rerun scope.
3. **Until then, the honest position is that v2's 0 flagged on these sets was never a clean bill of health** — it
   means "no HLE or AIME copy", not "no MATH copy". The 4.33 % is an upper bound on exposure, and the lower bound is
   whatever survives the boilerplate filter.

**What Team 10 should do now, in order:**
- **No rerun yet.** Wait for v3.2's `[asy]` handling, then rerun once instead of twice. The compute rules say the
  same thing: freeze the input, then run.
- **Keep the exam-set and aya-set exclusions** — those were measured by name and do not depend on this.
- **The one thing that is not boilerplate-suspect** is `OpenMathReasoning`'s `hle` hits: 3 of 300 at v2 already, and
  they stay at v3. That is a genuine finding and it predates this work.

## Reproduction

```bash
# 300 rows each, from the datasets-server
nvidia/OpenMathReasoning          config=default split=cot
open-r1/OpenR1-Math-220k          config=default split=train

cd teams/09-evaluation/decontam
python decontam_check.py sample.jsonl --id-field doc_id --fingerprints ../fingerprints/v2
python decontam_check.py sample.jsonl --id-field doc_id --fingerprints ../fingerprints/v3
```

## What this does not claim

- **No count for Team 10's actual sets.** 300-row samples of two sources, not their mix.
- **No claim that v3 is wrong.** It found MATH copies v2 could not see; the issue is the threshold, not the set.
- **No regression.** v3 flags a strict superset of v2 on both samples.
