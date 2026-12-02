# What v3 changes for minibench_v1 — 4 of 7 suites become F2-cleared

Team 09, `tanmays369`, 29 Nov 2026. For the owner of the mini-benchmark (`#929`, merged) and TSAI.

## The finding

`results/minibench_v1_card.md` has 15 task rows totalling **1,021 full-suite items and 365 quick items** (verified by
summing the card's own columns). **Five of those rows** are marked *"Diagnostic, awaiting TSAI approval"* or
*"Diagnostic"* rather than *"Cleared by F2 v2"*. The reason is visible in the card itself: `MMLU` and the four `MILU` languages say **"Cleared by
F2 v2"**, and the other six say diagnostic.

That split is not a coincidence — **it is exactly the boundary of what v2 contains.**

| minibench suite | fingerprint id | in v2 | in v3 |
|---|---|:---:|:---:|
| MMLU | `mmlu` | ✅ | ✅ |
| MILU (hi/te/ta/bn) | `milu` | ✅ | ✅ |
| **ARC-Easy** | `arc_easy` | ❌ | **✅** |
| **ARC-Challenge** | `arc_challenge` | ❌ | **✅** |
| **HumanEval** | `humaneval` | ❌ | **✅** |
| **MBPP** | `mbpp` | ❌ | **✅** |
| HellaSwag | `hellaswag` | ❌ | ❌ (`skip`, TSAI ruling) |

**v3 adds F2 coverage for 4 of the 7 suites.** HellaSwag is the fifth gap and stays one by TSAI's ruling (wikiHow
DMCA) — that is a decision, not a hole, and it should stay labelled `skip` in the card.

## Why this matters more than it looks

The mini-benchmark runs **on every checkpoint**. That is the whole point of it: a fast suite that catches a regression
each time, and the brief asks for it to gate. But a diagnostic that is not F2-cleared cannot gate anything, because a
score improvement on it might be memorisation rather than learning.

So today, **the two knowledge suites (ARC-Easy, ARC-Challenge) and both code suites (HumanEval, MBPP) in the
mini-benchmark cannot be used to decide anything** — **300 of the 1,021** full-suite task items and **132 of the 365**
quick items sit in suites with no contamination guarantee. HellaSwag's 100 full / 32 quick items are a fifth gap, and
those stay diagnostic by TSAI ruling.

With v3 they can. That converts the mini-benchmark from "runs everywhere, decides on MMLU/MILU/arithmetic" to
"runs everywhere, and its knowledge and code rows are cleared too."

**Item counts affected** (from the card): ARC-Easy 100, ARC-Challenge 100, HumanEval 50, MBPP 50 = **300 of 1,021**
full-suite items, across the quick profile proportionally.

## What this does *not* say

- **It does not clear HellaSwag**, and should not. Keep the card's wording: internal scoring only, no item text
  published, public tables are TSAI's decision.
- **It does not say v3 is adopted.** The pin is Team 1's and needs their harm test (mine is in #1017: 2,000 documents,
  v2 3 flags vs v3 6, **0 that v2 catches and v3 misses**, all additions LaTeX scaffolding, PASS with one document of
  margin).
- **It does not claim the ARC or HumanEval scores will change.** It says a leak can now be *detected* on them; whether
  one exists in the corpus is a different question, answered by running the check, not by having the set.

## The exact change to the card

Once v3 is adopted, four rows change their status column:

| Row | now | after v3 |
|---|---|---|
| ARC-Easy | Diagnostic, awaiting TSAI approval | **Cleared by F2 v3** |
| ARC-Challenge | Diagnostic (TSAI, 12 Nov) | **Cleared by F2 v3** |
| HumanEval | Diagnostic, awaiting TSAI approval | **Cleared by F2 v3** |
| MBPP | Diagnostic, awaiting TSAI approval | **Cleared by F2 v3** |
| HellaSwag | Diagnostic, internal only | **unchanged** — `skip` is a TSAI ruling |

**The `set_sha256` recorded in the card must move with it**, from `2826a3b8…` to `3f14c40a…`, or the card will claim a
clearance the run did not perform. That is the one thing to be careful about: a card that says "cleared by F2" while
recording the old sha is worse than one that says diagnostic.

## Sequence, so nothing is claimed early

1. **TSAI rules on MATH** (open on #909) — it does not block this, but it decides whether `math` is in v3 at all.
2. **Team 1 runs the harm test and moves the pin** — their call; my evidence is in #1017.
3. **Update the card**: four status cells and the `set_sha256`.
4. **Re-run the mini-benchmark once on dry run 2** with the new set recorded, so one scored artefact exists that cites
   v3 rather than a claim.

Steps 3 and 4 are small and belong to whoever owns `#929` — Rahul. This note is the argument for doing them, not a
request to do them from here.
