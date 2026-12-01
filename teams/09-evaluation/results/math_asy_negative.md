# Negative result: dropping MATH's `[asy]` blocks does not remove the false positives

Team 09, `tanmays369`, 1 Dec 2026. Not built, not shipped — recorded so nobody spends the same day on it again.

## The hypothesis

Two independent measurements pointed at MATH false positives:

- **Nisarg (#755, corpus-v1 validation shards):** 5 documents flagged, all matching MATH test items, each sharing
  only 2 n-grams, and he traced every one to plain C nested loops — `for (int i = 0; i < N; i++) { for (int j = 0;
  j < N; j++)` — which also appear in the **Asymptote drawing code** of those MATH items.
- **Me (#1148, 600 OpenMathReasoning and OpenR1-Math rows):** 6 of 9 new MATH hits share exactly one 13-word run at
  under 1.4 % coverage.

The natural conclusion: MATH's `[asy] … [/asy]` blocks are Asymptote, not mathematics, they contain C loops, and
dropping them would remove the false positives.

**Some of it is true.** 788 of 5,000 MATH items (**15.8 %**) contain an `[asy]` block, and **53 items** have a
C-style `for` loop inside one (algebra 1, counting_and_probability 11, geometry 19, intermediate_algebra 12,
prealgebra 10). So the mechanism Nisarg described is real.

## The test

Added a `no_asy` filter to `registry.py`, applied it to MATH's solution template, rebuilt MATH, and re-ran the same
600 rows.

| | MATH n-grams | `omr_cot` (300) | `or1` (300) |
|---|---:|---:|---:|
| v3.1, asy kept | 638,110 | **13 (4.33 %)** | **3 (1.00 %)** |
| v3.2 candidate, asy dropped | **595,168** | **13 (4.33 %)** | **3 (1.00 %)** |

**Identical.** Removing 42,942 n-grams changed no flag.

## Why

The filter works — 43 k n-grams went. **But the false positives were not coming from the `[asy]` blocks.** Reading
the matched text at the reported offset on `omr_cot:293`:

```
\frac{\sin{10^\circ}+\sin{20^\circ}}{\cos{10^\circ}+\cos{20^\circ}}
```

That is **shared LaTeX mathematics**, not C drawing code. The OpenMathReasoning document restates a standard
trigonometric identity in exactly the notation MATH's solution uses, so 5 to 10 thirteen-word runs collide.

So the mechanism is **shared mathematical notation**, not shared Asymptote. Dropping `[asy]` could not have helped.

## What this means

**Reverted.** No `no_asy` filter, no v3.2, nothing pushed. `212 passed, 2 skipped` after the revert.

**The real fix is the threshold, not the text.** A collision of 5 to 10 runs out of a 100-plus-run item, in pure
maths notation, is not evidence of a copied problem — it is evidence that two documents are about the same
identity. **A flag should require more than a fixed minimum count; it should require a share of the item** — the
coverage number the checker already computes and the gate currently ignores.

**Recommendation to Team 10 (unchanged from #1148): do not rerun at `--min-hits 1`.** Whether the threshold
becomes a coverage floor or a higher hit count is a gate decision for TSAI, and it affects every set, not just
MATH. That is why it is not mine to pick.

## What is still true from Nisarg's finding

His 5 documents were traced to `[asy]` C loops by reading the spans, and **53 MATH items genuinely contain such
loops**. That is a real, if small, source of collision — it is simply not the one that produced the numbers I
measured. If a future set drops `[asy]` for tidiness that is defensible; as a *fix for false positives* it does
nothing, and the measurement above is the reason to say so.
